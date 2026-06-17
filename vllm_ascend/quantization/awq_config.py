#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch_npu
from safetensors.torch import _TYPES as _SAFETENSORS_TO_TORCH_DTYPE
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.layer import FusedMoE
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.awq import AWQConfig, AWQLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
    unpack_cols,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.config import get_safetensors_params_metadata

from vllm_ascend.utils import AWQ_QUANTIZATION_METHOD

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper


_AWQ_RESTORE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _replace_builtin_awq_config() -> None:
    if AWQ_QUANTIZATION_METHOD in QUANTIZATION_METHODS:
        QUANTIZATION_METHODS.remove(AWQ_QUANTIZATION_METHOD)

    supported_quantization = current_platform.supported_quantization
    if supported_quantization:
        supported_quantization[:] = [method for method in supported_quantization if method != AWQ_QUANTIZATION_METHOD]


_replace_builtin_awq_config()


@register_quantization_config(AWQ_QUANTIZATION_METHOD)
class AscendAWQConfig(AWQConfig):
    """AWQ quantization config for Ascend."""

    def __init__(
        self,
        weight_bits: int,
        group_size: int,
        zero_point: bool,
        modules_to_not_convert: list[str] | None = None,
    ) -> None:
        super().__init__(
            weight_bits=weight_bits,
            group_size=group_size,
            zero_point=zero_point,
            modules_to_not_convert=modules_to_not_convert,
        )
        self.quant_description = {
            "ascend_quant_method": AWQ_QUANTIZATION_METHOD,
            "bits": weight_bits,
            "group_size": group_size,
            "version": "gemm",
            "zero_point": zero_point,
        }

    def get_name(self) -> str:
        return AWQ_QUANTIZATION_METHOD

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        raise NotImplementedError('Ascend hardware does not support "get_min_capability" feature.')

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> LinearMethodBase | QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
                self.packed_modules_mapping,
                skip_with_substr=True,
            ):
                return UnquantizedLinearMethod()
            return AscendAWQLinearMethod(self)
        if isinstance(layer, FusedMoE):
            raise NotImplementedError(
                "Ascend AWQ currently supports dense Linear layers only; FusedMoE is unsupported."
            )
        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper):
        if self.modules_to_not_convert:
            self.modules_to_not_convert = hf_to_vllm_mapper.apply_list(self.modules_to_not_convert)

    def maybe_update_config(self, model_name: str, revision: str | None = None):
        if self.modules_to_not_convert:
            return

        unquant_dtypes = [torch.float16, torch.bfloat16, torch.float32]
        metadata = get_safetensors_params_metadata(model_name, revision=revision)
        layers = {param_name.rsplit(".", 1)[0] for param_name in metadata}
        quant_layers: set[str] = {
            param_name.rsplit(".", 1)[0]
            for param_name, info in metadata.items()
            if (dtype := info.get("dtype", None)) and _SAFETENSORS_TO_TORCH_DTYPE[dtype] not in unquant_dtypes
        }
        self.modules_to_not_convert = list(layers - quant_layers)


class AscendAWQLinearMethod(AWQLinearMethod):
    """Linear method for AWQ on Ascend.

    Standard AutoAWQ GEMM checkpoints store unsigned 4-bit weights. Ascend's
    weight-quant matmul consumes signed INT4 weights, so loading converts
    ``weight`` to ``weight - 8`` and moves the zero-point correction into
    ``antiquant_offset``. The NPU op computes ``(q + offset) * scale``, which
    exactly matches AWQ's ``(weight - zero) * scale``.
    """

    def __init__(self, quant_config: AscendAWQConfig):
        super().__init__(quant_config)

    @staticmethod
    def _restore_awq_order(unpacked: torch.Tensor, pack_factor: int) -> torch.Tensor:
        if pack_factor != len(_AWQ_RESTORE_ORDER):
            raise ValueError(f"Only 4-bit AWQ pack_factor=8 is supported, got {pack_factor}.")
        rows, cols = unpacked.shape
        return unpacked.view(rows, -1, pack_factor)[:, :, _AWQ_RESTORE_ORDER].reshape(rows, cols).contiguous()

    def _unpack_awq_tensor(self, packed: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        unpacked = unpack_cols(
            packed.detach().cpu().contiguous(),
            self.quant_config.weight_bits,
            rows,
            cols,
        ).to(torch.int32)
        return self._restore_awq_order(unpacked, self.quant_config.pack_factor)

    def _operator_group_size(self, input_size: int, group_num: int) -> int | None:
        if group_num == 1:
            return 0

        group_size = self.quant_config.group_size
        if group_size == -1:
            group_size = input_size

        if group_size % 32 == 0 and 32 <= group_size < input_size:
            return group_size
        return None

    def _make_npu_awq_params(
        self, qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        if not self.quant_config.zero_point:
            raise NotImplementedError("Ascend AWQ currently requires zero_point=True checkpoints.")

        input_size, packed_output_size = qweight.shape
        output_size = packed_output_size * self.quant_config.pack_factor
        group_num = qzeros.shape[0]
        op_group_size = self._operator_group_size(input_size, group_num)
        if op_group_size is None:
            return None

        weight = self._unpack_awq_tensor(qweight, input_size, output_size)
        zeros = self._unpack_awq_tensor(qzeros, group_num, output_size)
        scales_cpu = scales.detach().cpu().contiguous()

        if scales_cpu.shape != (group_num, output_size):
            raise ValueError(
                f"AWQ scales shape mismatch: expected {(group_num, output_size)}, got {tuple(scales_cpu.shape)}."
            )

        signed_weight = weight - 8
        antiquant_offset = (8 - zeros).to(scales_cpu.dtype)
        antiquant_scale = scales_cpu

        if op_group_size == 0:
            antiquant_scale = antiquant_scale.reshape(output_size)
            antiquant_offset = antiquant_offset.reshape(output_size)

        return signed_weight, antiquant_scale, antiquant_offset, op_group_size

    def _dequantize_weight(self, qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        if not self.quant_config.zero_point:
            raise NotImplementedError("Ascend AWQ dense fallback currently requires zero_point=True checkpoints.")

        group_size = self.quant_config.group_size
        if group_size == -1:
            group_size = qweight.shape[0]

        input_size, packed_output_size = qweight.shape
        output_size = packed_output_size * self.quant_config.pack_factor
        group_num = qzeros.shape[0]

        weight = self._unpack_awq_tensor(qweight, input_size, output_size).to(torch.float32)
        zeros = self._unpack_awq_tensor(qzeros, group_num, output_size).to(torch.float32)
        scales_cpu = scales.detach().cpu().to(torch.float32).contiguous()

        if scales_cpu.shape != (group_num, output_size):
            raise ValueError(
                f"AWQ scales shape mismatch: expected {(group_num, output_size)}, got {tuple(scales_cpu.shape)}."
            )

        zeros = zeros.repeat_interleave(group_size, dim=0)[:input_size]
        scales_cpu = scales_cpu.repeat_interleave(group_size, dim=0)[:input_size]
        dense_weight = (weight - zeros) * scales_cpu
        return dense_weight.to(device=qweight.device, dtype=scales.dtype).contiguous()

    def _use_dense_fallback(self, layer: torch.nn.Module) -> None:
        dense_weight = self._dequantize_weight(layer.qweight.data, layer.qzeros.data, layer.scales.data)
        layer.register_parameter(
            "awq_dequant_weight",
            torch.nn.Parameter(dense_weight, requires_grad=False),
        )
        logger.warning_once(
            "Falling back to dense dequantized AWQ on Ascend because the "
            "checkpoint shape is not supported by npu_weight_quant_batchmatmul."
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        npu_params = self._make_npu_awq_params(layer.qweight.data, layer.qzeros.data, layer.scales.data)

        if npu_params is None:
            self._use_dense_fallback(layer)
        else:
            signed_weight, antiquant_scale, antiquant_offset, op_group_size = npu_params
            packed_weight = torch_npu.npu_convert_weight_to_int4pack(
                signed_weight.to(device=layer.qweight.device, dtype=torch.int32)
            )
            layer.register_parameter(
                "awq_packed_weight",
                torch.nn.Parameter(packed_weight.contiguous(), requires_grad=False),
            )
            layer.register_parameter(
                "awq_antiquant_scale",
                torch.nn.Parameter(
                    antiquant_scale.to(device=layer.scales.device),
                    requires_grad=False,
                ),
            )
            layer.register_parameter(
                "awq_antiquant_offset",
                torch.nn.Parameter(
                    antiquant_offset.to(device=layer.scales.device),
                    requires_grad=False,
                ),
            )
            layer.awq_output_size = layer.qweight.shape[-1] * self.quant_config.pack_factor
            layer.awq_antiquant_group_size = op_group_size
            logger.info_once("Using Ascend NPU INT4 weight-quant matmul for AWQ.")

        for name in ("qweight", "qzeros", "scales"):
            if name in layer._parameters:
                del layer._parameters[name]

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hasattr(layer, "awq_packed_weight"):
            out_shape = x.shape[:-1] + (layer.awq_output_size,)
            reshaped_x = x.reshape(-1, x.shape[-1])
            out = torch_npu.npu_weight_quant_batchmatmul(
                x=reshaped_x,
                weight=layer.awq_packed_weight,
                antiquant_scale=layer.awq_antiquant_scale.to(x.dtype),
                antiquant_offset=layer.awq_antiquant_offset.to(x.dtype),
                bias=bias,
                antiquant_group_size=layer.awq_antiquant_group_size,
            )
            return out.reshape(out_shape)

        weight = layer.awq_dequant_weight
        out_shape = x.shape[:-1] + (weight.shape[-1],)
        reshaped_x = x.reshape(-1, x.shape[-1])
        matmul_weight = weight if weight.dtype == reshaped_x.dtype else weight.to(reshaped_x.dtype)
        out = torch.matmul(reshaped_x, matmul_weight)
        if bias is not None:
            out.add_(bias)
        return out.reshape(out_shape)
