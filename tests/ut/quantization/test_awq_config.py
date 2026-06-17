from unittest.mock import patch

import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import pack_cols

from tests.ut.base import TestBase
from vllm_ascend.quantization.awq_config import AscendAWQConfig, AscendAWQLinearMethod


class TestAscendAWQConfig(TestBase):
    def test_from_config(self):
        config = AscendAWQConfig.from_config({"bits": 4, "group_size": 4, "zero_point": True})

        self.assertEqual(config.get_name(), "awq")
        self.assertEqual(config.weight_bits, 4)
        self.assertEqual(config.group_size, 4)
        self.assertTrue(config.zero_point)
        self.assertEqual(config.quant_description["ascend_quant_method"], "awq")
        self.assertIn(torch.float16, config.get_supported_act_dtypes())
        self.assertIn(torch.bfloat16, config.get_supported_act_dtypes())


class TestAscendAWQLinearMethod(TestBase):
    @staticmethod
    def _pack_awq_logical(values: torch.Tensor) -> torch.Tensor:
        inverse_restore_order = [0, 2, 4, 6, 1, 3, 5, 7]
        rows, cols = values.shape
        packed_order = values.view(rows, -1, 8)[:, :, inverse_restore_order].reshape(rows, cols)
        return pack_cols(packed_order.to(torch.int32), 4, rows, cols)

    def _build_layer(
        self,
        logical_weight: torch.Tensor,
        logical_zeros: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.nn.Module:
        layer = torch.nn.Module()
        layer.register_parameter(
            "qweight",
            torch.nn.Parameter(self._pack_awq_logical(logical_weight), requires_grad=False),
        )
        layer.register_parameter(
            "qzeros",
            torch.nn.Parameter(self._pack_awq_logical(logical_zeros), requires_grad=False),
        )
        layer.register_parameter(
            "scales",
            torch.nn.Parameter(scales, requires_grad=False),
        )
        return layer

    def test_process_weights_after_loading_uses_dense_fallback_for_small_groups(self):
        config = AscendAWQConfig.from_config({"bits": 4, "group_size": 4, "zero_point": True})
        method = AscendAWQLinearMethod(config)

        logical_weight = torch.arange(64, dtype=torch.int32).reshape(8, 8) % 16
        logical_zeros = torch.full((2, 8), 3, dtype=torch.int32)
        scales = torch.tensor([[1.0] * 8, [0.5] * 8], dtype=torch.float32)
        layer = self._build_layer(logical_weight, logical_zeros, scales)

        method.process_weights_after_loading(layer)

        expected_scales = scales.repeat_interleave(4, dim=0)
        expected = (logical_weight.float() - logical_zeros.repeat_interleave(4, dim=0).float()) * expected_scales
        self.assertTrue(torch.allclose(layer.awq_dequant_weight, expected))
        self.assertFalse(hasattr(layer, "awq_packed_weight"))
        self.assertNotIn("qweight", layer._parameters)
        self.assertNotIn("qzeros", layer._parameters)
        self.assertNotIn("scales", layer._parameters)

    @patch("vllm_ascend.quantization.awq_config.torch_npu.npu_convert_weight_to_int4pack")
    def test_process_weights_after_loading_builds_npu_int4_params(self, mock_pack):
        config = AscendAWQConfig.from_config({"bits": 4, "group_size": 64, "zero_point": True})
        method = AscendAWQLinearMethod(config)

        packed_weight = torch.empty(128, 1, dtype=torch.int32)
        mock_pack.return_value = packed_weight
        logical_weight = torch.arange(1024, dtype=torch.int32).reshape(128, 8) % 16
        logical_zeros = torch.tensor([[3] * 8, [5] * 8], dtype=torch.int32)
        scales = torch.tensor([[1.0] * 8, [0.5] * 8], dtype=torch.float16)
        layer = self._build_layer(logical_weight, logical_zeros, scales)

        method.process_weights_after_loading(layer)

        signed_weight = mock_pack.call_args.args[0]
        self.assertTrue(torch.equal(signed_weight.cpu(), logical_weight - 8))
        self.assertTrue(torch.equal(layer.awq_packed_weight.cpu(), packed_weight))
        self.assertTrue(torch.equal(layer.awq_antiquant_scale.cpu(), scales))
        self.assertTrue(
            torch.equal(
                layer.awq_antiquant_offset.cpu(),
                (8 - logical_zeros).to(scales.dtype),
            )
        )
        self.assertEqual(layer.awq_antiquant_group_size, 64)
        self.assertEqual(layer.awq_output_size, 8)
        self.assertNotIn("qweight", layer._parameters)
        self.assertNotIn("qzeros", layer._parameters)
        self.assertNotIn("scales", layer._parameters)

    def test_apply_uses_dense_weight(self):
        config = AscendAWQConfig.from_config({"bits": 4, "group_size": 4, "zero_point": True})
        method = AscendAWQLinearMethod(config)
        layer = torch.nn.Module()
        layer.register_parameter(
            "awq_dequant_weight",
            torch.nn.Parameter(
                torch.arange(16, dtype=torch.float32).reshape(4, 4),
                requires_grad=False,
            ),
        )
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        bias = torch.ones(4, dtype=torch.float32)

        out = method.apply(layer, x, bias)

        expected = x.matmul(layer.awq_dequant_weight) + bias
        self.assertTrue(torch.allclose(out, expected))

    @patch("vllm_ascend.quantization.awq_config.torch_npu.npu_weight_quant_batchmatmul")
    def test_apply_uses_npu_weight_quant_batchmatmul(self, mock_matmul):
        config = AscendAWQConfig.from_config({"bits": 4, "group_size": 64, "zero_point": True})
        method = AscendAWQLinearMethod(config)
        layer = torch.nn.Module()
        layer.register_parameter(
            "awq_packed_weight",
            torch.nn.Parameter(torch.zeros(128, 1, dtype=torch.int32), requires_grad=False),
        )
        layer.register_parameter(
            "awq_antiquant_scale",
            torch.nn.Parameter(torch.ones(2, 8, dtype=torch.float16), requires_grad=False),
        )
        layer.register_parameter(
            "awq_antiquant_offset",
            torch.nn.Parameter(torch.zeros(2, 8, dtype=torch.float16), requires_grad=False),
        )
        layer.awq_output_size = 8
        layer.awq_antiquant_group_size = 64
        x = torch.ones(2, 128, dtype=torch.float16)
        bias = torch.ones(8, dtype=torch.float16)
        mock_matmul.return_value = torch.ones(2, 8, dtype=torch.float16)

        out = method.apply(layer, x, bias)

        self.assertTrue(torch.equal(out, mock_matmul.return_value))
        mock_matmul.assert_called_once()
        _, kwargs = mock_matmul.call_args
        self.assertTrue(torch.equal(kwargs["x"], x))
        self.assertIs(kwargs["weight"], layer.awq_packed_weight)
        self.assertIs(kwargs["bias"], bias)
        self.assertEqual(kwargs["antiquant_group_size"], 64)
