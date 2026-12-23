"""DiT attention break points write their outputs into buffers allocated
before the break, so a replay refreshes the tensors the next captured segment
reads."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.attention import layer
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)


class _CountingImpl:
    def __init__(self):
        self.calls = 0

    def preprocess_qkv(self, qkv, _attn_metadata):
        return qkv

    def postprocess_output(self, output, _attn_metadata):
        return output

    def forward(self, q, k, v, attn_metadata=None):
        self.calls += 1
        return torch.full_like(q, float(self.calls))


def _attention(cls):
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    attention.attn_impl = _CountingImpl()
    attention.backend = AttentionBackendEnum.FA
    attention.is_cross_attention = False
    attention.sp_attention_mode = "ulysses"
    attention.sp_attention_mode_is_auto = False
    return attention


class TestAttentionBCGOutputs(unittest.TestCase):
    def _capture_and_replay(self, attention, *args, **kwargs):
        graph = bcg.BreakableCUDAGraph()
        capture = SimpleNamespace(
            end_current_segment=lambda: None,
            begin_next_segment=lambda: None,
            register_eager_call=graph._break_fns.append,
            retain_for_replay=lambda value: value,
        )
        with (
            patch.object(layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(
                layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch.object(layer, "get_sp_parallel_rank", return_value=0),
            patch.object(layer, "get_sp_world_size", return_value=1),
            patch.object(
                layer, "sequence_model_parallel_all_to_all_4D", lambda x, **_: x
            ),
            patch.object(layer, "sequence_model_parallel_all_gather", lambda x, **_: x),
        ):
            with bcg.use_breakable_capture_recorder(capture):
                captured = attention(*args, **kwargs)
            self.assertEqual(len(graph._break_fns), 1)
            self.assertIsNone(graph._break_fns[0]())
        return captured

    def test_cudnn_only_capture_uses_the_selected_backend_and_dense_arguments(self):
        q = torch.zeros(1, 32, 2, 128, dtype=torch.bfloat16)
        attention = _attention(layer.USPAttention)
        attention.capture_dense_attention = "cudnn"
        native = Mock(return_value="captured")
        eager_break = Mock(return_value="break")
        with (
            patch.object(layer, "eager_on_graph", return_value=eager_break),
            patch.object(layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(
                layer, "get_sequence_parallel_world_size", return_value=1
            ) as sp,
            patch.object(
                layer, "get_request_skip_softmax_params", return_value=None
            ) as skip,
            patch.object(layer, "get_forward_context") as context,
            patch.object(attention.attn_impl, "_use_cudnn_sdpa", create=True) as use,
        ):
            run = layer._make_breakable_attention_forward(native)
            context.return_value.quality = "lossless"
            context.return_value.attn_metadata = None
            attention.backend = AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
            use.return_value = True
            self.assertEqual(run(attention, q=q, k=q, v=q), "captured")
            self.assertEqual(
                run(attention, q, q, q, None, num_replicated_prefix=4), "captured"
            )
            self.assertEqual(
                run(
                    attention,
                    q,
                    q,
                    q,
                    None,
                    num_replicated_prefix=0,
                    num_replicated_suffix=0,
                    skip_sequence_parallel_override=False,
                ),
                "captured",
            )
            self.assertEqual(
                run(
                    attention,
                    q,
                    q,
                    q,
                    None,
                    skip_sequence_parallel_override=True,
                ),
                "captured",
            )
            self.assertEqual(run(attention, q, q, q, None, 4), "captured")
            self.assertEqual(run(attention, q, q, q, q), "break")
            self.assertEqual(run(attention, q, q, q, seq_lens=[32]), "break")
            use.return_value = False
            self.assertEqual(run(attention, q, q, q), "break")
            attention.backend = AttentionBackendEnum.TORCH_CUDNN_SDPA
            self.assertEqual(run(attention, q, q, q), "captured")
            skip.return_value = object()
            self.assertEqual(run(attention, q, q, q), "break")
            skip.return_value = None
            attention.backend = AttentionBackendEnum.FA
            self.assertEqual(run(attention, q, q, q), "break")
            attention.backend = AttentionBackendEnum.TORCH_CUDNN_SDPA
            context.return_value.quality = "high"
            self.assertEqual(run(attention, q, q, q), "break")
            attention.capture_dense_attention = False
            sp.reset_mock()
            self.assertEqual(run(attention, q, q, q), "break")
            sp.assert_not_called()

    def test_local_attention_replays_into_captured_output(self):
        q = torch.zeros(1, 4, 2, 3)
        output = self._capture_and_replay(_attention(layer.LocalAttention), q, q, q)
        self.assertTrue(torch.all(output == 1))

    def test_ulysses_attention_replays_into_captured_tuple(self):
        q = torch.zeros(1, 4, 2, 3)
        replicated_q = torch.zeros(1, 2, 2, 3)
        attention = _attention(layer.UlyssesAttention)
        output, replicated_output = self._capture_and_replay(attention, q, q, q)
        self.assertTrue(torch.all(output == 1))
        self.assertIsNone(replicated_output)

        output, replicated_output = self._capture_and_replay(
            attention,
            q,
            q,
            q,
            replicated_q=replicated_q,
            replicated_k=replicated_q,
            replicated_v=replicated_q,
        )
        self.assertEqual(output.shape, q.shape)
        self.assertEqual(replicated_output.shape, replicated_q.shape)
        self.assertTrue(torch.all(output == 2))
        self.assertTrue(torch.all(replicated_output == 2))

    def test_should_capture_cudnn_dense_attention_guards(self):
        cap = lambda maj, min_: SimpleNamespace(major=maj, minor=min_)
        ok_args = SimpleNamespace(
            enable_breakable_cuda_graph=True,
            lora_path=None,
            lora_paths=None,
            allow_request_lora_paths=False,
            dit_cpu_offload=False,
            dit_layerwise_offload=False,
        )
        with (
            patch.object(layer.current_platform, "is_cuda", return_value=True),
            patch.object(
                layer.current_platform,
                "get_device_capability",
                return_value=cap(12, 0),
            ),
            patch.object(layer, "model_parallel_is_initialized", return_value=True),
            patch.object(layer, "get_world_size", return_value=1),
            patch.object(
                layer.server_args_module, "get_global_server_args", return_value=ok_args
            ),
        ):
            self.assertEqual(layer.should_capture_cudnn_dense_attention(), "cudnn")
            self.assertFalse(layer.should_capture_cudnn_dense_attention(object()))

        # SM100 and SM103 enable; SM90 and non-CUDA (e.g. ROCm) stay False.
        for is_cuda, capability, expected in (
            (True, cap(10, 0), "cudnn"),
            (True, cap(10, 3), "cudnn"),
            (True, cap(12, 0), "cudnn"),
            (True, cap(9, 0), False),
            (False, cap(12, 0), False),
            (True, None, False),
        ):
            with (
                patch.object(layer.current_platform, "is_cuda", return_value=is_cuda),
                patch.object(
                    layer.current_platform,
                    "get_device_capability",
                    return_value=capability,
                ),
                patch.object(
                    layer, "model_parallel_is_initialized", return_value=False
                ),
                patch.object(
                    layer.server_args_module,
                    "get_global_server_args",
                    return_value=ok_args,
                ),
            ):
                self.assertEqual(layer.should_capture_cudnn_dense_attention(), expected)

        # Multi-GPU, LoRA, offload, and disabled BCG stay False.
        for world_size, overrides in (
            (2, {}),
            (1, {"enable_breakable_cuda_graph": False}),
            (1, {"lora_path": "adapter"}),
            (1, {"lora_paths": ["a"]}),
            (1, {"allow_request_lora_paths": True}),
            (1, {"dit_cpu_offload": True}),
            (1, {"dit_layerwise_offload": True}),
        ):
            bad_args = SimpleNamespace(**{**vars(ok_args), **overrides})
            with (
                patch.object(layer.current_platform, "is_cuda", return_value=True),
                patch.object(
                    layer.current_platform,
                    "get_device_capability",
                    return_value=cap(12, 0),
                ),
                patch.object(layer, "model_parallel_is_initialized", return_value=True),
                patch.object(layer, "get_world_size", return_value=world_size),
                patch.object(
                    layer.server_args_module,
                    "get_global_server_args",
                    return_value=bad_args,
                ),
            ):
                self.assertFalse(layer.should_capture_cudnn_dense_attention())


if __name__ == "__main__":
    unittest.main()
