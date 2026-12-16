"""WeLM prefill contracts that do not require the custom MegaMoE wheel."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.hardware_backend.npu.moe import welm_megamoe
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    use_breakable_capture_recorder,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1, suite="extra-a-test-npu")


class TestWelmMegaMoE(CustomTestCase):
    def test_prefill_shared_expert_runs_once(self):
        from sglang.srt.models import welmv4

        hidden = torch.ones(2, 4, dtype=torch.bfloat16)
        layout = (2, None)
        calls = Mock()
        calls.topk.return_value = SimpleNamespace(
            topk_ids=torch.zeros(2, 1, dtype=torch.int32),
            topk_weights=torch.ones(2, 1),
        )
        calls.fused.return_value = hidden * 3
        calls.routed.return_value = hidden * 2
        calls.shared.return_value = hidden
        calls.overlap.side_effect = lambda x, expert: expert(x)
        mlp = SimpleNamespace(
            ep=True,
            use_multi_stream=True,
            router_weight_t=None,
            topk=calls.topk,
            experts=calls.routed,
            shared_expert=calls.shared,
            _forward_shared_expert=calls.shared,
        )
        # A batch can miss the threshold or a single layer can lack fused weights.
        overlap = ["topk", "overlap", "shared", "routed", "wait"]
        for op, batch_layout, disable, expected in (
            (calls.fused, layout, False, ["topk", "fused"]),
            (calls.fused, None, False, overlap),
            (None, layout, False, overlap),
            (None, layout, True, ["topk", "routed", "shared"]),
        ):
            mlp.prefill_megamoe = op
            calls.reset_mock()
            with (
                self.subTest(
                    bound=op is not None, layout=batch_layout, disable=disable
                ),
                patch.object(torch, "mm"),
                patch.object(torch, "get_device_module"),
                patch.object(torch.Tensor, "record_stream"),
                patch.object(
                    welmv4, "process_shared_expert", calls.overlap, create=True
                ),
                patch.object(welmv4, "wait_share_stream", calls.wait, create=True),
            ):
                result = welmv4.WelmMoE.forward(
                    mlp,
                    hidden,
                    "prefill",
                    disable_shared_overlap=disable,
                    megamoe_layout=batch_layout,
                )
                self.assertEqual([call[0] for call in calls.method_calls], expected)
                if expected == overlap:
                    self.assertIs(calls.overlap.call_args.args[0], hidden)
                torch.testing.assert_close(result, hidden * 3)

    def test_megamoe_stays_in_prompt_graph(self):
        hidden = torch.empty(32, 128, dtype=torch.bfloat16)
        ids = torch.empty(32, 2, dtype=torch.int32)
        weights = torch.empty(32, 2, dtype=torch.bfloat16)
        output = torch.empty_like(hidden)
        op = Mock(return_value=(output, None))
        recorder = Mock()
        with use_breakable_capture_recorder(recorder):
            result = welm_megamoe._run_megamoe(op, hidden, ids, weights)

        recorder.end_current_segment.assert_not_called()
        recorder.register_eager_call.assert_not_called()
        op.assert_called_once_with(hidden, ids, weights)
        self.assertIs(result, output)

    def test_shared_and_routed_weight_views(self):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                mx = dtype == torch.float8_e4m3fn
                experts = SimpleNamespace()
                shared = SimpleNamespace()
                mlp = SimpleNamespace(experts=experts, shared_expert=shared)
                expected = {}
                for name, prefix, proj, n, k in (
                    ("l1", "w13", "gate_up_proj", 128, 256),
                    ("l2", "w2", "down_proj", 256, 64),
                ):
                    routed = torch.empty(4, n, k, dtype=dtype)
                    dense = torch.empty(n, k, dtype=dtype)
                    linear = SimpleNamespace(weight=dense.t() if mx else dense)
                    setattr(shared, proj, linear)
                    setattr(experts, f"{prefix}_weight", routed.mT if mx else routed)
                    expected[f"{name}_weights"] = routed
                    expected[f"{name}_weights_shared"] = dense.unsqueeze(0)
                    if mx:
                        scales = torch.empty(4, n, k // 64, 2, dtype=torch.uint8)
                        setattr(
                            experts, f"{prefix}_weight_scale", scales.transpose(1, 2)
                        )
                        linear.weight_scale_inv = scales[0].transpose(0, 1)
                        scales = scales.view(torch.float8_e8m0fnu)
                        expected[f"{name}_weights_sf"] = scales
                        expected[f"{name}_weights_shared_sf"] = scales[:1]

                actual = welm_megamoe._weight_args(mlp, mx)
                self.assertEqual(actual.keys(), expected.keys())
                for name, weight in expected.items():
                    (view,) = actual[name]
                    self.assertEqual(view.shape, weight.shape)
                    self.assertEqual(view.dtype, weight.dtype)
                    self.assertTrue(view.is_contiguous())
                    self.assertEqual(view.data_ptr(), weight.data_ptr())

    def test_mixed_prefill_across_dp_ranks(self):
        width = welm_megamoe.WelmPrefillMegaMoE.dp_prefill_tokens
        extend, mixed = ForwardMode.EXTEND, ForwardMode.MIXED
        self.assertEqual(width([extend, extend], [128, 64]), 128)
        self.assertEqual(width([extend, mixed], [128, 132]), 132)
        self.assertEqual(width([mixed, mixed], [132, 64]), 132)
        self.assertEqual(width([ForwardMode.IDLE, extend], [0, 128]), 128)
        self.assertEqual(width([ForwardMode.IDLE, mixed], [0, 128]), 128)
        for other in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            self.assertEqual(width([extend, other], [128, 1]), 0)
            self.assertEqual(width([mixed, other], [128, 1]), 0)

    def _make_runtime(self, dp):
        experts = SimpleNamespace(
            moe_runner_config=SimpleNamespace(gemm1_clamp_limit=None),
            w13_weight=torch.empty(0, dtype=torch.bfloat16),
            w2_weight=torch.empty(0, dtype=torch.bfloat16),
        )
        proj = SimpleNamespace(weight=experts.w13_weight)
        mlp = SimpleNamespace(
            experts=experts,
            shared_expert=SimpleNamespace(
                gate_up_proj=proj, down_proj=proj, limit=None
            ),
            shared_expert_gate=None,
        )
        model = SimpleNamespace(
            parallel=SimpleNamespace(attn_tp_size=2, attn_dp_size=dp),
            layers=[SimpleNamespace(mlp=mlp)],
            first_mirror=1,
        )
        with (
            patch.object(welm_megamoe, "max_prefill_buffer_tokens", return_value=256),
            welm_megamoe.envs.WELM_NPU_MEGAMOE_PREFILL_TOKEN_THRESHOLD.override(128),
        ):
            return welm_megamoe.WelmPrefillMegaMoE(model)

    def test_mixed_prefill_keeps_decode_tail_before_padding(self):
        runtime = self._make_runtime(dp=1)
        # The last TP shard contains 62 prompt rows, one decode row and one pad.
        batch = SimpleNamespace(
            logical_forward_mode=ForwardMode.MIXED,
            welm_row_metadata=SimpleNamespace(
                normal=SimpleNamespace(max_rows=64, residual_slice=slice(64, 128))
            ),
            global_num_token_non_padded_cpu=127,
            input_ids=torch.zeros(128, dtype=torch.long),
        )
        graph = SimpleNamespace(
            storage=SimpleNamespace(seqused_q=torch.tensor([126, 1]))
        )
        for context in (None, graph):
            rows, padding = runtime.prefill_layout(batch, context)
            self.assertEqual(rows, 64)
            self.assertEqual(padding.flatten().tolist(), [False] * 63 + [True])
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            batch.logical_forward_mode = mode
            self.assertIsNone(runtime.prefill_layout(batch, None))

    def test_idle_rank_uses_common_prefill_width(self):
        runtime = self._make_runtime(dp=2)
        batch = SimpleNamespace(
            logical_forward_mode=ForwardMode.IDLE,
            welm_row_metadata=SimpleNamespace(
                normal=SimpleNamespace(max_rows=0, residual_slice=slice(0, 0))
            ),
            global_num_token_non_padded_cpu=0,
            welm_dp_prefill_tokens=128,
        )
        self.assertEqual(runtime.prefill_layout(batch, None), (64, None))
        for tokens in (0, 126, 257):
            batch.welm_dp_prefill_tokens = tokens
            self.assertIsNone(runtime.prefill_layout(batch, None))


if __name__ == "__main__":
    unittest.main()
