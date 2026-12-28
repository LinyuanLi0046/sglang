"""CPU reference checks for the WeLM target / NextN interface."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import welmv4, welmv4_nextn
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.modules import welm_attention_gqa_preprocess as qkv


def _empty(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


def _attention(base, mx):
    attn = nn.Module()
    attn.q_size, attn.kv_size = 4, 2
    attn.is_mx = mx
    proj = attn.qkv_proj = nn.Linear(2, 8, dtype=torch.bfloat16)
    proj.weight.data.copy_(torch.arange(16).reshape(8, 2) + base)
    proj.bias.data.copy_(torch.arange(8) + base)
    if mx:
        proj.weight_scale = nn.Parameter(
            torch.arange(8).view(-1, 1) + base, requires_grad=False
        )
    return attn


class TestWelmMTPAllocation(CustomTestCase):
    def setUp(self):
        self.batch = batch = Mock(device="cpu", seq_lens_cpu=None)
        batch.model_config.hf_config.architectures = ["WeLMV4MoeForCausalLM"]
        batch.spec_algorithm = SpeculativeAlgorithm.EAGLE
        batch.token_to_kv_pool_allocator.page_size = 128
        batch.req_to_token_pool.row_width = 256
        batch.reqs = [self.req(122)]
        # Two speculative steps reserve two three-token windows.
        ahead = patch(
            "sglang.srt.mem_cache.allocation_sizing.get_decode_ahead", return_value=6
        )
        ahead.start()
        self.addCleanup(ahead.stop)

    @staticmethod
    def req(length):
        return NS(
            decode_batch_idx=0, kv=Mock(kv_allocated_len=128, kv_committed_len=length)
        )

    def test_no_growth_keeps_accounting_without_copy(self):
        batch = self.batch
        with (
            patch.object(eagle_utils, "_is_npu", True),
            patch.object(torch.Tensor, "to") as copy,
        ):
            eagle_utils.eagle_prepare_for_decode(batch)
            copy.assert_not_called()
            self.assertEqual(batch.max_seq_len_host, 128)
            self.assertEqual(batch.reqs[0].decode_batch_idx, 1)
            batch.reqs[0].kv.allocate_spec_decode.assert_called_once_with(128)
            batch.req_to_token_pool.row_width = 127
            with self.assertRaisesRegex(RuntimeError, "row width"):
                eagle_utils.eagle_prepare_for_decode(batch)

    def test_one_request_crosses_page(self):
        self.batch.reqs.append(self.req(123))
        with (
            patch.object(eagle_utils, "_is_npu", True),
            patch.object(
                eagle_utils, "async_h2d_stack", wraps=eagle_utils.async_h2d_stack
            ) as stack,
            patch.object(eagle_utils, "alloc_for_spec_decode") as alloc,
        ):
            eagle_utils.eagle_prepare_for_decode(self.batch)
        stack.assert_called_once()
        args = alloc.call_args.kwargs
        self.assertEqual(args["num_needed_tokens"], 128)
        self.assertEqual(args["cur_kv_lens"].tolist(), [128, 128])
        self.assertEqual(args["nxt_kv_lens"].tolist(), [128, 256])

    def test_other_paths_keep_both_copies(self):
        welm = "WeLMV4MoeForCausalLM"
        for npu, algo, arch in (
            (True, SpeculativeAlgorithm.EAGLE, "Other"),
            (True, SpeculativeAlgorithm.NGRAM, welm),
            (True, SpeculativeAlgorithm.EAGLE3, welm),
            (False, SpeculativeAlgorithm.EAGLE, welm),
        ):
            self.batch.spec_algorithm = algo
            self.batch.model_config.hf_config.architectures = [arch]
            with (
                patch.object(eagle_utils, "_is_npu", npu),
                patch.object(torch.Tensor, "to") as copy,
            ):
                eagle_utils.eagle_prepare_for_decode(self.batch)
                self.assertEqual(copy.call_count, 2)


class TestWelmMTP(CustomTestCase):
    def setUp(self):
        parallel = NS(
            attn_tp_size=1,
            attn_tp_rank=0,
            tp_rank=0,
            tp_size=1,
            attn_dp_size=1,
            attn_dp_enabled=False,
        )
        patcher = patch.object(
            forward_batch_info, "get_parallel", return_value=parallel
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.parallel = parallel
        self.draft = _empty(welmv4_nextn.WelmNextNModel)
        self.draft.parallel = parallel
        self.draft.enorm = self.draft.hnorm = self.draft.eh_proj = nn.Identity()
        self.draft.embed = Mock(
            side_effect=lambda ids, *a, **k: ids.float().view(-1, 1)
        )

    def test_draft_checkpoint_and_shared_modules(self):
        keys = [
            "enorm.weight",
            "hnorm.weight",
            "eh_proj.bias",
            "shared_head.norm.weight",
            "self_attn.k_proj.weight",
            "mlp.experts.7.up_proj.weight",
            "shared_head.head.weight",
            "embed_tokens.weight",
        ]
        weights = [(f"model.layers.48.{key}", i) for i, key in enumerate(keys)]
        weights.append(("model.layers.47.mlp.experts.7.up_proj.weight", 8))
        mapped = dict(welmv4_nextn._draft_weights(weights, 48))
        self.assertEqual(
            mapped,
            {
                "model.enorm.weight": 0,
                "model.hnorm.weight": 1,
                "model.eh_proj.bias": 2,
                "model.shared_head.norm.weight": 3,
                "model.layers.0.self_attn.k_proj.weight": 4,
                "model.layers.0.mlp.experts.7.up_proj.weight": 5,
            },
        )
        target = NS(
            embed_tokens=nn.Embedding(5, 2),
            oe_vocab_sizes=(5,),
            oe_tables=[object()],
            oe_shards=[(0, 5)],
            oe_gate_up_proj=nn.Identity(),
        )
        draft = _empty(welmv4_nextn.EntryClass)
        draft.model = self.draft
        head = nn.Linear(2, 5)
        draft.set_embed_and_head(target, head)
        self.assertIs(draft.lm_head, head)
        for field in ("embed_tokens", "oe_tables", "oe_shards", "oe_gate_up_proj"):
            self.assertIs(getattr(draft.model, field), getattr(target, field))

    def test_load_staged_qkv_uses_real_shard_names(self):
        model = _empty(welmv4.EntryClass)
        model.config = NS(num_hidden_layers=48, num_experts=1)
        model.model = _empty(welmv4.WelmModel)
        model.model.mtp_source = 0
        proj = model.model.mtp_proj = nn.Linear(1, 3, bias=False)

        def load(param, value, shard):
            param["qkv".index(shard)].copy_(value)

        proj.weight.weight_loader = load
        weights = [
            (f"model.layers.48.self_attn.{part}_proj.weight", torch.tensor([i + 1.0]))
            for i, part in enumerate("qkv")
        ]
        with patch.object(model, "post_load_weights") as finish:
            with self.assertRaisesRegex(ValueError, "missing .*v"):
                model.load_weights(weights[:2])
            finish.assert_not_called()
            model.load_weights(weights)
            finish.assert_called_once()
        self.assertEqual(proj.weight.flatten().tolist(), [1, 2, 3])

    def test_prefill_graph_replay_slices_both_outputs(self):
        from sglang.srt.hardware_backend.npu.graph_runner.welm_prefill_graph import (
            WelmPrefillGraphAdapter,
        )

        graph = WelmPrefillGraphAdapter.__new__(WelmPrefillGraphAdapter)
        graph._keys = Mock(return_value=("prompt", "mirror"))
        x = torch.arange(8).reshape(4, 2)
        backend = Mock()
        backend.replay.side_effect = [None, (x, x + 10)]
        graph.runner = NS(backend=backend)
        batch = NS(_original_batch_size=2, batch_size=4)
        static = NS(input_ids=torch.arange(8))
        (norm, pre_norm), trimmed = graph.replay(batch, static)
        self.assertTrue(trimmed)
        torch.testing.assert_close(norm, x[:2])
        torch.testing.assert_close(pre_norm, x[:2] + 10)

    def test_separate_runners_match_same_model_mirror(self):
        for mx in (False, True):
            with self.subTest(mx=mx):
                model = _empty(welmv4.EntryClass)
                model.model = NS(parallel=NS(attn_tp_size=4))
                src, dest = _attention(0, mx), _attention(40, mx)
                src_ref, dest_ref = _attention(0, mx), _attention(40, mx)
                model._pack_mirror(src_ref, dest_ref.qkv_proj, dest_ref)
                model._pack_mirror(src, _attention(40, mx).qkv_proj)
                model._pack_mirror(None, dest.qkv_proj, dest)
                for actual, expected in ((src, src_ref), (dest, dest_ref)):
                    if mx:
                        for key in ("weight", "bias", "weight_scale", "output_sizes"):
                            torch.testing.assert_close(
                                getattr(actual.qkv_proj, key),
                                getattr(expected.qkv_proj, key),
                            )
                    else:
                        torch.testing.assert_close(
                            actual.qkv_proj_weight, expected.qkv_proj_weight
                        )
                        torch.testing.assert_close(
                            actual.qkv_proj_bias, expected.qkv_proj_bias
                        )
                source = src.qkv_proj.weight if mx else src.qkv_proj_weight
                query = dest.qkv_proj.weight if mx else dest.qkv_proj_weight
                torch.testing.assert_close(
                    source[-4:], _attention(40, mx).qkv_proj.weight[4:]
                )
                torch.testing.assert_close(
                    query, _attention(40, mx).qkv_proj.weight[:4]
                )
                if mx:
                    self.assertEqual(
                        src.qkv_proj.weight_scale.flatten().tolist(),
                        [*range(8), 44, 45, 46, 47],
                    )
                    self.assertEqual(dest.qkv_proj.output_sizes, [16])

    def test_ragged_prompt_accepts_full_and_trimmed_hidden(self):
        rows = forward_batch_info.build_welm_layer_row_metadata(
            [5], mirror_full_rows=[2], mirror_trim=[True]
        )
        ids, positions = torch.arange(11, 16), torch.tensor([7, 8, 0, 1, 2])
        full = torch.arange(5).reshape(5, 1)
        for previous in (full, full[[1, 4]]):
            batch = NS(
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens=torch.tensor([2, 3]),
                hidden_states_backup=previous,
                spec_info=NS(hidden_states=full),
            )
            hidden, pos, _, tail = self.draft.prepare_draft_inputs(
                ids, positions, batch, None, rows
            )
            self.assertEqual(tail.tolist(), [1, 4])
            self.assertEqual(pos.tolist(), [8, 2])
            self.assertEqual(hidden.tolist(), [[12, 1], [15, 4]])
            self.assertTrue(self.draft.embed.call_args.kwargs["selected"])

    def test_acceptance_selects_before_embedding_then_freezes_position(self):
        rows = forward_batch_info.build_welm_layer_row_metadata([8])
        ids, positions = (
            torch.arange(20, 28),
            torch.tensor([7, 8, 9, 10, 127, 128, 129, 130]),
        )
        spec = NS(
            hidden_states=torch.arange(8).reshape(8, 1),
            num_tokens_per_req=4,
            select_index=torch.tensor([0, 6]),
        )
        batch = NS(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2, spec_info=spec, batch_size=2
        )
        hidden, pos, geometry, tail = self.draft.prepare_draft_inputs(
            ids, positions, batch, None, rows
        )
        self.assertEqual(hidden.tolist(), [[20, 0], [26, 6]])
        self.assertEqual(pos.tolist(), [7, 129])
        self.assertEqual(geometry.normal.full_rows_cpu, [2])
        self.assertIsNone(tail)
        self.assertEqual(self.draft.embed.call_args.args[0].tolist(), [20, 26])
        batch.forward_mode = ForwardMode.DECODE
        batch.seq_lens = torch.tensor([8, 130, 0])
        spec.hidden_states = spec.hidden_states[:3]
        for step in (1, 2):
            _, pos, _, _ = self.draft.prepare_draft_inputs(
                ids[:3], batch.seq_lens + step, batch, None, rows
            )
            self.assertEqual(pos.tolist(), [7, 129, 0])

    def test_draft_extend_pads_only_the_query_rows(self):
        rows = forward_batch_info.build_welm_layer_row_metadata([12])
        spec = NS(
            hidden_states=torch.arange(12).reshape(12, 1),
            num_tokens_per_req=4,
            select_index=torch.tensor([2, 7]),
        )
        batch = NS(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2, batch_size=3, spec_info=spec
        )
        hidden, pos, geometry, _ = self.draft.prepare_draft_inputs(
            torch.arange(12), torch.arange(12), batch, None, rows
        )
        self.assertEqual(geometry.normal.full_rows_cpu, [3])
        self.assertEqual(pos.tolist(), [2, 7, 0])
        self.assertEqual(hidden.tolist(), [[2, 2], [7, 7], [0, 0]])
        self.assertEqual(spec.select_index.tolist(), [2, 7])

    def test_target_writes_all_mtp_rows_and_returns_pre_norm(self):
        model = _empty(welmv4.WelmModel)
        model.parallel = self.parallel
        model.ep = model.enable_weight_prefetch = False
        model.prefill_overlap = model.welm_megamoe = None
        # The last ordinary layer now cuts to the tail before Mirror starts.
        model.first_mirror = 2
        model.first_tail_layer = 1
        model.mtp_source = 0
        model.mtp_cache = (object(), object())
        model.norm = Mock(weight=torch.ones(1), side_effect=lambda h: (h * 2, None))
        x = torch.arange(6).float().reshape(3, 2)
        model.embed = Mock(return_value=x)

        def source(h, pos, batch, kv, tail, **kwargs):
            kv[0] = None if direct else (h + 2, h + 3)
            return h

        def layer(i, attn):
            return NS(
                layer_id=i,
                self_attn=attn,
                prepare_attention=lambda h, r: (h, h),
                prepare_moe=lambda h, r: (h, r),
                mlp=lambda h, *args, **kw: h + 1,
            )

        ordinary = Mock(mirror_source=None, side_effect=lambda h, *args, **kw: h)
        ordinary.prepare_qkv.return_value = ((x + 20, None, None, True), None)
        model.layers = [layer(0, source), layer(1, ordinary)]
        rows = forward_batch_info.build_welm_layer_row_metadata(
            [3], mirror_full_rows=[2], mirror_trim=[True]
        )
        batch = NS(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor([1, 2]),
            welm_row_metadata=rows,
        )
        for direct in (False, True):
            with (
                self.subTest(direct=direct),
                patch.object(welmv4, "write_mirror_kv", create=True) as write,
                patch.object(
                    welmv4,
                    "prepare_prefill_tail",
                    qkv.prepare_prefill_tail,
                    create=True,
                ),
            ):
                (norm, previous), trimmed = model(
                    torch.arange(3), torch.arange(3), batch
                )
                self.assertTrue(trimmed)
                self.assertEqual(write.call_count, 0 if direct else 1)
                if not direct:
                    self.assertIs(write.call_args.args[3], model.mtp_cache[1])
                    torch.testing.assert_close(write.call_args.args[2], (x + 2, x + 3))
                torch.testing.assert_close(
                    ordinary.call_args.kwargs["prepared_q"], x[[0, 2]] + 20
                )
                torch.testing.assert_close(previous, x[[0, 2]] + 2)
                torch.testing.assert_close(norm, previous * 2)

    def test_nextn_prompt_does_not_slice_selected_positions_twice(self):
        draft = self.draft
        draft.ep = draft.enable_weight_prefetch = False
        draft.prefill_overlap = draft.welm_megamoe = None
        draft.first_mirror = draft.first_tail_layer = 0
        draft.shared_head = NS(
            norm=Mock(weight=torch.ones(1), side_effect=lambda h: (h, None))
        )
        attn = Mock(mirror_source=None, side_effect=lambda h, *args, **kwargs: h)
        draft.layers = [
            NS(
                layer_id=0,
                self_attn=attn,
                prepare_attention=lambda h, r: (h, h),
                prepare_moe=lambda h, r: (h, r),
                mlp=lambda h, *args, **kw: h,
            )
        ]
        batch = NS(
            forward_mode=ForwardMode.MIXED,
            extend_seq_lens=torch.tensor([4, 1]),
            spec_info=NS(hidden_states=torch.tensor([[11], [12]])),
            welm_row_metadata=forward_batch_info.build_welm_layer_row_metadata(
                [5], mirror_full_rows=[2], mirror_trim=[True]
            ),
        )
        (_, previous), trimmed = draft(
            torch.arange(5), torch.tensor([7, 8, 9, 10, 19]), batch
        )
        self.assertTrue(trimmed)
        self.assertEqual(attn.call_args.args[1].tolist(), [10, 19])
        self.assertIsNone(attn.call_args.args[3])
        self.assertEqual(attn.call_args.args[4].tolist(), [3, 4])
        self.assertEqual(previous.tolist(), [[3, 11], [4, 12]])

    def test_fused_mtp_writes_use_draft_swa_route(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )
        from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool

        source = _empty(welmv4.WelmAttention)
        source.head_dim = 4
        source.k_norm = NS(eps=1e-5)
        source.rotary_emb = object()
        consumer = NS(
            attn=NS(
                layer_id=0,
                tp_k_head_num=1,
                tp_v_head_num=1,
                qk_head_dim=4,
                v_head_dim=4,
            ),
            rotary_emb=source.rotary_emb,
            k_norm=NS(weight=torch.ones(4, dtype=torch.bfloat16), eps=1e-5),
        )
        target = _empty(welmv4.EntryClass)
        target.model = NS(layers=[NS(self_attn=source)], mtp_source=0)
        draft = NS(model=NS(layers=[NS(self_attn=consumer)]))
        buffers = tuple(torch.zeros(8, 4, dtype=torch.bfloat16) for _ in range(2))
        route = NS(
            owner=False,
            view=NPUMHATokenToKVPool.__new__(NPUMHATokenToKVPool),
            kv=lambda: buffers,
        )
        pool = NS(layer_router=NS(layer=Mock(return_value=route)))
        target.bind_mtp_cache(draft, pool)
        pool.layer_router.layer.assert_called_once_with(0)
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_flash_attn = True
        backend.forward_metadata = NS(
            full_out_cache_loc_int64=torch.tensor([3, 4, -1]),
            swa_out_cache_loc=torch.tensor([6, 7, -1]),
        )
        with patch.object(qkv, "get_attn_backend", return_value=backend):
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.TARGET_VERIFY,
            ):
                batch = NS(forward_mode=mode, welm_row_metadata=NS(can_trim=True))
                k, v, gamma, slots = qkv._mirror_write_target(source, batch, 3)
                self.assertEqual(
                    (k.data_ptr(), v.data_ptr()), tuple(t.data_ptr() for t in buffers)
                )
                self.assertEqual(gamma.data_ptr(), consumer.k_norm.weight.data_ptr())
                self.assertEqual(slots.tolist(), [6, 7, -1])
            # Other target consumers still need their raw KV at verification.
            source.bind_mirror_target(consumer)
            self.assertIsNone(qkv._mirror_write_target(source, batch, 3))
            consumer.rotary_emb = object()
            source.bind_mirror_target(consumer, route)
            self.assertIsNone(qkv._mirror_write_target(source, batch, 3))


if __name__ == "__main__":
    unittest.main()
