"""WeLM MTP history across chunked prefill, verify, rejection and draft graphs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.welm_kernels_npu import launch_utils, oe_lookup, token_table
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    NgramEmbeddingInfo,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    NgramEmbeddingManager,
)
from sglang.srt.models.welmv4 import WelmModel
from sglang.srt.utils.device import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestWelmMtpOE(CustomTestCase):
    def setUp(self):
        self.device = "npu" if is_npu() else "cpu"
        if self.device == "cpu":
            self._interpret_kernels()
        # Each embedding row encodes its own hash index.
        self.vocabs = (127, 131, 137, 139)
        self.model = SimpleNamespace(
            is_nextn_model=True,
            config=SimpleNamespace(vocab_size=155008),
            oe_vocab_sizes=self.vocabs,
            oe_tables=[
                torch.arange(v, device=self.device)
                .to(torch.bfloat16)
                .view(-1, 1)
                .expand(-1, 512)
                .contiguous()
                for v in self.vocabs
            ],
            oe_shards=[(0, v, 0, v, v) for v in self.vocabs],
            _combine_oe=lambda hidden, out: out,
        )
        self.model.prefill_oe_ids = WelmModel.prefill_oe_ids.__get__(self.model)
        # Non-contiguous pool slots. Uncommitted history is deliberately dirty.
        self.table = torch.full((4, 20), 999, device=self.device, dtype=torch.int32)
        self.table[3, :1] = self.ids([5])
        self.table[1, :4] = self.ids([7, 9, 15, 23])
        self.batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=None,
            req_pool_indices=self.ids([3, 1]),
            seq_lens=self.ids([1, 4]),
            out_cache_loc=None,
            seq_lens_sum=5,
            extend_start_loc=self.ids([0, 1]),
            extend_seq_lens_cpu=[1, 2],
            ngram_embedding_info=NgramEmbeddingInfo.create(
                self.table, 2, self.device, self.ids([0, 2]), self.ids([1, 2])
            ),
        )

    def _interpret_kernels(self):
        # Exercise the actual arithmetic on CPU without changing TRITON_INTERPRET
        # for other tests. The Ascend frontend wraps constexpr tuples in .value.
        from triton.runtime.interpreter import InterpretedFunction

        class ConstexprTuple(tuple):
            @property
            def value(self):
                return self

        self.enterContext(patch.object(oe_lookup, "tuple", ConstexprTuple, create=True))
        for module in (launch_utils, oe_lookup):
            self.enterContext(
                patch.object(module, "_welmv4_vector_core_count", lambda _: 4)
            )
        for module, name in (
            (oe_lookup, "_welmv4_u32_remainder"),
            (oe_lookup, "_welmv4_oe_hash_prefill_4way_kernel"),
            (oe_lookup, "_welm_oe_previous"),
            (oe_lookup, "_welm_oe_lookup_kernel"),
            (token_table, "_welmv4_token_table_decode_update_kernel"),
            (token_table, "_welmv4_token_table_ragged_update_kernel"),
        ):
            fn = getattr(module, name).fn
            self.enterContext(patch.object(module, name, InterpretedFunction(fn)))

    def ids(self, values):
        return torch.tensor(values, device=self.device, dtype=torch.long)

    def check_rows(self, triples, *, selected=False):
        ids = self.ids([current for _, _, current in triples])
        hidden = torch.zeros((len(ids), 2048), device=self.device, dtype=torch.bfloat16)
        rows = WelmModel.embed(self.model, ids, self.batch, hidden, selected=selected)
        expected = []
        vocab = self.model.config.vocab_size
        for second, prev, current in triples:
            pair = current + prev * vocab
            triple = pair + second * vocab * vocab
            expected.append(
                [
                    ((value * 2654435761) & 0xFFFFFFFF) % v
                    for value, v in zip((pair, pair, triple, triple), self.vocabs)
                ]
            )
        self.assertEqual(rows[:, ::512].tolist(), expected)

    def test_shifted_prefill_tail_matches_chunk(self):
        # The first request is one token long. The second starts at prefix 2.
        self.check_rows([(0, 5, 11), (9, 15, 23), (15, 23, 29)])
        self.check_rows([(0, 5, 11), (15, 23, 29)], selected=True)

    def test_normal_decode_skips_chunked_prompt_and_graph_padding(self):
        token_table.welmv4_token_table_decode_update_npu(
            self.table,
            self.ids([11, 29, 33]),
            self.ids([3, 1, 0]),
            self.ids([1, 4, 0]),
            self.ids([1, 0, 0]).bool(),
            batch_size=2,
        )
        self.assertEqual(self.table[3, 1].item(), 999)
        self.assertEqual(self.table[1, 4].item(), 29)
        self.assertEqual(self.table[0, 0].item(), 999)

    def test_rejected_token_replaced_before_mixed_draft(self):
        manager = NgramEmbeddingManager(
            enabled=True, table=self.table, n=3, use_welm_token_table_kernels=True
        )
        batch = self.batch
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = SimpleNamespace(draft_token_num=3)
        batch.input_ids = self.ids([11, 32, 41, 29, 43, 47])
        manager.prepare_for_verify(batch)
        self.assertEqual(self.table[1, 5].item(), 43)

        # Slot 3 prefills two tokens. Slot 1 accepted only 29, then the
        # scheduler relayed 59 as a one-token mixed tail in place of 43.
        batch.forward_mode = ForwardMode.MIXED
        batch.extend_prefix_lens = self.ids([1, 5])
        batch.extend_seq_lens_cpu = [2, 1]
        batch.seq_lens = self.ids([3, 6])
        batch.input_ids = self.ids([11, 32, 59])
        manager.prepare_welm_mixed_tails(batch, num_prefill_rows=1)
        self.assertEqual(self.table[3, :3].tolist(), [5, 11, 32])
        self.assertEqual(self.table[1, 4:7].tolist(), [29, 59, 47])
        self.check_rows([(11, 32, 79), (29, 59, 73)], selected=True)

    def test_prebuilt_seeds_history_before_first_verify(self):
        manager = NgramEmbeddingManager(
            enabled=True, table=self.table, n=3, use_welm_token_table_kernels=True
        )
        batch = self.batch
        batch.forward_mode = ForwardMode.PREBUILT
        batch.reqs = [
            SimpleNamespace(full_untruncated_fill_ids=[5, 11]),
            SimpleNamespace(full_untruncated_fill_ids=[7, 9, 15, 23, 29]),
        ]
        self.table.fill_(999)
        manager.prepare_for_forward(batch, chunked_req=None)
        self.assertEqual(self.table[3, :3].tolist(), [5, 11, 999])
        self.assertEqual(self.table[1, :5].tolist(), [999, 999, 15, 23, 29])
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = SimpleNamespace(draft_token_num=2)
        batch.input_ids = self.ids([11, 32, 29, 43])
        manager.prepare_for_verify(batch)
        self.model.is_nextn_model = False
        self.check_rows([(0, 5, 11), (5, 11, 32), (15, 23, 29), (23, 29, 43)])

    def test_verify_tail_and_multiple_proposals(self):
        batch = self.batch
        manager = NgramEmbeddingManager(
            enabled=True, table=self.table, n=3, use_welm_token_table_kernels=True
        )
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = SimpleNamespace(draft_token_num=3)
        batch.input_ids = self.ids([11, 32, 41, 29, 43, 47])
        manager.prepare_for_verify(batch)
        self.assertTrue((self.table[0] == 999).all())
        self.model.is_nextn_model = False
        self.check_rows(
            [
                (0, 5, 11),
                (5, 11, 32),
                (11, 32, 41),
                (15, 23, 29),
                (23, 29, 43),
                (29, 43, 47),
            ]
        )

        # Reject the first proposal in slot 3; accept all in slot 1.
        self.model.is_nextn_model = True
        batch.forward_mode = ForwardMode.DRAFT_EXTEND_V2
        batch.spec_info = SimpleNamespace(
            num_tokens_per_req=3, num_accept_tokens=self.ids([1, 3])
        )
        batch.seq_lens.add_(3)
        self.check_rows([(5, 11, 13), (43, 47, 53)], selected=True)
        # Reusing static graph buffers with different acceptance must move the
        # history boundary and cannot use the capture-time acceptance.
        batch.spec_info.num_accept_tokens.copy_(self.ids([2, 1]))
        self.check_rows([(11, 32, 17), (23, 29, 59)], selected=True)

        batch.forward_mode = ForwardMode.DECODE
        batch.seq_lens.copy_(self.ids([3, 5]))
        bonus = self.ids([17, 59])
        batch.ngram_embedding_info.draft_predecessors = (bonus, None)
        self.check_rows([(32, 17, 71), (29, 59, 73)])
        batch.ngram_embedding_info.draft_predecessors = (self.ids([71, 73]), bonus)
        self.check_rows([(17, 71, 79), (59, 73, 83)])


if __name__ == "__main__":
    unittest.main()
