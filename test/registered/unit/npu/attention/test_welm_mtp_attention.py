"""WeLM linear MTP attention contracts, including the native metadata kernel."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.kernels.welm_kernels_npu import decode_metadata, launch_utils
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMultiStepDraftBackend,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.srt.mem_cache.kv.router import KVLayer, PartRoute
from sglang.srt.mem_cache.memory_pool import unwrap_write_loc, write_loc_is_physical
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_npu


class TestWelmMTPAttention(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = "npu" if is_npu() else "cpu"
        if self.device == "cpu":
            # Exercise the same Triton kernel on development hosts without CANN.
            from triton.runtime.interpreter import InterpretedFunction

            for name in (
                "_welm_decode_metadata_kernel",
                "_kv_length",
                "_store_page_block",
                "_page_id",
            ):
                fn = getattr(decode_metadata, name)
                self.enterContext(
                    patch.object(decode_metadata, name, InterpretedFunction(fn.fn))
                )
            self.enterContext(
                patch.object(launch_utils, "_welmv4_1d_grid", return_value=(2,))
            )

    def _backend(self, draft):
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.device = self.device
        backend.use_flash_attn = True
        backend.is_draft_worker = draft
        backend.is_hybrid_swa = True
        backend.graph_metadata = {}
        backend.page_size = 4
        backend.req_to_token = torch.arange(
            96, dtype=torch.int32, device=self.device
        ).reshape(3, 32)
        backend.full_to_swa_index_mapping = (
            torch.arange(128, dtype=torch.int64, device=self.device) + 16
        )
        backend._prepare_flash_attn_decode_metadata = (
            decode_metadata.prepare_welm_decode_metadata
        )
        backend.flash_attn_graph_geometries = [(False, 8, 2, 128, 511)]
        backend.flash_attn_metadata = Mock(
            side_effect=lambda *args, **kw: kw["seqused_kv"].clone()
        )
        return backend

    def _batch(self, mode, lengths):
        return SimpleNamespace(
            batch_size=3,
            forward_mode=mode,
            max_seq_len_host=7,
            spec_info=SimpleNamespace(num_tokens_per_req=3),
            seq_lens=torch.tensor(lengths, device=self.device),
            req_pool_indices=torch.tensor([1, 2, 0], device=self.device),
            out_cache_loc=torch.tensor([36, 37, 38, 71, 72, 73], device=self.device),
        )

    def test_verify_crosses_page_and_keeps_every_write_slot(self):
        backend = self._backend(draft=False)
        fb = self._batch(ForwardMode.TARGET_VERIFY, [4, 7, 0])
        backend.init_forward_metadata(fb)
        md = backend.forward_metadata
        self.assertEqual(md.block_tables.tolist(), [[8, 9, 0], [16, 17, 18], [0, 0, 0]])
        self.assertEqual(md.block_tables_swa[1].tolist(), [20, 21, 22])
        backend.init_cuda_graph_state(4, 12)
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        for metadata in (md, backend.forward_metadata):
            self.assertEqual(metadata.real_tokens, 9)
            self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 3, 6, 9])
            self.assertEqual(metadata.seqused_q.tolist(), [3, 3, 0])
            self.assertEqual(metadata.seq_lens.tolist(), [7, 10, 0])
            full = [36, 37, 38, 71, 72, 73, -1, -1, -1]
            swa = [52, 53, 54, 87, 88, 89, -1, -1, -1]
            self.assertEqual(metadata.scatter_full.tolist(), full)
            self.assertEqual(metadata.full_out_cache_loc_int64.tolist(), full)
            self.assertEqual(metadata.scatter_swa.tolist(), swa)
            self.assertEqual(metadata.swa_out_cache_loc.tolist(), swa)
        schedule = backend.flash_attn_metadata.call_args.kwargs
        self.assertEqual(schedule["max_seqlen_q"], 3)
        self.assertEqual((schedule["mask_mode"], schedule["win_left"]), (4, 511))
        fb.seq_lens.zero_()
        fb.out_cache_loc = None
        backend.init_forward_metadata_out_graph(fb)
        self.assertEqual(backend.forward_metadata.scatter_swa.tolist(), [-1] * 9)

    def test_draft_extend_excludes_rejected_rows_and_refreshes_graph(self):
        backend = self._backend(draft=True)
        fb = self._batch(ForwardMode.DRAFT_EXTEND_V2, [7, 10, 0])
        fb.spec_info.num_accept_tokens = torch.tensor([2, 1, 3], device=self.device)
        backend.init_cuda_graph_state(4, 12)
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        md = backend.forward_metadata
        self.assertEqual(md.real_tokens, 3)
        self.assertEqual(md.cu_seqlens_q.tolist(), [0, 1, 2, 3])
        self.assertEqual(md.seqused_q.tolist(), [1, 1, 0])
        self.assertEqual(md.seq_lens.tolist(), [6, 8, 0])
        self.assertEqual(md.block_tables_swa[1, :3].tolist(), [20, 21, 0])
        captured = next(iter(md.schedule_buffers.values()))
        md.scatter_swa.fill_(-1)
        fb.spec_info.num_accept_tokens.fill_(3)
        backend.init_forward_metadata_out_graph(fb)
        self.assertEqual(captured.tolist(), [7, 10, 0])
        self.assertEqual(md.block_tables_swa[1, :3].tolist(), [20, 21, 22])
        self.assertEqual(md.scatter_swa.tolist(), [-1, -1, -1])

    def test_target_writes_draft_swa_slots_for_prefill_and_verify(self):
        backend = self._backend(draft=False)
        backend.runner_ids = SimpleNamespace(window_storage="window_511")
        draft = KVLayer(
            route=PartRoute(sub_pool="window_511", part="kv", index=0),
            view=Mock(spec=NPUMHATokenToKVPool),
            view_layer_id=0,
            owner=False,
        )
        layer = SimpleNamespace(
            layer_id=0, tp_k_head_num=1, tp_v_head_num=1, qk_head_dim=8, v_head_dim=8
        )
        prompt = self._batch(ForwardMode.EXTEND, [7, 10, 0])
        prompt.max_seq_len_host = 10
        prompt.positions = torch.arange(6, device=self.device)
        prompt.extend_seq_lens_cpu = [3, 3, 0]
        prompt.extend_seq_lens = torch.tensor(
            prompt.extend_seq_lens_cpu, device=self.device
        )
        verify = self._batch(ForwardMode.TARGET_VERIFY, [4, 7, 0])
        for batch in (prompt, verify):
            backend.init_forward_metadata(batch)
            kv = torch.zeros(
                backend.forward_metadata.real_tokens, 8, device=self.device
            )
            backend._write_flash_kv(draft, layer, kv, kv, skip_negative_slots=True)
            call = draft.view.set_kv_buffer.call_args
            loc = call.args[1]
            self.assertTrue(write_loc_is_physical(loc))
            self.assertEqual(
                unwrap_write_loc(loc)[0][:6].tolist(), [52, 53, 54, 87, 88, 89]
            )
            self.assertEqual(call.kwargs["layer_id_override"], 0)
            self.assertTrue(call.kwargs["skip_negative_slots"])

    def test_frozen_decode_reuses_one_schedule_across_steps(self):
        backend = self._backend(draft=True)
        backend.init_forward_metadata = Mock(wraps=backend.init_forward_metadata)
        runner = Mock()
        runner.model_config.hf_config.architectures = ["WeLMV4MoeForCausalLMNextN"]
        with patch.object(
            AscendAttnMultiStepDraftBackend, "backend_cls", return_value=backend
        ):
            multi = AscendAttnMultiStepDraftBackend(
                runner, topk=1, speculative_num_steps=3
            )
        fb = self._batch(ForwardMode.DECODE, [4, 7, 0])
        multi.init_forward_metadata(fb)
        backend.init_forward_metadata.assert_called_once_with(fb)
        self.assertIs(multi.attn_backends[0], multi.attn_backends[1])
        self.assertEqual(backend.forward_metadata.seq_lens.tolist(), [4, 7, 0])


if __name__ == "__main__":
    unittest.main()
