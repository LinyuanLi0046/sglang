"""WeLM target attention with native sinks and paged Full/SWA KV."""

from dataclasses import dataclass, field

import torch
import torch_npu
from sglang.kernels.welm_kernels_npu.decode_metadata import prepare_welm_decode_metadata
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_mode import ForwardMode


@dataclass
class WelmMetadata:
    block_tables: torch.Tensor
    block_tables_swa: torch.Tensor | None
    full_out_cache_loc_int64: torch.Tensor
    swa_out_cache_loc: torch.Tensor | None
    welm_flash_seqused_q: torch.Tensor
    welm_flash_seqused_kv: torch.Tensor
    cu_q: torch.Tensor
    scatter_full: torch.Tensor
    scatter_swa: torch.Tensor | None
    max_q: int = 1
    real_tokens: int = 0
    mirror_q: tuple | None = None
    schedules: dict = field(default_factory=dict)


class WelmFlashBackend(AttentionBackend):
    # The native Flash schedule reads device lengths on each replay.
    needs_cpu_seq_lens = False

    def __init__(self, runner):
        import cann_ops_transformer

        if runner.kv_cache_dtype != torch.bfloat16:
            raise ValueError(
                "WeLM native Flash requires a BF16 KV cache for both BF16 and ModelSlim MXFP8 weights"
            )
        self.flash = cann_ops_transformer.flash_attn
        self.flash_metadata = cann_ops_transformer.flash_attn_metadata
        self.device = runner.device
        self.req_table = runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.page_size = self.token_to_kv_pool.page_size
        self.swa_map = (
            runner.token_to_kv_pool_allocator.full_to_swa_index_mapping
            if runner.is_hybrid_swa
            else None
        )
        self.attn_mask = torch.ones(
            (2048, 2048), dtype=torch.int8, device=self.device
        ).triu_(1)
        self.graph_metadata = {}

    def _is_swa_layer(self, layer):
        return self.swa_map is not None and layer.sliding_window_size >= 0

    def _new_decode_metadata(self, bs, context):
        pages = (context + self.page_size - 1) // self.page_size
        table = torch.empty((bs, pages), dtype=torch.int32, device=self.device)
        slots = torch.empty(bs, dtype=torch.int64, device=self.device)
        used = torch.empty(bs, dtype=torch.int32, device=self.device)
        return WelmMetadata(
            table,
            torch.empty_like(table) if self.swa_map is not None else None,
            slots,
            torch.empty_like(slots) if self.swa_map is not None else None,
            used,
            torch.empty_like(used),
            torch.arange(bs + 1, dtype=torch.int32, device=self.device),
            torch.empty_like(used),
            torch.empty_like(used) if self.swa_map is not None else None,
            real_tokens=bs,
        )

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        # Captures of different batch sizes run serially on this runner.
        self.graph_storage = self._new_decode_metadata(max_bs, self.req_table.shape[1])

    def _update_decode(self, fb, md):
        prepare_welm_decode_metadata(
            req_to_token=self.req_table,
            req_ids=fb.req_pool_indices,
            seq_lens=fb.seq_lens,
            write_locs=fb.out_cache_loc,
            swa_map=self.swa_map,
            metadata=md,
            page_size=self.page_size,
        )
        self.forward_metadata = md

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        if not forward_batch.forward_mode.is_decode_or_idle():
            raise NotImplementedError(
                "WeLM Flash graph metadata currently supports target decode"
            )
        bs = forward_batch.batch_size
        if in_capture:
            storage = self.graph_storage
            self.graph_metadata[bs] = WelmMetadata(
                storage.block_tables[:bs],
                None if self.swa_map is None else storage.block_tables_swa[:bs],
                storage.full_out_cache_loc_int64[:bs],
                None if self.swa_map is None else storage.swa_out_cache_loc[:bs],
                storage.welm_flash_seqused_q[:bs],
                storage.welm_flash_seqused_kv[:bs],
                storage.cu_q[: bs + 1],
                storage.scatter_full[:bs],
                None if self.swa_map is None else storage.scatter_swa[:bs],
                real_tokens=bs,
            )
        self._update_decode(forward_batch, self.graph_metadata[bs])

    def init_forward_metadata_in_graph(self, forward_batch):
        # Each captured graph must record its own schedule producers.
        self.forward_metadata.schedules.clear()

    def init_forward_metadata(self, fb):
        bs = fb.batch_size
        context = fb.max_seq_len_host
        if context is None:
            context = (
                int(fb.seq_lens_cpu.max())
                if fb.seq_lens_cpu is not None and bs
                else self.req_table.shape[1]
            )
        context = max(1, min(context, self.req_table.shape[1]))
        if fb.forward_mode.is_decode_or_idle():
            self._update_decode(fb, self._new_decode_metadata(bs, context))
            return
        if fb.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            raise NotImplementedError(
                "WeLM target Flash requires ordinary prefill or decode"
            )
        locs = self.req_table[fb.req_pool_indices.long(), : context : self.page_size]
        columns = torch.arange(0, context, self.page_size, device=self.device)
        locs = locs.masked_fill(columns[None, :] >= fb.seq_lens[:, None], 0)
        full = torch.div(locs, self.page_size, rounding_mode="floor").int()
        real_tokens = sum(fb.extend_seq_lens_cpu)
        slots = fb.out_cache_loc[:real_tokens].long()
        swa_pages = swa_slots = None
        if self.swa_map is not None:
            swa_pages = torch.div(
                self.swa_map[locs.long()], self.page_size, rounding_mode="floor"
            ).int()
            swa_slots = self.swa_map[slots].long()
        q_lens = fb.extend_seq_lens.int()
        cu_q = torch.empty(bs + 1, dtype=torch.int32, device=self.device)
        cu_q[:1].zero_()
        torch.cumsum(q_lens, dim=0, dtype=torch.int32, out=cu_q[1:])
        self.forward_metadata = WelmMetadata(
            full,
            swa_pages,
            slots,
            swa_slots,
            q_lens,
            fb.seq_lens.int(),
            cu_q,
            slots.int(),
            None if swa_slots is None else swa_slots.int(),
            max_q=max(fb.extend_seq_lens_cpu, default=1),
            real_tokens=real_tokens,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 0

    def _attention(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        sinks=None,
        mirror_prefill=False,
    ):
        md = self.forward_metadata
        key, value = self.kv_layers.read(layer.layer_id).kv()
        key = key.view(-1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim)
        value = value.view(-1, self.page_size, layer.tp_v_head_num, layer.v_head_dim)
        window_pool = self._is_swa_layer(layer)
        if save_kv_cache:
            slots = md.scatter_swa if window_pool else md.scatter_full
            n = slots.numel()
            if n:
                torch_npu.npu_scatter_pa_kv_cache(
                    k[:n]
                    .reshape(n, layer.tp_k_head_num, layer.qk_head_dim)
                    .contiguous(),
                    v[:n]
                    .reshape(n, layer.tp_v_head_num, layer.v_head_dim)
                    .contiguous(),
                    key,
                    value,
                    slots,
                    cache_mode="Norm",
                )
        if mirror_prefill:
            if md.mirror_q is None:
                md.mirror_q = (
                    torch.arange(
                        md.welm_flash_seqused_q.numel() + 1,
                        dtype=torch.int32,
                        device=q.device,
                    ),
                    (md.welm_flash_seqused_kv > 0).int(),
                )
            cu_q, used_q = md.mirror_q
            max_q, rows = 1, used_q.numel()
        else:
            cu_q, used_q = md.cu_q, md.welm_flash_seqused_q
            max_q, rows = md.max_q, md.real_tokens
        if not rows:
            return q.new_zeros((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        window = layer.sliding_window_size
        args = dict(
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=None,
            seqused_q=used_q,
            seqused_kv=md.welm_flash_seqused_kv,
            max_seqlen_q=max_q,
            max_seqlen_kv=-1,
            mask_mode=4 if window >= 0 else 3,
            win_left=window,
            win_right=0 if window >= 0 else -1,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
        )
        geom = (
            mirror_prefill,
            layer.tp_q_head_num,
            layer.tp_k_head_num,
            layer.qk_head_dim,
            window,
        )
        if geom not in md.schedules:
            md.schedules[geom] = self.flash_metadata(*geom[1:4], **args)
        output, _ = self.flash(
            q[:rows].reshape(rows, layer.tp_q_head_num, layer.qk_head_dim).contiguous(),
            key,
            value,
            block_table=md.block_tables_swa if window_pool else md.block_tables,
            sinks=sinks,
            attn_mask=self.attn_mask,
            metadata=md.schedules[geom],
            softmax_scale=layer.scaling,
            return_softmax_lse=False,
            **args,
        )
        output = output.reshape(rows, -1)
        if q.shape[0] > rows:
            output = torch.nn.functional.pad(output, (0, 0, 0, q.shape[0] - rows))
        return output

    forward_extend = _attention
    forward_decode = _attention
    forward_mixed = _attention
