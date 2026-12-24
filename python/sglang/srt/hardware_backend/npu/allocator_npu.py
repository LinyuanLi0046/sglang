from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    alloc_extend_naive,
)
from sglang.srt.mem_cache.utils import get_num_new_pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache


class NPUPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: "KVCache",
        need_sort: bool,
    ):
        self._staged_reads = None
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.roundup = page_size - 1

    def guard_staged_reads(self, reads):
        # Network reads can complete out of order, unlike the forward stream
        # events in the parent allocator. Keep every unresolved dependency.
        if self._staged_reads is None:
            self._staged_reads = set()
        else:
            self._staged_reads = {r for r in self._staged_reads if not r.safe}
        self._staged_reads.update(reads)

    def _drain_staged_reads(self):
        if self._staged_reads:
            for read in self._staged_reads:
                read.wait_until_safe()
            self._staged_reads.clear()

    def merge_and_sort_free(self):
        if self.staged_pages:
            self._drain_staged_reads()
        super().merge_and_sort_free()

    def clear(self):
        # Reset makes all pages allocatable without a merge.
        self._drain_staged_reads()
        super().clear()

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if num_new_pages is None:
            num_new_pages_tensor = (
                (seq_lens + self.roundup) // self.page_size
                - (prefix_lens + self.roundup) // self.page_size
            ).sum()
            num_new_pages_item = num_new_pages_tensor.item()
        else:
            num_new_pages_item = num_new_pages
        if num_new_pages_item > len(self.free_pages):
            self.merge_and_sort_free()

        if num_new_pages_item > len(self.free_pages):
            return None

        from sglang.kernels.welm_kernels_npu.allocator import (
            NPU_ALLOC_EXTEND_BLOCK_SIZE,
            NPU_ALLOC_EXTEND_MAX_BATCH_SIZE,
            alloc_extend_kernel_npu,
        )

        bs = prefix_lens.shape[0]
        if bs == 0:
            out_indices = torch.empty(0, dtype=torch.int32, device=self.device)
        # tl.arange(0, PAGE_SIZE) requires a power-of-two tile.
        elif bs <= NPU_ALLOC_EXTEND_MAX_BATCH_SIZE and self.page_size.bit_count() == 1:
            out_indices = torch.empty(
                (extend_num_tokens,),
                dtype=torch.int64,
                device=self.device,
            )
            extend_lens_cpu = seq_lens_cpu - prefix_lens_cpu
            max_extend_per_request = int(extend_lens_cpu.max().item())
            num_token_chunks = max(
                1,
                (max_extend_per_request + NPU_ALLOC_EXTEND_BLOCK_SIZE - 1)
                // NPU_ALLOC_EXTEND_BLOCK_SIZE,
            )
            alloc_extend_kernel_npu[(bs, num_token_chunks)](
                prefix_lens,
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                num_new_pages_item,
                MAX_BATCH_SIZE=NPU_ALLOC_EXTEND_MAX_BATCH_SIZE,
                PAGE_SIZE=self.page_size,
                BLOCK_SIZE=NPU_ALLOC_EXTEND_BLOCK_SIZE,
            )
        else:
            out_indices = torch.empty(
                (extend_num_tokens,),
                dtype=torch.int32,
                device=self.device,
            )
            alloc_extend_naive(
                prefix_lens,
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                self.page_size,
                self.device,
            )

        out_indices = out_indices.int()
        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages_item:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )

        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        need_new_pages = (seq_lens % self.page_size == 1).int()
        end_new_pages = torch.cumsum(need_new_pages, 0)
        start_new_pages = end_new_pages - need_new_pages
        if num_new_pages == 0:
            out_indices = last_loc + 1
        else:
            start_new_pages = start_new_pages.clamp(max=num_new_pages - 1)
            out_indices = (last_loc + 1) * (1 - need_new_pages) + self.free_pages[
                start_new_pages
            ] * self.page_size * need_new_pages

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices.int()

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.free_group is None:
            device = free_index.device
            free_page_indices = torch.unique(free_index.cpu() // self.page_size)
            self._release_page_ids(free_page_indices.to(device))
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

        if self.debug_mode:
            assert len(torch.unique(self.free_pages)) == len(self.free_pages)
