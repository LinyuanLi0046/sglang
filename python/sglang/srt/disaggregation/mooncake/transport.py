from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import msgspec
import numpy as np

from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)


class Registration(msgspec.Struct, frozen=True):
    key: BufferKey
    ptr: int
    length: int
    # GPU index, or -1 for page-locked host memory.
    device: int


class MooncakeRemoteBuffers(RemoteBuffers):
    def __init__(self, session_id: str, bases: Dict[BufferKey, int]):
        self.session_id = session_id
        # Mooncake addresses a peer write by its absolute target address.
        self.bases = bases


class MooncakeHandle(Handle):
    def __init__(self, result: Result):
        self.result = result


class MooncakeTransport(Transport):
    """Transport over the process-wide Mooncake engine (or its Ascend subclass).

    write() and write_all() block until batch_transfer_sync returns, then report
    DONE or FAILED; the binding's async batch status call (v0.3.13.post1) also
    blocks. A timeout can leave transfers running after FAILED, for T_err of
    about 5 s (ADR #44186). The protocol's worker threads supply concurrency.
    """

    def __init__(self, *, engine, strict_registration: bool = False):
        # Shared with HiCache, the encoder and elastic EP: close() never destroys it.
        self._engine = engine
        self._strict_registration = strict_registration
        # (ptr, length) each key is registered with. Keys sharing a region share
        # one engine registration: double registration fails in the engine.
        self._registrations: Dict[BufferKey, Tuple[int, int]] = {}

    @property
    def session_id(self) -> str:
        return self._engine.get_session_id()

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        self.register_all(
            [Registration(key=key, ptr=ptr, length=length, device=device)]
        )

    def register_all(self, registrations: Sequence[Registration]) -> None:
        """Register in one batch_register call: Ascend's MemFabric merges
        overlapping 2 MiB aligned ranges only within one batch."""
        self.deregister(
            [
                r.key
                for r in registrations
                if self._registrations.get(r.key, (r.ptr, r.length))
                != (r.ptr, r.length)
            ]
        )
        # Strict PD registration must not publish a key until the engine
        # accepted it. A failed resume would otherwise skip it on retry.
        table = self._registrations
        if self._strict_registration:
            table = table.copy()
        registered_regions = set(table.values())
        new_regions = []
        for r in registrations:
            if r.length == 0:
                # Elided DSA index-K layers keep a 0-row buffer for alignment;
                # the engine rejects zero-length regions and nothing writes them.
                continue
            region = (r.ptr, r.length)
            if region not in registered_regions:
                registered_regions.add(region)
                new_regions.append(region)
            table[r.key] = region
        if new_regions:
            ptrs, lens = zip(*new_regions)
            if self._strict_registration:
                # A second RDMA session must register its own copy of each region.
                self._engine.batch_register(list(ptrs), list(lens), strict=True)
            else:
                self._engine.batch_register(list(ptrs), list(lens))
        self._registrations = table

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, preserving regions still held by other keys."""
        table = self._registrations
        if self._strict_registration:
            table = table.copy()
        released_regions = {table.pop(key) for key in keys if key in table}
        unused_regions = released_regions - set(table.values())
        if unused_regions:
            rc = self._engine.batch_deregister([ptr for ptr, _ in unused_regions])
            if self._strict_registration and rc != 0:
                raise RuntimeError(f"Mooncake memory deregistration failed (ret={rc})")
        self._registrations = table

    def import_registration(
        self, *, session_id: str, bases: Dict[BufferKey, int]
    ) -> MooncakeRemoteBuffers:
        """Import the current registration fields; the first write triggers
        the engine handshake with this session."""
        return MooncakeRemoteBuffers(session_id=session_id, bases=bases)

    def write(
        self,
        remote: MooncakeRemoteBuffers,
        src: BufferKey,
        dst: BufferKey,
        ranges: np.ndarray,
    ) -> MooncakeHandle:
        return self.write_all(remote, [Copy(src=src, dst=dst, ranges=ranges)])[0]

    def write_all(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> List[MooncakeHandle]:
        """Copy all ranges in one blocking batch and return its result handle.
        An empty copy list returns no handles."""
        if not copies:
            return []
        # uint64: XPU pointers can set bit 63.
        src_addrs = [
            np.uint64(self._registrations[c.src][0]) + c.ranges[:, 0] for c in copies
        ]
        dst_addrs = [np.uint64(remote.bases[c.dst]) + c.ranges[:, 1] for c in copies]
        lengths = [c.ranges[:, 2] for c in copies]
        ret = self._engine.batch_transfer_sync(
            remote.session_id,
            np.concatenate(src_addrs).tolist(),
            np.concatenate(dst_addrs).tolist(),
            np.concatenate(lengths).tolist(),
            # Decode waits on every PD write, so all of them ride the foreground lane.
            TransferIntent.FOREGROUND,
        )
        if ret == 0:
            return [MooncakeHandle(Result(Status.DONE))]
        # A timeout can return -1 while the batch still accesses memory.
        return [
            MooncakeHandle(
                Result(Status.FAILED, reason=f"batch_transfer_sync returned {ret}")
            )
        ]

    def prepare_layerwise_write(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> list[list[int]]:
        """Resolve a nonempty group without reading KV or mutating cached ranges."""
        # Add both uint64 bases together, keeping (src, dst, length) rows
        # intact until the single concatenation for the whole group.
        rows = np.concatenate(
            [
                c.ranges
                + np.array(
                    (self._registrations[c.src][0], remote.bases[c.dst], 0),
                    dtype=np.uint64,
                )
                for c in copies
            ]
        )
        return rows.T.tolist()

    def write_prepared(
        self, remote: MooncakeRemoteBuffers, batch: list[list[int]]
    ) -> int:
        """Return the engine status directly so the worker can poison failed sends."""
        src, dst, lengths = batch
        return self._engine.batch_transfer_sync(
            remote.session_id, src, dst, lengths, TransferIntent.FOREGROUND
        )

    def status(self, handle: MooncakeHandle) -> Result:
        return handle.result

    def send_probe(self, session_id: str) -> int:
        """Lifts the engine's blacklist of a failed session when it answers."""
        return self._engine.send_probe(session_id)

    def close(self) -> None:
        self.deregister(list(self._registrations))
