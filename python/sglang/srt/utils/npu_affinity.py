"""Plan Ascend CPU affinity before initialization and apply it once at startup."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import psutil

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class NpuAffinityError(RuntimeError):
    """A recoverable failure to query topology or apply CPU affinity."""


@dataclass(frozen=True)
class NpuAffinityAssignment:
    logical_npu_id: int
    physical_npu_id: int
    numa_node: int
    physical_core_keys: tuple[tuple[int, int], ...]
    logical_cpu_ids: tuple[int, ...]


def parse_cpu_list(value: str) -> frozenset[int]:
    """Parse a Linux CPU list such as 0-95,192-287."""
    cpus = set()
    for item in value.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
        if not match:
            raise ValueError(f"Invalid CPU list {value!r}")
        start = int(match[1])
        end = int(match[2]) if match[2] else start
        if end < start:
            raise ValueError(f"Invalid CPU range {item!r}")
        cpus.update(range(start, end + 1))
    return frozenset(cpus)


def format_cpu_list(cpu_ids: Iterable[int]) -> str:
    values = sorted(set(cpu_ids))
    if not values:
        return ""
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = value
        previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def resolve_physical_npu_id(logical_npu_id: int) -> int:
    if logical_npu_id < 0:
        raise NpuAffinityError(f"Invalid runtime NPU id {logical_npu_id}")
    for name in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        tokens = [s.strip() for s in raw.split(",")]
        if not all(token.isdecimal() for token in tokens):
            raise NpuAffinityError(f"Invalid NPU ids in {name}={raw!r}")
        ids = list(map(int, tokens))
        if len(set(ids)) != len(ids):
            raise NpuAffinityError(f"Duplicate NPU ids in {name}={raw!r}")
        if logical_npu_id >= len(ids):
            raise NpuAffinityError(
                f"Runtime NPU id {logical_npu_id} is outside {name}={raw!r}"
            )
        return ids[logical_npu_id]
    return logical_npu_id


def _parse_npu_smi_topology_output(output: str) -> dict[int, frozenset[int]]:
    header = None
    masks = {}
    links = {"X", "SYS", "PHB", "PIX", "PXB", "SIO", "UB", "NA"}
    for line in output.splitlines():
        fields = line.split()
        if fields[-2:] == ["CPU", "Affinity"]:
            labels = fields[:-2]
            if not labels or not all(re.fullmatch(r"NPU\d+", s) for s in labels):
                raise NpuAffinityError(f"Invalid npu-smi header {line!r}")
            header = {int(label[3:]) for label in labels}
            if len(header) != len(labels):
                raise NpuAffinityError(f"Duplicate NPU ids in {line!r}")
            continue
        if not fields or not re.fullmatch(r"NPU\d+", fields[0]):
            continue
        device = int(fields[0][3:])
        if device in masks:
            raise NpuAffinityError(f"Duplicate NPU{device} in npu-smi topology")
        if len(fields) < 3 or not links.issuperset(fields[1:-1]):
            raise NpuAffinityError(f"Unsupported topology row {line!r}")
        if header is not None and len(fields) != len(header) + 2:
            raise NpuAffinityError(f"Wrong number of NPU columns in {line!r}")
        masks[device] = parse_cpu_list(fields[-1])
    if not masks or (header is not None and masks.keys() != header):
        raise NpuAffinityError(
            f"npu-smi rows {sorted(masks)} do not match the topology header {header}"
        )
    return masks


@dataclass(frozen=True)
class _NpuTopology:
    masks: dict[int, frozenset[int]]
    numa_nodes: dict[int, int]
    siblings: dict[tuple[int, int], set[int]]


@lru_cache(maxsize=1)
def query_npu_smi_topology() -> _NpuTopology:
    """Cross-check NPU locality against sysfs and the online SMT topology."""
    root = Path("/sys/devices/system")
    try:
        output = subprocess.check_output(
            ["npu-smi", "info", "-t", "topo"], text=True, timeout=10
        )
        masks = _parse_npu_smi_topology_output(output)
        online = parse_cpu_list((root / "cpu/online").read_text())
        nodes = {}
        for path in (root / "node").glob("node[0-9]*/cpulist"):
            value = path.read_text().strip()
            if value:  # A memory-only node has no CPUs.
                nodes[int(path.parent.name[4:])] = parse_cpu_list(value)

        output = subprocess.check_output(
            ["lscpu", "-p=CPU,CORE,SOCKET,NODE"], text=True, timeout=10
        )
        siblings = defaultdict(set)
        cpu_nodes = {}
        for line in output.splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            cpu, core, socket, node = map(int, line.split(","))
            if min(cpu, core, socket, node) < 0 or cpu in cpu_nodes:
                raise NpuAffinityError(f"Invalid lscpu topology row {line!r}")
            if cpu in online:
                siblings[socket, core].add(cpu)
                cpu_nodes[cpu] = node
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise NpuAffinityError(f"Failed to query NPU/CPU topology: {exc}") from exc

    if online != cpu_nodes.keys():
        raise NpuAffinityError("lscpu is missing online CPUs")
    numa_nodes = {}
    for device, mask in masks.items():
        matches = [node for node, cpus in nodes.items() if mask <= cpus]
        if not mask <= online or len(matches) != 1:
            raise NpuAffinityError(
                f"NPU{device} needs online CPUs in exactly one NUMA node, "
                f"got {format_cpu_list(mask)} with matching nodes {matches}"
            )
        if any(cpu_nodes[cpu] != matches[0] for cpu in mask):
            raise NpuAffinityError(f"lscpu and sysfs disagree on NUMA for NPU{device}")
        numa_nodes[device] = matches[0]
    return _NpuTopology(masks, numa_nodes, dict(siblings))


def resolve_npu_affinity_assignment(
    logical_npu_id: int, requested_physical_cores: int, allowed_cpu_ids: set[int]
) -> NpuAffinityAssignment:
    device = resolve_physical_npu_id(logical_npu_id)
    topology = query_npu_smi_topology()
    if device not in topology.masks:
        raise NpuAffinityError(f"Physical NPU{device} is absent from npu-smi topology")

    # Divide the full locality group before filtering by visibility, process
    # cpuset or core budget. Otherwise independent instances can claim overlaps.
    mask = topology.masks[device]
    group = sorted(i for i, cpus in topology.masks.items() if cpus == mask)
    slot = group.index(device)
    siblings = topology.siblings
    cores = sorted(key for key, cpus in siblings.items() if not mask.isdisjoint(cpus))
    start = slot * len(cores) // len(group)
    end = (slot + 1) * len(cores) // len(group)

    owned = cores[start:end]
    if envs.SGLANG_NPU_AFFINITY_ONE_CPU_PER_CORE.get():
        # Pick the lowest online CPU per core before applying the cpuset.
        # A cpuset that excludes this CPU also excludes the core.
        siblings = {key: {min(siblings[key])} for key in owned}

    allowed = mask & allowed_cpu_ids
    eligible = [key for key in owned if siblings[key] <= allowed]
    if not eligible:
        raise NpuAffinityError(
            f"NPU{device} has no eligible core in its fixed slice [{start}:{end}], "
            f"local={format_cpu_list(mask)}, allowed={format_cpu_list(allowed_cpu_ids)}"
        )
    if requested_physical_cores > len(eligible):
        logger.warning(
            "NPU%d requested %d physical cores, limiting to %d available cores",
            device,
            requested_physical_cores,
            len(eligible),
        )
    selected = (
        eligible[:requested_physical_cores] if requested_physical_cores else eligible
    )
    return NpuAffinityAssignment(
        logical_npu_id=logical_npu_id,
        physical_npu_id=device,
        numa_node=topology.numa_nodes[device],
        physical_core_keys=tuple(selected),
        logical_cpu_ids=tuple(sorted(cpu for key in selected for cpu in siblings[key])),
    )


@dataclass(frozen=True)
class NpuAffinityPlan:
    pid: int
    create_time: float
    ranks: str
    assignment: NpuAffinityAssignment


def snapshot_allowed_cpus() -> set[int] | None:
    """Snapshot the original allowed CPUs before the runtime changes any masks."""
    try:
        return os.sched_getaffinity(0)
    except (AttributeError, OSError) as exc:
        logger.warning("Cannot read scheduler CPU affinity, skipping binding: %s", exc)
        return None


def prepare_npu_affinity(
    gpu_id: int, numa_nodes: list[int] | None, ranks: str, allowed_cpus: set[int]
) -> NpuAffinityPlan | None:
    budget = envs.SGLANG_NPU_AFFINITY_PCORES_PER_PROC.get()
    if budget < 0:
        raise ValueError("SGLANG_NPU_AFFINITY_PCORES_PER_PROC must be non-negative")
    if numa_nodes is not None and not 0 <= gpu_id < len(numa_nodes):
        raise ValueError(f"--numa-node has no entry for runtime NPU {gpu_id}")

    try:
        assignment = resolve_npu_affinity_assignment(gpu_id, budget, allowed_cpus)
        process = psutil.Process()
        plan = NpuAffinityPlan(process.pid, process.create_time(), ranks, assignment)
    except (NpuAffinityError, OSError, psutil.Error) as exc:
        # Falling back to a whole-machine TP slice can cross NUMA nodes.
        logger.warning("NPU CPU affinity FAILED gpu_id=%d %s: %s", gpu_id, ranks, exc)
        return None

    if numa_nodes is not None:
        if numa_nodes[gpu_id] != assignment.numa_node:
            raise ValueError(
                f"--numa-node specifies node {numa_nodes[gpu_id]} for runtime NPU "
                f"{gpu_id}, but physical NPU {assignment.physical_npu_id} belongs "
                f"to node {assignment.numa_node}"
            )
        logger.info("NPU topology validated --numa-node, skipping early NUMA binding")
    return plan


def migrate_npu_pages(pid: int, numa_node: int) -> None:
    """Best effort for existing host pages only. Pinned pages may stay in place."""
    executable = shutil.which("migratepages")
    if executable is None:
        logger.warning("NPU page migration skipped: migratepages is not installed")
        return
    start = time.monotonic()
    try:
        result = subprocess.run(
            [executable, str(pid), "all", str(numa_node)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning(
            "NPU page migration failed pid=%d node=%d: %s", pid, numa_node, exc
        )
        return
    log = logger.info if result.returncode == 0 else logger.warning
    log(
        "NPU page migration pid=%d node=%d exit_code=%d elapsed=%.2fs output=%s",
        pid,
        numa_node,
        result.returncode,
        time.monotonic() - start,
        (result.stdout + result.stderr).strip()[:2000] or "none",
    )


def _bind_thread(pid: int, tid: int, target: set[int], debug: bool) -> bool:
    os.sched_setaffinity(tid, target)
    actual = os.sched_getaffinity(tid)
    matched = actual == target
    if debug or not matched:
        try:
            name = Path(f"/proc/{pid}/task/{tid}/comm").read_text(errors="replace")
        except OSError:
            name = "unknown"
        log = logger.info if matched else logger.warning
        log(
            "NPU CPU affinity pid=%d tid=%d name=%s target=%s actual=%s",
            pid,
            tid,
            name.strip(),
            format_cpu_list(target),
            format_cpu_list(actual),
        )
    return matched


def apply_npu_cpu_affinity(plan: NpuAffinityPlan) -> None:
    """Set and verify one mask on the scheduler's main thread and existing TIDs."""
    pid = plan.pid
    assignment = plan.assignment
    target = set(assignment.logical_cpu_ids)
    debug = envs.SGLANG_NPU_AFFINITY_DEBUG_THREADS.get()
    bound = exited = failed = mismatched = 0
    try:
        process = psutil.Process(pid)
        if process.create_time() != plan.create_time:
            raise NpuAffinityError(f"Scheduler PID {pid} was reused")

        # Bind the leader first so new threads spawned by it inherit this mask.
        if not _bind_thread(pid, pid, target, debug):
            raise NpuAffinityError("Main thread affinity readback mismatch")
        bound = 1
        for thread in process.threads():
            tid = thread.id
            if tid == pid:
                continue
            try:
                if _bind_thread(pid, tid, target, debug):
                    bound += 1
                else:
                    mismatched += 1
            except ProcessLookupError:
                exited += 1
            except OSError as exc:
                failed += 1
                logger.warning("NPU CPU affinity pid=%d tid=%d: %s", pid, tid, exc)
    except (NpuAffinityError, OSError, psutil.Error) as exc:
        logger.warning("NPU CPU affinity FAILED pid=%d %s: %s", pid, plan.ranks, exc)
        return

    success = failed == mismatched == 0
    log = logger.info if success else logger.warning
    log(
        "NPU CPU affinity %s pid=%d %s gpu_id=%d physical_npu=%d numa=%d "
        "physical_cores=%d cpus=%s bound=%d exited=%d failed=%d mismatched=%d",
        "SUCCESS" if success else "INCOMPLETE",
        pid,
        plan.ranks,
        assignment.logical_npu_id,
        assignment.physical_npu_id,
        assignment.numa_node,
        len(assignment.physical_core_keys),
        format_cpu_list(target),
        bound,
        exited,
        failed,
        mismatched,
    )
    if success and envs.SGLANG_NPU_MIGRATE_PAGES.get():
        migrate_npu_pages(pid, assignment.numa_node)


def finalize_npu_affinity(plans: list[NpuAffinityPlan]) -> None:
    """Apply each local scheduler's plan once, including all DP replicas."""
    by_pid = {plan.pid: plan for plan in plans}
    for plan in sorted(by_pid.values(), key=lambda p: p.assignment.physical_npu_id):
        apply_npu_cpu_affinity(plan)
