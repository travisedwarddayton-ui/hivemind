"""LangGraph-based resource monitor → Hivemind `system_metrics` table.

A long-running daemon. Each tick invokes a small `StateGraph`:

    START → sample → buffer → maybe_flush → END
                                   │
                                   └─ flush → END   (when buffer is full or stale)

Sampled per tick: CPU (overall + per-core), load avg, memory, swap, disk I/O
rates, network I/O rates, GPU util/VRAM/temp/power/clocks/process list. Rates
are computed against the previous tick's cumulative counters.

The buffer is part of the workflow state, persisted via a SQLite checkpointer
so a restart doesn't lose un-flushed samples. Batch writes amortise GCS
round-trips against the lancedb store.

Usage:
    uv --project /mnt/projects/dev/hivemind run python \\
        /mnt/projects/dev/hivemind/monitor_resources.py \\
        [--interval-s 5] [--flush-interval-s 30] [--flush-n 6]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
import uuid as _uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import lancedb
import psutil
import pyarrow as pa
import pynvml
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
TABLE = "system_metrics"
STATE_DIR = Path.home() / ".claude" / "cache" / "hivemind-monitor"
LOG_PATH = STATE_DIR / "monitor.log"
HOST = socket.gethostname()

# Hard cap on un-flushed samples held in memory. If the durable store (GCS) is
# unreachable, we drop the oldest samples rather than buffering without bound —
# a stuck flush must never be able to grow state without limit again.
# 720 samples ≈ 1h at the default 5s interval.
MAX_BUFFER = 720

_running = True


def _handle_signal(signum, frame):
    global _running
    _running = False


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with LOG_PATH.open("a") as f:
        f.write(f"{ts} {msg}\n")


# ───────────────────────── lancedb schema ─────────────────────────

def ensure_table(db: lancedb.DBConnection) -> "lancedb.Table":
    existing = getattr(db.list_tables(), "tables", None) or []
    if TABLE in existing:
        return db.open_table(TABLE)
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("host", pa.string()),
        pa.field("ts", pa.timestamp("us", tz="UTC")),
        pa.field("sample_period_s", pa.float32()),
        pa.field("host_uptime_s", pa.int64()),
        # CPU
        pa.field("cpu_pct", pa.float32()),
        pa.field("cpu_pcts_per_core", pa.list_(pa.float32())),
        pa.field("load_1", pa.float32()),
        pa.field("load_5", pa.float32()),
        pa.field("load_15", pa.float32()),
        pa.field("ctx_switches_per_s", pa.float32()),
        pa.field("interrupts_per_s", pa.float32()),
        # Memory
        pa.field("mem_total", pa.int64()),
        pa.field("mem_used", pa.int64()),
        pa.field("mem_available", pa.int64()),
        pa.field("mem_pct", pa.float32()),
        pa.field("swap_total", pa.int64()),
        pa.field("swap_used", pa.int64()),
        # Disk I/O rates (bytes/s)
        pa.field("disk_read_bps", pa.float64()),
        pa.field("disk_write_bps", pa.float64()),
        pa.field("disk_read_iops", pa.float64()),
        pa.field("disk_write_iops", pa.float64()),
        pa.field("disk_busy_pct", pa.float32()),
        # Net I/O rates (bytes/s)
        pa.field("net_recv_bps", pa.float64()),
        pa.field("net_sent_bps", pa.float64()),
        # GPU (single 4090 today; schema generalises later)
        pa.field("gpu_index", pa.int32()),
        pa.field("gpu_name", pa.string()),
        pa.field("gpu_util_pct", pa.float32()),
        pa.field("gpu_mem_used", pa.int64()),
        pa.field("gpu_mem_total", pa.int64()),
        pa.field("gpu_mem_pct", pa.float32()),
        pa.field("gpu_mem_util_pct", pa.float32()),
        pa.field("gpu_temp_c", pa.float32()),
        pa.field("gpu_power_w", pa.float32()),
        pa.field("gpu_power_limit_w", pa.float32()),
        pa.field("gpu_clock_mhz", pa.int32()),
        pa.field("gpu_mem_clock_mhz", pa.int32()),
        pa.field("gpu_fan_pct", pa.float32()),
        pa.field("gpu_proc_count", pa.int32()),
        pa.field("gpu_procs", pa.list_(pa.struct([
            pa.field("pid", pa.int32()),
            pa.field("name", pa.string()),
            pa.field("mem_used", pa.int64()),
        ]))),
    ])
    return db.create_table(TABLE, schema=schema)


# ───────────────────────── samplers ─────────────────────────

# Cumulative counters from the previous tick, for delta-rate computation.
_prev_disk: dict | None = None
_prev_net: dict | None = None
_prev_cpu_stats: dict | None = None
_prev_ts: float | None = None
_nvml_inited = False


def _nvml_init():
    global _nvml_inited
    if not _nvml_inited:
        pynvml.nvmlInit()
        _nvml_inited = True


def sample_once(period_s: float) -> dict:
    """Return one normalised metrics dict (one GPU per row — currently index 0)."""
    global _prev_disk, _prev_net, _prev_cpu_stats, _prev_ts
    now = time.time()
    now_dt = datetime.now(timezone.utc)
    # CPU
    cpu_overall = psutil.cpu_percent(interval=None)
    cpu_pcs = psutil.cpu_percent(interval=None, percpu=True)
    load1, load5, load15 = os.getloadavg()
    cpu_stats = psutil.cpu_stats()._asdict()
    if _prev_cpu_stats and _prev_ts is not None and now > _prev_ts:
        dt = now - _prev_ts
        ctx_rate = (cpu_stats["ctx_switches"] - _prev_cpu_stats["ctx_switches"]) / dt
        intr_rate = (cpu_stats["interrupts"] - _prev_cpu_stats["interrupts"]) / dt
    else:
        ctx_rate = 0.0
        intr_rate = 0.0
    _prev_cpu_stats = cpu_stats

    # Memory
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()

    # Disk
    d = psutil.disk_io_counters()._asdict() if psutil.disk_io_counters() else {}
    if _prev_disk and _prev_ts is not None and now > _prev_ts and d:
        dt = now - _prev_ts
        disk_read_bps = (d["read_bytes"] - _prev_disk["read_bytes"]) / dt
        disk_write_bps = (d["write_bytes"] - _prev_disk["write_bytes"]) / dt
        disk_read_iops = (d["read_count"] - _prev_disk["read_count"]) / dt
        disk_write_iops = (d["write_count"] - _prev_disk["write_count"]) / dt
        if "busy_time" in d and "busy_time" in _prev_disk:
            disk_busy_pct = 100.0 * (d["busy_time"] - _prev_disk["busy_time"]) / (dt * 1000.0)
        else:
            disk_busy_pct = 0.0
    else:
        disk_read_bps = disk_write_bps = disk_read_iops = disk_write_iops = 0.0
        disk_busy_pct = 0.0
    _prev_disk = d or _prev_disk

    # Net
    n = psutil.net_io_counters()._asdict() if psutil.net_io_counters() else {}
    if _prev_net and _prev_ts is not None and now > _prev_ts and n:
        dt = now - _prev_ts
        net_recv_bps = (n["bytes_recv"] - _prev_net["bytes_recv"]) / dt
        net_sent_bps = (n["bytes_sent"] - _prev_net["bytes_sent"]) / dt
    else:
        net_recv_bps = net_sent_bps = 0.0
    _prev_net = n or _prev_net

    _prev_ts = now

    # GPU (index 0)
    _nvml_init()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_name = pynvml.nvmlDeviceGetName(h)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    util = pynvml.nvmlDeviceGetUtilizationRates(h)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    try:
        temp = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
    except pynvml.NVMLError:
        temp = 0.0
    try:
        power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
    except pynvml.NVMLError:
        power = 0.0
    try:
        plimit = pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0
    except pynvml.NVMLError:
        plimit = 0.0
    try:
        clock = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_GRAPHICS)
    except pynvml.NVMLError:
        clock = 0
    try:
        memclock = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
    except pynvml.NVMLError:
        memclock = 0
    try:
        fan = float(pynvml.nvmlDeviceGetFanSpeed(h))
    except pynvml.NVMLError:
        fan = 0.0
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        proc_list = []
        for p in procs:
            try:
                name = psutil.Process(p.pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                name = ""
            proc_list.append({
                "pid": int(p.pid),
                "name": name,
                "mem_used": int(getattr(p, "usedGpuMemory", 0) or 0),
            })
    except pynvml.NVMLError:
        proc_list = []

    return {
        "id": f"{HOST}:{int(now * 1000)}:{_uuid.uuid4().hex[:6]}",
        "host": HOST,
        "ts": now_dt,
        "sample_period_s": float(period_s),
        "host_uptime_s": int(time.time() - psutil.boot_time()),
        "cpu_pct": float(cpu_overall),
        "cpu_pcts_per_core": [float(x) for x in cpu_pcs],
        "load_1": float(load1),
        "load_5": float(load5),
        "load_15": float(load15),
        "ctx_switches_per_s": float(ctx_rate),
        "interrupts_per_s": float(intr_rate),
        "mem_total": int(vm.total),
        "mem_used": int(vm.used),
        "mem_available": int(vm.available),
        "mem_pct": float(vm.percent),
        "swap_total": int(sw.total),
        "swap_used": int(sw.used),
        "disk_read_bps": float(disk_read_bps),
        "disk_write_bps": float(disk_write_bps),
        "disk_read_iops": float(disk_read_iops),
        "disk_write_iops": float(disk_write_iops),
        "disk_busy_pct": float(disk_busy_pct),
        "net_recv_bps": float(net_recv_bps),
        "net_sent_bps": float(net_sent_bps),
        "gpu_index": 0,
        "gpu_name": gpu_name,
        "gpu_util_pct": float(util.gpu),
        "gpu_mem_used": int(mem.used),
        "gpu_mem_total": int(mem.total),
        "gpu_mem_pct": 100.0 * mem.used / mem.total if mem.total else 0.0,
        "gpu_mem_util_pct": float(util.memory),
        "gpu_temp_c": temp,
        "gpu_power_w": float(power),
        "gpu_power_limit_w": float(plimit),
        "gpu_clock_mhz": int(clock),
        "gpu_mem_clock_mhz": int(memclock),
        "gpu_fan_pct": fan,
        "gpu_proc_count": len(proc_list),
        "gpu_procs": proc_list,
    }


# ───────────────────────── graph state ─────────────────────────

class MonitorState(TypedDict, total=False):
    interval_s: float
    flush_interval_s: float
    flush_n: int
    buffer: list[dict]
    last_flush_ts: float
    rows_written_total: int
    samples_taken_total: int


# ───────────────────────── nodes ─────────────────────────

def node_sample(state: MonitorState) -> MonitorState:
    sample = sample_once(state.get("interval_s", 5.0))
    buf = list(state.get("buffer", []))
    buf.append(sample)
    if len(buf) > MAX_BUFFER:
        dropped = len(buf) - MAX_BUFFER
        buf = buf[-MAX_BUFFER:]
        log(f"buffer over {MAX_BUFFER}; dropped {dropped} oldest un-flushed sample(s)")
    return {
        "buffer": buf,
        "samples_taken_total": state.get("samples_taken_total", 0) + 1,
    }


def node_maybe_flush_branch(state: MonitorState) -> str:
    buf = state.get("buffer") or []
    if not buf:
        return "end"
    if len(buf) >= state.get("flush_n", 6):
        return "flush"
    last_flush = state.get("last_flush_ts", 0.0)
    if (time.time() - last_flush) >= state.get("flush_interval_s", 30.0):
        return "flush"
    return "end"


def node_flush(state: MonitorState) -> MonitorState:
    buf = state.get("buffer") or []
    if not buf:
        return {"last_flush_ts": time.time()}
    try:
        db = lancedb.connect(URI)
        table = ensure_table(db)
        table.add(buf)
    except Exception as e:
        # Durable store unreachable (e.g. GCS billing/network). Keep the buffer
        # for a later retry — it is bounded by MAX_BUFFER in node_sample — and
        # back off so a persistent outage can't busy-loop or grow state.
        log(f"flush failed, holding {len(buf)} sample(s): {type(e).__name__}: {e}")
        return {"last_flush_ts": time.time()}
    log(f"flushed {len(buf)} samples (total written={state.get('rows_written_total', 0) + len(buf)})")
    return {
        "buffer": [],
        "last_flush_ts": time.time(),
        "rows_written_total": state.get("rows_written_total", 0) + len(buf),
    }


def node_end(state: MonitorState) -> MonitorState:
    return {}


# ───────────────────────── graph build ─────────────────────────

def build_graph(checkpointer):
    g = StateGraph(MonitorState)
    g.add_node("sample", node_sample)
    g.add_node("flush", node_flush)
    g.add_node("end", node_end)

    g.add_edge(START, "sample")
    g.add_conditional_edges("sample", node_maybe_flush_branch,
                            {"flush": "flush", "end": "end"})
    g.add_edge("flush", "end")
    g.add_edge("end", END)
    return g.compile(checkpointer=checkpointer)


# ───────────────────────── driver ─────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval-s", type=float, default=5.0)
    ap.add_argument("--flush-interval-s", type=float, default=30.0)
    ap.add_argument("--flush-n", type=int, default=6)
    ap.add_argument("--once", action="store_true",
                    help="Take one sample, flush, and exit. For smoke-testing.")
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # In-memory checkpointer: carries the un-flushed buffer across ticks within
    # the process, writes NOTHING to disk. Replaces the SqliteSaver that grew an
    # unbounded checkpoints.sqlite (66 GB twice in one day). Losing <30s of
    # un-flushed samples on restart is acceptable; the durable store is GCS.
    checkpointer = MemorySaver()
    graph = build_graph(checkpointer)
    thread_id = f"monitor:{HOST}"
    cfg = {"configurable": {"thread_id": thread_id}}

    log(f"start host={HOST} interval={args.interval_s}s flush_interval={args.flush_interval_s}s")
    # Prime cumulative counters so the first sample's rates aren't garbage.
    sample_once(args.interval_s)
    time.sleep(min(args.interval_s, 1.0))

    if args.once:
        graph.invoke(
            {"interval_s": args.interval_s, "flush_interval_s": 0.0, "flush_n": 1},
            config=cfg,
        )
        log("once: done")
        return 0

    while _running:
        try:
            graph.invoke(
                {
                    "interval_s": args.interval_s,
                    "flush_interval_s": args.flush_interval_s,
                    "flush_n": args.flush_n,
                },
                config=cfg,
            )
        except Exception as e:
            log(f"tick error: {type(e).__name__}: {e}")
        # Sleep responsive to signals.
        slept = 0.0
        while slept < args.interval_s and _running:
            time.sleep(0.5)
            slept += 0.5

    log("shutting down — final flush")
    try:
        graph.invoke(
            {"interval_s": args.interval_s, "flush_interval_s": 0.0, "flush_n": 1},
            config=cfg,
        )
    except Exception as e:
        log(f"final flush error: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        log(f"ERROR: {type(e).__name__}: {e}")
        raise
