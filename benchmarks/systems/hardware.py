#!/usr/bin/env python3
"""Measure CPU, GPU and storage copy rates on Linux or macOS using bounded workloads.

Example: python3 hardware.py --storage-dir /path/to/ssd --out hardware.json
Pass --read-file to test an existing regular file, or --sections cpu,gpu to skip storage.
Rates use decimal GB/s. The storage test writes only its own temporary fixture.
"""

import argparse
import concurrent.futures
from collections import Counter
import contextlib
import ctypes as ct
import datetime
import fcntl
import json
import mmap
import os
import platform
import plistlib
import random
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MIB = 1 << 20
ALIGNMENT = 4096
# Packed Qwen3.8-Flash-Next oQ4e: 8,493,465,600 resident bytes / 48 layers / 64 experts.
SIZE_CLASSES = [4096, 256 * 1024, 2764800]
CLOCK = time.perf_counter


def command(*args, timeout=30):
    run = subprocess.run(args, capture_output=True, check=True, timeout=timeout)
    return run.stdout.decode().strip()


def maybe_command(*args):
    try:
        return command(*args)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def baseline():
    info = {"load_average_1_5_15m": list(os.getloadavg())}
    if sys.platform == "darwin":
        top = maybe_command("top", "-l", "2", "-s", "1", "-n", "0")
        cpu = [line for line in (top or "").splitlines() if line.startswith("CPU usage:")]
        info["cpu_sample"] = cpu[-1] if cpu else None
    else:
        def ticks():
            row = Path("/proc/stat").read_text().splitlines()[0].split()
            return [int(n) for n in row[1:9]]
        start = ticks()
        time.sleep(1)
        delta = [b - a for a, b in zip(start, ticks())]
        if sum(delta):
            info["idle_pct"] = round(100 * delta[3] / sum(delta), 2)
    processes = maybe_command("ps", "-A", "-o", "pcpu=,comm=")
    busy = []
    for line in (processes or "").splitlines():
        cols = line.strip().split(None, 1)
        if len(cols) == 2:
            try:
                busy.append((float(cols[0]), Path(cols[1]).name))
            except ValueError:
                continue
    info["top_processes_snapshot"] = [{"process": name, "pcpu": pct}
                                     for pct, name in sorted(busy, reverse=True)[:5]]
    return info


def inventory():
    info = {"os": platform.platform(), "architecture": platform.machine(),
            "logical_cpus": os.cpu_count(), "hostname": platform.node()}
    if sys.platform == "darwin":
        for key in ("machdep.cpu.brand_string", "hw.memsize", "hw.physicalcpu", "hw.model"):
            info[key] = maybe_command("sysctl", "-n", key)
        displays = maybe_command("system_profiler", "SPDisplaysDataType", "-json")
        if displays:
            info["gpus"] = [{k: device[k] for k in ("sppci_model", "sppci_cores",
                              "spdisplays_metal", "spdisplays_vram") if k in device}
                            for device in json.loads(displays).get("SPDisplaysDataType", [])]
    elif sys.platform == "linux":
        info["memory_total"] = Path("/proc/meminfo").read_text().splitlines()[0]
        topology = maybe_command("lscpu", "-J")
        if topology:
            fields = {"Model name:", "Socket(s):", "Core(s) per socket:", "NUMA node(s):",
                      "L1d cache:", "L2 cache:", "L3 cache:", "Hypervisor vendor:"}
            info["cpu"] = {row["field"].rstrip(":"): row.get("data") for row in
                           json.loads(topology)["lscpu"] if row["field"] in fields}
        if hasattr(os, "sched_getaffinity"):
            info["available_logical_cpus"] = len(os.sched_getaffinity(0))
        info["nvidia_smi"] = maybe_command("nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version,pci.bus_id,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv")
        if not info["nvidia_smi"]:
            info["nvidia_smi"] = maybe_command("nvidia-smi", "-L")
    return info


def disk_info(path):
    if sys.platform == "darwin":
        device = command("df", "-P", str(path)).splitlines()[-1].split()[0]
        keys = ("DeviceIdentifier", "DeviceBlockSize", "BusProtocol", "MediaName", "SolidState",
                "FilesystemType", "Internal", "TotalSize", "APFSPhysicalStores", "ParentWholeDisk")
        def details(device_id):
            data = plistlib.loads(subprocess.check_output(["diskutil", "info", "-plist", device_id],
                                                         timeout=15))
            return {key: data[key] for key in keys if key in data}
        volume = details(device)
        physical = []
        for item in volume.get("APFSPhysicalStores", []):
            part = details(item["APFSPhysicalStore"])
            physical.append(details(part["ParentWholeDisk"]) if "ParentWholeDisk" in part else part)
        return {"volume": volume, "physical_disks": physical}
    mount = maybe_command("findmnt", "-J", "-T", str(path), "-o", "SOURCE,TARGET,FSTYPE")
    if not mount:
        return {"mount": maybe_command("df", "-P", str(path))}
    entry = json.loads(mount)["filesystems"][0]
    source = entry["source"].split("[")[0]
    devices = maybe_command("lsblk", "-bJs", "-o", "NAME,TYPE,SIZE,MODEL,TRAN,ROTA", source)
    return {"mount": entry, "devices": json.loads(devices) if devices else None}


def cpu_copy(mib, seconds):
    size = mib * MIB
    source = mmap.mmap(-1, size)
    dest = mmap.mmap(-1, size)
    with source, dest:
        chunk = os.urandom(MIB)
        for pos in range(0, size, MIB):
            source[pos:pos + MIB] = chunk
            dest[pos:pos + MIB] = chunk
        src = ct.addressof(ct.c_char.from_buffer(source))
        dst = ct.addressof(ct.c_char.from_buffer(dest))
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        results = []
        for workers in sorted({1, min(8, available or 1)}):
            ready = threading.Barrier(workers + 1)
            start_event = threading.Event()
            def copy(worker):
                begin = size * worker // workers
                end = size * (worker + 1) // workers
                step = end - begin
                moved = 0
                ready.wait()
                start_event.wait()
                while CLOCK() < deadline:
                    ct.memmove(dst + begin, src + begin, step)
                    moved += step
                return moved
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                futures = [pool.submit(copy, worker) for worker in range(workers)]
                ready.wait()
                start = CLOCK()
                deadline = start + seconds
                start_event.set()
                n = sum(f.result() for f in futures)
                elapsed = CLOCK() - start
            results.append({"workers": workers, "bytes_copied": n, "seconds": elapsed,
                            "payload_GBps": n / elapsed / 1e9,
                            "logical_read_plus_write_GBps": 2 * n / elapsed / 1e9})
    return {"method": "libc memmove, disjoint ranges; source and destination each have buffer_bytes",
            "buffer_bytes": size, "runs": results}


def read_io_counter():
    if sys.platform == "linux":
        with open("/proc/self/io") as f:
            return int(next(line for line in f if line.startswith("read_bytes:")).split()[-1])
    if sys.platform == "darwin":
        # Darwin rusage_info_v2: 16-byte UUID, 16 uint64s, then disk bytes read and written.
        values = (ct.c_uint64 * 20)()
        call = ct.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        if call(os.getpid(), 2, ct.byref(values)) == 0:
            return values[18]
    return None


def io_counter():
    try:
        return read_io_counter()
    except (OSError, StopIteration, ValueError, AttributeError):
        return None


@contextlib.contextmanager
def direct_reader(path):
    if sys.platform == "linux":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        method = "O_DIRECT"
    elif sys.platform == "darwin":
        fd = os.open(path, os.O_RDONLY)
        method = "F_NOCACHE + F_RDAHEAD disabled"
    else:
        raise OSError("storage cache bypass requires Linux or macOS")
    try:
        if sys.platform == "darwin":
            fcntl.fcntl(fd, 48, 1)
            fcntl.fcntl(fd, 45, 0)
        yield fd, method
    finally:
        os.close(fd)


PREAD = ct.CDLL(None, use_errno=True).pread
PREAD.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_int64]
PREAD.restype = ct.c_ssize_t


def disk_window(fd, total, block, workers, seconds, sequential, first=0, time_reads=True):
    ready = threading.Barrier(workers + 1)
    launch = threading.Event()
    caps = max(64, min(256, int(seconds * 16))) * (1 << 30) // workers   # Per window, in addition to its wall-clock limit.
    # At QD>1 each thread blocks on a single pread; this is a submission-depth ceiling.
    def read(worker):
        rng = random.Random(49152 + worker)
        count = 0
        offset = first
        latency_bins = Counter()
        with mmap.mmap(-1, block) as buf:
            buf[:] = bytes(block)
            ptr = ct.addressof(ct.c_char.from_buffer(buf))
            ready.wait()
            launch.wait()
            while CLOCK() < deadline and (count + 1) * block <= caps:
                if not sequential:
                    offset = rng.randrange((total - block) // ALIGNMENT + 1) * ALIGNMENT
                elif offset + block > total:
                    offset = 0
                if sequential or not time_reads:
                    n = PREAD(fd, ptr, block, offset)
                else:
                    t0 = time.perf_counter_ns()
                    n = PREAD(fd, ptr, block, offset)
                    usec = (time.perf_counter_ns() - t0 + 999) // 1000
                    latency_bins[usec] += 1
                if n != block:
                    raise OSError(f"pread returned {n} for {block} bytes (errno={ct.get_errno()})")
                offset += block
                count += 1
        return count, offset, latency_bins
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(read, i) for i in range(workers)]
        ready.wait()
        before = io_counter()
        start = CLOCK()
        deadline = start + seconds
        launch.set()
        results = [j.result() for j in jobs]
        elapsed = CLOCK() - start
        after = io_counter()
    ops = sum(n for n, _, _ in results)
    latency = None
    if not sequential and time_reads and ops:
        histogram = Counter()
        for _, _, bins in results:
            histogram.update(bins)
        # Rank complete pread calls; measure syscall and return-to-thread scheduling delay.
        targets = [(p, (ops * p + 99) // 100) for p in (50, 95, 99)]
        seen = 0
        latency = {"unit": "microseconds", "rounding": "up to 1 us", "samples": ops}
        for usec, count in sorted(histogram.items()):
            seen += count
            while targets and seen >= targets[0][1]:
                percentile, _ = targets.pop(0)
                latency[f"p{percentile}"] = usec
    nbytes = ops * block
    physical = None if before is None or after is None else after - before
    fraction = physical / nbytes if nbytes and physical is not None else None
    return {"block_bytes": block, "queue_depth_limit": workers, "seconds": elapsed,
            "operations": ops, "bytes_read": nbytes, "GBps": nbytes / elapsed / 1e9,
            "IOPS": ops / elapsed, "pread_latency": latency, "process_storage_read_bytes": physical,
            "storage_to_requested_ratio": fraction,
            "storage_reads_confirmed_90pct": None if fraction is None else fraction >= .9,
            "next_sequential_offset": results[0][1] if sequential else None}


@contextlib.contextmanager
def storage_input(args):
    if args.read_file:
        path = args.read_file.resolve(strict=True)
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("--read-file must be a regular file")
        yield path
        return
    folder = args.storage_dir.resolve(strict=True)
    if shutil.disk_usage(folder).free < (args.file_mib + 256) * MIB:
        raise OSError("fixture would leave less than 256 MiB free on the requested filesystem")
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".streamlx-storage-") as f:
        if sys.platform == "darwin":
            fcntl.fcntl(f.fileno(), 48, 1)
        # Fresh random data prevents sparse files, compression, and repeated-content deduplication.
        for _ in range(args.file_mib):
            f.write(os.urandom(MIB))
        f.flush()
        os.fsync(f.fileno())
        yield Path(f.name)


def storage(args):
    with storage_input(args) as path, direct_reader(path) as (fd, mode):
        total = os.fstat(fd).st_size
        seq_size = 4 * MIB
        if total < max(args.block_bytes + ([] if args.random_only else [seq_size])):
            raise ValueError("file is smaller than a requested read")
        info = disk_info(path)
        pos = 0
        windows = {}
        schedule = [] if args.random_only else [("burst", min(1., args.seconds / 4)), ("sustained", args.seconds)]
        for name, window_seconds in schedule:
            burst = disk_window(fd, total, seq_size, 1, window_seconds, True, pos)
            pos = burst.pop("next_sequential_offset")
            windows[name] = burst
        random_reads = []
        for block in args.block_bytes:
            for workers in (1, 8):
                result = disk_window(fd, total, block, workers, min(args.seconds, 1.), False,
                                     time_reads=not args.throughput_only)
                result.pop("next_sequential_offset")
                random_reads.append(result)
        return {"storage": info, "tested_directory": str(path.parent), "source_kind":
                "existing regular file" if args.read_file else "fresh random fixture",
                "file_bytes": total, "cache_bypass": mode, "alignment_bytes": ALIGNMENT,
                "cold_validation": "OS process read-byte counter; device, hypervisor and provider caches are unobserved",
                "latency_method": "per-call wall time from pread entry through return to the calling thread",
                "sequential": windows, "random": random_reads}


def cuda_copy(mib, seconds):
    lib = ct.CDLL("libcuda.so.1")
    def call(symbol, *values):
        status = getattr(lib, symbol)(*values)
        if status:
            raise RuntimeError(f"{symbol} returned CUDA driver error {status}")
    call("cuInit", 0)
    dev = ct.c_int()
    call("cuDeviceGet", ct.byref(dev), 0)
    name = ct.create_string_buffer(128)
    call("cuDeviceGetName", name, len(name), dev)
    ctx = ct.c_void_p()
    call("cuCtxCreate_v2", ct.byref(ctx), 0, dev)
    n = mib * MIB
    size = ct.c_size_t(n)
    try:
        a, b = ct.c_uint64(), ct.c_uint64()
        host = ct.c_void_p()
        call("cuMemAlloc_v2", ct.byref(a), size)
        call("cuMemAlloc_v2", ct.byref(b), size)
        call("cuMemHostAlloc", ct.byref(host), size, 0)
        try:
            pattern = os.urandom(MIB)
            for i in range(mib):
                ct.memmove(host.value + i * MIB, pattern, MIB)
            call("cuMemcpyHtoD_v2", a, host, size)
            stream = ct.c_void_p()
            results = {}
            for label, symbol, dst, src in (("device_to_device", "cuMemcpyDtoDAsync_v2", b, a),
                    ("host_to_device", "cuMemcpyHtoDAsync_v2", a, host),
                    ("device_to_host", "cuMemcpyDtoHAsync_v2", host, b)):
                call(symbol, dst, src, size, stream)
                call("cuCtxSynchronize")
                count = 0
                start = CLOCK()
                while CLOCK() - start < seconds:
                    call(symbol, dst, src, size, stream)
                    call("cuCtxSynchronize")
                    count += 1
                elapsed = CLOCK() - start
                rate = n * count / elapsed / 1e9
                results[label] = {"payload_GBps": rate, "seconds": elapsed, "copies": count}
                if label == "device_to_device":
                    results[label]["logical_read_plus_write_GBps"] = rate * 2
            if ct.string_at(host.value, 64) != pattern[:64]:
                raise RuntimeError("CUDA copy readback did not match")
        finally:
            call("cuMemFreeHost", host)
    finally:
        call("cuCtxDestroy_v2", ctx)
    return {"method": "CUDA memcpy async with synchronization per copy; pinned host memory",
            "device": name.value.decode(), "buffer_bytes": n, "runs": results}


def gpu_copy(args):
    if sys.platform != "darwin":
        return cuda_copy(args.gpu_mib, args.seconds)
    src = Path(__file__).with_name("mac_bandwidth.swift")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "metal-copy"
        subprocess.run(["swiftc", "-O", str(src), "-o", str(binary)], check=True,
                       capture_output=True, timeout=120)
        return json.loads(command(str(binary), str(args.gpu_mib), str(args.seconds),
                                  timeout=args.seconds + 30))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    target = p.add_mutually_exclusive_group()
    target.add_argument("--storage-dir", type=Path, default=Path.cwd())
    target.add_argument("--read-file", type=Path)
    p.add_argument("--sections", default="cpu,storage,gpu")
    p.add_argument("--random-only", action="store_true", help="skip sequential storage windows")
    p.add_argument("--throughput-only", action="store_true", help="omit per-pread timestamps")
    p.add_argument("--file-mib", default=1024, type=int)
    p.add_argument("--mem-mib", default=256, type=int)
    p.add_argument("--gpu-mib", default=256, type=int)
    p.add_argument("--seconds", default=4., type=float)
    p.add_argument("--block-bytes", nargs="+", default=SIZE_CLASSES, type=int)
    p.add_argument("--out", type=Path, help="write a new JSON file; defaults to stdout")
    args = p.parse_args()
    sections = args.sections.split(",")
    if not sections or not set(sections) <= {"cpu", "gpu", "storage"}:
        p.error("--sections expects comma-separated cpu,storage,gpu")
    if not (16 <= args.file_mib <= 32768 and 8 <= args.mem_mib <= 1024 and 8 <= args.gpu_mib <= 512):
        p.error("use --file-mib 16..32768, --mem-mib 8..1024 and --gpu-mib 8..512")
    if not .1 <= args.seconds <= 30:
        p.error("--seconds must be 0.1..30")
    if any(b <= 0 or b % ALIGNMENT or b > 16 * MIB for b in args.block_bytes):
        p.error("--block-bytes must be 4096-byte multiples up to 16 MiB")
    if args.out and args.out.exists():
        p.error("--out already exists; select a new output file")
    result = {"schema_version": 1, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "host": inventory(), "parameters": vars(args).copy(), "baseline": baseline()}
    for key, measure in (("cpu", lambda: cpu_copy(args.mem_mib, args.seconds)),
                         ("storage", lambda: storage(args)), ("gpu", lambda: gpu_copy(args))):
        if key in sections:
            try:
                result[key] = measure()
                result[key]["status"] = "measured"
            except (OSError, ValueError, RuntimeError, AttributeError, subprocess.SubprocessError) as err:
                detail = (err.stderr or b"").decode(errors="replace") if isinstance(err, subprocess.CalledProcessError) else ""
                result[key] = {"status": "unavailable", "reason": str(err), "detail": detail[-500:]}
    payload = json.dumps(result, indent=2, default=str) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(payload)
    else:
        sys.stdout.write(payload)


if __name__ == "__main__":
    main()
