"""Sample device-wide utilization. GPU power is available on supported NVIDIA drivers."""
import csv
import ctypes as ct
import json
from pathlib import Path
import platform
import plistlib
import re
import statistics
import subprocess
import threading
import time


STATS_SMC = Path("/Applications/Stats.app/Contents/Resources/smc")


def mac_system_watts():
    """Stats exposes the SMC system-total power sensor (PSTR) on supported Macs."""
    if not STATS_SMC.is_file():
        return None
    try:
        data = subprocess.check_output([str(STATS_SMC), "list", "-p"], text=True,
                                       stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"^\[PSTR\]\s+(\d+(?:\.\d+)?)\s*$", data, re.MULTILINE)
    return float(match[1]) if match and float(match[1]) > 0 else None


class NvidiaCounters:
    """Read optional NVML counters on device 0, the sole accelerator in these VMs."""
    def __init__(self):
        self.handle = ct.c_void_p()
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle)):
            raise OSError("NVML device 0 unavailable")

    def energy_mj(self):
        energy = ct.c_ulonglong()
        read = getattr(self.lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if read and read(self.handle, ct.byref(energy)) == 0:
            return energy.value
        return None

    def link_rates(self):
        # NVML reports device TX and RX averages over its most recent 20 ms.
        rates = {}
        for mode, name in enumerate(("pcie_tx_KBps", "pcie_rx_KBps")):
            value = ct.c_uint()
            read = getattr(self.lib, "nvmlDeviceGetPcieThroughput", None)
            if read and read(self.handle, mode, ct.byref(value)) == 0:
                rates[name] = value.value
        return rates


class Sampler:
    def __init__(self, interval=.2):
        self.nvml = None
        if platform.system() == "Linux":
            try:
                self.nvml = NvidiaCounters()
            except (AttributeError, OSError):
                pass
        self.interval = interval
        self.samples = []
        self.errors = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def snapshot(self):
        if platform.system() == "Darwin":
            output = subprocess.check_output(["ioreg", "-a", "-r", "-c", "AGXAccelerator", "-d", "1"],
                                             timeout=2)
            stats = plistlib.loads(output)[0]["PerformanceStatistics"]
            return {"util_pct": stats["Device Utilization %"], "system_watts": mac_system_watts(),
                    "device_used_bytes": stats.get("In use system memory")}
        output = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits"], timeout=2, text=True)
        util, mib, watts = next(csv.reader(output.splitlines(), skipinitialspace=True))
        return {**(self.nvml.link_rates() if self.nvml else {}), "util_pct": float(util), "device_used_bytes": int(float(mib) * 2**20),
                "watts": None if "N/A" in watts or "Not Supported" in watts else float(watts)}

    def collect(self):
        while not self.stop_event.is_set():
            start = time.monotonic()
            try:
                reading = self.snapshot()
            except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
                self.errors.append(str(error))
                break
            reading["monotonic_s"] = (start + time.monotonic()) / 2
            self.samples.append(reading)
            self.stop_event.wait(max(0, self.interval - (time.monotonic() - start)))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc_info):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def write(self, path):
        with path.open("x") as stream:
            json.dump({"scope": "entire device, sampled, includes other applications",
                       "target_interval_s": self.interval, "samples": self.samples,
                       "errors": self.errors}, stream, indent=2)
            stream.write("\n")

    def summarize(self, start, end):
        points = [p for p in self.samples if start <= p["monotonic_s"] <= end]
        mem = [p["device_used_bytes"] for p in points if p.get("device_used_bytes") is not None]
        powered = [p for p in points if p.get("watts") is not None]
        energy = sum((b["monotonic_s"] - a["monotonic_s"]) * (b["watts"] + a["watts"]) / 2
                     for a, b in zip(powered, powered[1:]))
        system = [p for p in points if p.get("system_watts") is not None]
        system_j = sum((b["monotonic_s"] - a["monotonic_s"]) * (b["system_watts"] + a["system_watts"]) / 2
                       for a, b in zip(system, system[1:]))
        pcie = {}
        for key in ("pcie_tx_KBps", "pcie_rx_KBps"):
            samples = [p for p in points if key in p]
            if len(samples) >= 2:
                pcie[key.replace("KBps", "sampled_KB")] = sum(
                    (b["monotonic_s"] - a["monotonic_s"]) * (b[key] + a[key]) / 2
                    for a, b in zip(samples, samples[1:]))
                pcie["pcie_covered_s"] = samples[-1]["monotonic_s"] - samples[0]["monotonic_s"]
        return {**pcie, "sampled_system_joules": system_j if len(system) > 1 else None,
                "system_energy_covered_s": system[-1]["monotonic_s"] - system[0]["monotonic_s"]
                if len(system) > 1 else None, "samples": len(points), "mean_gpu_util_pct": statistics.mean(
                    p["util_pct"] for p in points) if points else None,
                "peak_sampled_device_used_bytes": max(mem) if mem else None,
                "sampled_gpu_joules": energy if len(powered) > 1 else None,
                "energy_covered_s": powered[-1]["monotonic_s"] - powered[0]["monotonic_s"]
                if len(powered) > 1 else None}
