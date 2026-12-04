# MoE inference when accelerator memory is scarce

**December 4, 2026.** The A100 led when the control model fit on the GPU. On identical input and output tokens, it reached 402 tokens/s, versus 239 on the L4 and 203 on the M4 Max. Moving expert weights to the CPU reversed the A100–Mac result. The Mac reached 83 tokens/s and the A100 reached 45. This tests a placement policy on a model that fits all three accelerators.

Streamlx ran the 99 GiB Qwen and 319 GiB DeepSeek checkpoints on the Mac’s external SSD. Cold greedy decode reached 7.53 and 2.21 tokens/s respectively. The CUDA engines we checked did not establish support for either exact encoding. Their relative speed on those checkpoints remains unknown.

[Benchmark matrix](../benchmarks/results/systems-20261204/analysis/benchmark-matrix.csv) · [Raw data](../benchmarks/results/systems-20261204/) · [Reproduction instructions](systems-reproduction.md) · [Engine and checkpoint compatibility](systems-engines.md)

## What the comparisons isolate

| Question | Intervention | What it can establish |
|---|---|---|
| Does packing help? | Compare byte-verified layouts of one checkpoint on one SSD, holding the expert budget and prompt fixed. | Layout effects on read calls, requested bytes, read wait and decode speed. |
| Do prior reads help? | Start a fresh process, measure file residency, then repeat immediately after the cold trial. | Shows what changed on the immediate repeat and how many pages survived. Each process creates new expert and KV caches. |
| Does the storage tier matter? | Place the complete 16 GiB Qwen3-30B model and pack on one drive at a time in the archived study. Move only Qwen3.8’s sidecar in the new trial. | The first test changes the entire storage path. The second tests a split configuration and counts bytes read from each part. |
| What does CPU placement cost? | Use the same GGUF and llama.cpp source on every platform. Move expert weights to the CPU or enable a small GPU expert cache. | The combined effect of placement, backend kernels, scheduling and data movement. |
| Can unified memory explain the difference? | Measure disk traffic, isolated copy rates and accelerator residency. | Apple’s path avoids the explicit PCIe upload. Different chips and kernels prevent a separate percentage attribution to unified memory. |

## Machines and storage

The 14-core M4 Max has a 32-core GPU and 36 GiB of shared physical memory. The 500 GB Apple SSD uses Apple Fabric. The 4 TB OWC Envoy Ultra contains a PCIe SSD attached over Thunderbolt 5. Both volumes use APFS. The internal volume had 52 GiB free at inventory. The Envoy had 1.79 TiB free. Neither large checkpoint fit there.

The original L4 and A100 GCE machines both returned a zonal capacity error. They stayed stopped. The CUDA measurements use temporary machines with the same machine types and GPU counts. The A100 uses `a2-highgpu-1g` in `us-central1-f`. The L4 uses `g2-standard-16` in `us-central1-c`. Each replacement has a fresh 100 GiB balanced persistent disk. Google serves these disks over the network. The original boot disks had 200 GiB on the A100 and 250 GiB on the L4. Each fresh guest reported 80 GiB available before model download. The A100 driver exposed 40,960 MiB and a maximum Gen4 ×16 PCIe link. The L4 exposed 23,034 MiB and a maximum Gen3 ×16 link on this VM. Disk size can affect performance, so the replacement disk observations apply to the replacement configuration. [Original inventory and start failures](../benchmarks/results/systems-20261204/cloud/) · [Replacement GPU and disk inventory](../benchmarks/results/systems-20261204/cloud/temporary-inventory.json) · [Mac disk inventory](../benchmarks/results/systems-20261204/hardware/storage-inventory.json) · [Google Cloud disk performance](https://docs.cloud.google.com/compute/docs/disks/performance)

Google confirmed deletion of the temporary A100 at 07:48 Pacific and the temporary L4 at 07:50 Pacific. A cross-zone check found zero remaining temporary VMs or boot disks. Both original machines remained stopped. Estimated list-price cost was $2.69, including compute, storage and a conservative network allowance. The invoice may differ. [Lifecycle and cost receipt](../benchmarks/results/systems-20261204/cloud/temporary-lifecycle.json)

## Hardware characterization

All rates below count payload bytes. A copy reads and writes each payload byte. Copy and throughput values are medians over three trials. The Mac latency percentiles come from a separate trial per disk.

| Machine | Host / accelerator memory | CPU copy, 1 / 8 workers (GB/s) | GPU copy (GB/s) | Pinned host→GPU / GPU→host (GB/s) |
|---|---|---:|---:|---:|
| M4 Max | 36 GiB shared | 60.87 / 135.15 | 138.00 | Shared memory |
| A100 | 85 GiB / 40 GB | 5.25 / 31.36 | 677.93 | 12.35 / 13.19 |
| L4 | 64 GiB / 24 GB | 5.36 / 38.91 | 115.55 | 12.35 / 13.18 |

| Machine and volume | Burst GB/s | Sustained GB/s | Full-expert QD1 p50 / p95 µs | Full-expert QD8 GB/s |
|---|---:|---:|---:|---:|
| A100 VM · 100 GiB network PD | 0.19 | 0.176 | 15,660 / 16,003 | 0.18 |
| L4 VM · 100 GiB network PD | 0.20 | 0.176 | 15,655 / 16,371 | 0.18 |
| M4 Max · Envoy Ultra TB5 SSD | 5.66 | 5.65 | 536 / 555 | 6.32 |
| M4 Max · internal NVMe SSD | 5.01 | 4.89 | 606 / 682 | 6.41 |

[Hardware summary with variance and run counts](../benchmarks/results/systems-20261204/analysis/hardware-summary.csv) · [Hardware chart](../benchmarks/results/systems-20261204/analysis/hardware-overview.png)

Both network disks sustained 0.176 GB/s. The Mac’s 16-second sequential window reached 5.65 GB/s on the Envoy and 4.89 GB/s internally. Full-expert random reads tell a different story at different queue depths. For a 2,764,800-byte read with one request in flight, median latency was 536 µs externally and 606 µs internally. With eight outstanding requests it was 3,782 µs externally and 3,393 µs internally. Both disks approached 6.4 GB/s in the queued throughput test. A single sequential number does not predict an inference workload’s wait time.

The disk trials record process-attributed read bytes as an independent check on cache bypass. The repeated workload spans a 2 GiB fixture. The sustained window lasted 16 seconds. Longer runs could expose thermal limits. The Mac remained in regular use. The first memory trial observed 35% idle CPU, and each run saved a background-load snapshot. [Hardware receipts](../benchmarks/results/systems-20261204/hardware/)

## Byte-identical resident and offload controls

| Device | Expert placement | Prefill tok/s | Greedy decode tok/s (SD) | TTFT ms | ITL p50 / p95 ms | First output difference¹ | Fixed-output decode tok/s (SD) |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Max | Resident | 1762.6 | 264.1 (2.3) | 36.6 | 3.7 / 4.6 | All match | 203.2 (5.5) |
| A100 | Resident | 4498.2 | 423.9 (2.0) | 14.9 | 2.3 / 2.4 | 59 | 402.1 (1.1) |
| L4 | Resident | 2628.6 | 248.0 (1.7) | 24.3 | 4.0 / 4.1 | 59 | 238.6 (0.9) |
| M4 Max | CPU experts | 243.9 | 86.2 (16.7) | 253.3 | 11.0 / 16.4 | 48 | 83.1 (6.6) |
| A100 | CPU experts | 83.3 | 44.8 (0.2) | 733.4 | 22.2 / 23.2 | 39 | 44.8 (0.4) |
| L4 | CPU experts | 83.1 | 43.9 (0.2) | 736.0 | 22.7 / 23.0 | 59 | 43.8 (0.2) |
| M4 Max | CPU experts, repack off | 216.9 | 77.5 (4.3) | 282.1 | 12.5 / 14.5 | 59 | 72.2 (8.8) |
| A100 | CPU experts, repack off | 83.2 | 43.9 (0.1) | 734.4 | 22.7 / 23.4 | 39 | — |
| L4 | CPU experts, repack off | 83.1 | 44.0 (0.3) | 735.3 | 22.7 / 23.0 | 59 | — |
| M4 Max | 256 MiB expert cache (repack off) | 211.6 | 21.2 (2.7) | 289.0 | 44.5 / 60.1 | All match | 22.1 (4.1) |
| A100 | 256 MiB expert cache | 87.6 | 9.2 (0.1) | 698.1 | 109.2 / 116.7 | 59 | 9.2 (0.1) |
| A100 | 256 MiB expert cache (repack off) | 87.8 | 9.2 (0.1) | 696.4 | 110.4 / 118.2 | 59 | 9.2 (0.1) |
| L4 | 256 MiB expert cache | 88.1 | 9.2 (0.1) | 694.0 | 109.4 / 117.6 | 59 | 9.2 (0.1) |
| L4 | 256 MiB expert cache (repack off) | 88.2 | 9.3 (0.1) | 693.2 | 108.2 / 117.4 | 59 | 9.2 (0.1) |

¹ Compared with the 64 tokens from the Metal resident reference. Greedy rows summarize the five requests after the first. All table rows used four CPU workers. Fixed-output rows use the same grammar on every platform to force the reference sequence. Their timings include the grammar sampler. Fixed IDs control the prompt history. Kernels can still make different routing decisions.

![Control decode throughput with identical output tokens](../benchmarks/results/systems-20261204/analysis/control-replay.png)

The matrix also reports the first request after server startup. The process had already loaded and verified the model at that point. A zero disk counter over a request means that the process incurred no OS-attributed storage reads in that window. [Greedy decode chart](../benchmarks/results/systems-20261204/analysis/control-decode.png) · [Latency, memory and energy summaries](../benchmarks/results/systems-20261204/analysis/control-summary.json)

The M4 Max exceeded the L4 in free-running resident decode, 264 versus 248 tokens/s. The L4 led on fixed outputs, 239 versus 203. Both CUDA resident runs first diverged from the Metal reference at token 59. The grammar also adds sampling work, so these data cannot assign the reversal to token choice alone.

All control requests used 61 identical input IDs and generated 64 IDs. The main arms used one fresh server each, with one first request and five repeats. The supplemental one-worker runs used three repeats. Prompt caching and speculative decoding were off. The model file was 4,213,512,256 bytes. All 17 offloadable layers went to the accelerator in the resident condition. On Metal the loader also reported 55.27 MiB of mapped CPU buffers. The timing samples distinguish token delivery from text fragments and preserve all generated IDs. [Control pin](../benchmarks/systems/control.json) · [Raw control requests](../benchmarks/results/systems-20261204/control/)

The table gives medians for five greedy repeats. The energy counter covers the NVIDIA board during each request. GPU memory is the peak sampled during the request. Host RSS is the highest child-process peak, including the server. [Control telemetry](../benchmarks/results/systems-20261204/analysis/control-summary.json)

| Expert placement | A100 board J | L4 board J | A100 / L4 GPU GiB | A100 / L4 host RSS GiB |
|---|---:|---:|---:|---:|
| Resident | 30.0 | 21.9 | 4.71 / 4.45 | 4.26 / 4.21 |
| CPU experts | 119.2 | 70.3 | 1.17 / 0.91 | 4.59 / 4.54 |
| 256 MiB expert cache | 407.7 | 243.8 | 1.42 / 1.16 | 4.59 / 4.55 |

## Exact checkpoints larger than accelerator memory

All weights and the pack were on the Envoy for these trials. Each row summarizes three fresh processes. Decode uses the first and last emitted token. TTFT starts at process launch. Prefill excludes load time. The latency columns show the median of three per-run percentiles.

| Model | File cache | Draft | Prefill tok/s | Decode tok/s (SD) | TTFT s | ITL p50 / p95 ms | Disk MB/output | Expert hit |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen 99 GiB | Cold | Off | 9.39 | 7.53 (0.37) | 6.48 | 122 / 176 | 312 | 75.1% |
| Qwen 99 GiB | Partly primed | Off | 9.73 | 8.44 (0.17) | 6.44 | 116 / 160 | 312 | 75.2% |
| Qwen 99 GiB | Cold | On | 9.55 | 8.92 (0.46) | 6.43 | 121 / 227 | 332 | 75.1% |
| Qwen 99 GiB | Partly primed | On | 10.07 | 9.51 (0.42) | 6.95 | 115 / 216 | 333 | 75.1% |
| DeepSeek 319 GiB | Cold | Off | 3.15 | 2.21 (0.22) | 12.73 | 453 / 551 | 1736 | 37.6% |
| DeepSeek 319 GiB | Partly primed | Off | 3.18 | 2.16 (0.10) | 12.90 | 452 / 550 | 1741 | 37.6% |

Qwen generated 48 tokens from 29 inputs with an 8 GiB expert budget. DeepSeek generated 24 from 21 with a 4 GiB budget. All output IDs matched across conditions for each model. The three primed Qwen runs beat their paired cold runs by 3.2% to 14.0%. DeepSeek’s changes ranged from −2.2% to +12.0%.

Qwen’s draft head raised median cold decode from 7.53 to 8.92 tokens/s. Its p95 inter-token delay rose from 176 to 227 ms. Speculation emitted groups of accepted tokens. The raw events preserve their delivery times. [Request records and paired differences](../benchmarks/results/systems-20261204/large/)

![Large-model decode and paired changes from moving the Qwen sidecar](../benchmarks/results/systems-20261204/analysis/large-model-trials.png)

During fresh cold greedy decode, Qwen spent 55% of its time fetching experts. DeepSeek spent 72%. Peak MLX allocations reached 12.1 and 15.0 GiB respectively. Median device-wide GPU activity was 49% and 58%. The Mac’s system power sensor recorded 448 J across 5.53 seconds of Qwen decode and 810 J across 10.08 seconds of DeepSeek decode. Those are partial sampled windows. Device activity includes work from other applications. [Trial-level counters](../benchmarks/results/systems-20261204/large/trials.csv)

Qwen uses 106,275,548,677 bytes across 21 shards. DeepSeek uses 342,712,426,243 bytes across 53. The new trials matched every shard’s name, size and recorded download ETag to the pinned upstream revision. They did not rehash every local shard body. Each new compact pack has a manifest hash. Historical DeepSeek runs omitted the checkpoint revision. Matching output IDs on the tested prompt adds evidence of repeatability. [Model identity records](../benchmarks/results/systems-20261204/large/model-identity.json)

**Packing.** Six cold, counterbalanced Qwen blocks support a narrow result. Against stock, compact reduced reader calls by a median 55.4% and fetch time by 17.5%. Logical bytes rose 0.4%. Median paired throughput improved 9.8%, with a sample SD of 10.2 percentage points. Compact beat stock in five blocks. Against full packing, compact reduced fetch time in all six blocks and won on decode throughput in three. The compact pack added 7.03 GiB. The full pack added 63.28 GiB. These data support reducing request overhead and improving access patterns. They do not support reduced bytes as the explanation. [Paired effects and raw references](../benchmarks/results/systems-20261204/analysis/layout-summary.json)

![Paired layout effects](../benchmarks/results/systems-20261204/analysis/paired-layout-effects.png)

**Moving only the compact Qwen pack.** The new crossover left all 99 GiB of model shards on the Envoy. Only the 7.03 GiB sidecar moved. Both copies had the same SHA-256. The internal sidecar changed cold throughput by +2.3%, +22.9% and +2.1% across three paired blocks. With partly primed files, the changes were +5.8%, +25.7% and −21.9%. The sidecar supplied 11.1% of requested expert bytes. These observations leave the size of a repeatable benefit uncertain. [Crossover measurements](../benchmarks/results/systems-20261204/large/paired-contrasts.csv)

**Changing the entire storage tier.** The archived Qwen3-30B test used a 16 GiB checkpoint and a 2 GiB expert budget. Compact packing gave 6.10 tokens/s externally and 5.08 on the internal SSD. Stock reached 5.38 and 4.52 respectively. The external advantage was 20.1% for compact and 18.9% for stock. Four separate warm runs with all experts held reached 108.1 tokens/s in Streamlx. These figures use their source clocks. The older tier record does not pin a model revision. [Tier trials](../benchmarks/results/tier-compare-qwen30b-cold.json)

![Qwen3-30B memory and storage tiers](../benchmarks/results/systems-20261204/analysis/qwen30b-memory-tiers.png)

## Bottlenecks and interpretation

The archived cold 48-token Qwen experiment spent about 62% of stock decode time in expert fetches. Compact reduced that share to 56%. Archived cold DeepSeek requested about 1.95 GB per timed step and hit its expert cache about 38% of the time. Expert fetches accounted for 71% of compact decode time. In both cases a layout change reduced time while moving nearly the same bytes. This identifies the expert read path as a major constraint. Its measured wait includes I/O submission, OS work and completion. Assigning all of that time to flash media would overstate the device cost.

| Workload | Diagnosis | Evidence and limit |
|---|---|---|
| Large Qwen and DeepSeek, cold greedy | The expert read path limits decode. | Fetches occupied 55% and 72% of new decode time. Qwen’s layout ablation changed fetch time with almost the same requested bytes. Kernel execution, OS overhead and other weights occupy the rest. |
| Resident OLMoE, one sequence | Accelerator execution and token delivery dominate. | Weights fit on the accelerator and measured repeats had zero process disk reads. GPU activity, kernel timing and copy bandwidth alone cannot distinguish a compute limit from device-memory bandwidth. |
| OLMoE, CPU experts | Host execution and transfers constrain the request. | Worker sensitivity tests and separate GPU traces below quantify both effects. All three devices use the same GGUF and reference tokens. |
| OLMoE, 256 MiB expert cache | Cache misses, copies and scheduling limit performance. | Only about 15.5% of small-batch expert lookups hit the cache. On Metal this policy still copies expert weights within shared physical memory. On CUDA each miss can also require a PCIe upload. |
| Two GCE balanced disks | The probe measures the network-backed I/O path. | Performance includes guest, network and provider behavior. Neither VM had local SSDs. The CUDA inference controls kept the GGUF in host memory or GPU memory. |

The one-worker replay tests how much CPU execution affects the host-expert path. Increasing from one to four workers raised decode from 27.44 to 83.07 tokens/s on the M4 Max. It raised A100 throughput from 14.03 to 44.81 and L4 throughput from 13.49 to 43.77. The prompt, output tokens, backend and placement stayed fixed within each machine. CPU work matters even with a fast GPU. These measurements leave the split between arithmetic and memory stalls unresolved. [Thread-count trials](../benchmarks/results/systems-20261204/analysis/benchmark-matrix.csv)

Nsight traced separate greedy requests, excluding model startup. The following figures are medians over two repeats per GPU. All 18 profiled requests matched their corresponding uninstrumented arm’s output tokens. The times describe the profile run. [Per-request transfer and trace data](../benchmarks/results/systems-20261204/profiling/request-windows.csv)

| Expert placement | Explicit host→GPU bytes per request, A100 / L4 | H2D copy time as % of request, A100 / L4 |
|---|---:|---:|
| Resident | 3.40 / 3.40 MiB | 0.70% / 0.19% |
| CPU experts | 3.141 / 3.136 GiB | 30.23% / 29.67% |
| 256 MiB expert cache | 27.249 / 27.194 GiB | 39.87% / 39.11% |

Moving expert weights to host memory still produced substantial PCIe traffic. The small cache increased explicit uploads about ninefold over CPU placement on both GPUs. The two GPUs delivered nearly identical decode rates under these conditions despite a roughly sixfold difference in their device-copy tests. PCIe transfers explain part of the cost. Cache management, many short copies and host execution also matter. Nsight captured graph spans that can hide internal transfers or gaps. The trace leaves the cause of the remaining time open.

The M4 Max’s no-repack cache also lost to CPU placement on matched tokens, 22.05 versus 72.18 tokens/s. Its engine counted 145.7 GiB uploaded across six requests with only 15.53% small-batch cache hits. These are logical copies on a unified-memory machine. They do not cross a discrete GPU’s PCIe link. Cold greedy runs on the larger models produced 75% cache hits for Qwen and 38% for DeepSeek.

The primary control held the context and batch fixed. A change in GPU arithmetic or memory clocks, kernel performance counters, or a batch sweep could distinguish a compute limit from a bandwidth limit. This study supplies no measured crossover threshold for either resource.

The exact CUDA rows for Qwen and DeepSeek remain open. llama.cpp supports these model families in GGUF. Qwen’s MLX export uses mixed-width affine weights. DeepSeek’s export combines affine weights with MXFP8 and MXFP4. The searched engines did not establish a faithful CUDA reader for these exact exports. The L4’s nominal GPU and host memory combined are smaller than Qwen. The A100’s combined capacity exceeds Qwen’s checkpoint size, but allocation, workspace and placement can still make it fail. DeepSeek exceeds both machines’ combined memory and the capacity of either original boot disk. A stockout, insufficient disk space and an incompatible loader are different outcomes. None yields a throughput measurement. [Compatibility evidence](systems-engines.md)

## Scope of the evidence

Each repeated group uses one physical host, one model revision and one fixed prompt. The reported variability describes repeated execution on those hosts. It cannot estimate variation across devices, prompts, routes or cloud tenants. The raw files contain token IDs, counters and the time each sample covers. Blank measurements mean unavailable. Memory peaks overlap on Apple unified memory. Device-wide power and GPU activity include other processes. Whole-Mac SMC energy and NVIDIA board-only energy cover different components.

The study has no valid cross-platform winner for the two large checkpoints. A direct test needs a CUDA engine that preserves this encoding, or a separately declared encoding supported on both platforms. It also needs enough storage for the checkpoint, a measured storage path and matched token sequences. Replacing quantization only on NVIDIA would change both memory traffic and computation.
