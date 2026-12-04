# CUDA transfer and kernel traces

These auxiliary runs profile the pinned OLMoE control. The timed benchmark uses its own requests and uninstrumented server processes. Use the [timed controls](../control/) for latency and throughput.

## Measured transfer cost

The table shows the median of two repeat requests per placement. Each request processed 61 input tokens and generated 64 tokens. The 256 MiB expert cache used default repacking on both GPUs.

| GPU | Expert placement | Explicit HtoD per request | HtoD share of request | Time within any traced GPU span |
| --- | --- | ---: | ---: | ---: |
| A100 | Resident | 3.40 MiB | 0.70% | 79.00% |
| L4 | Resident | 3.40 MiB | 0.19% | 87.79% |
| A100 | CPU | 3.14 GiB | 30.23% | 35.56% |
| L4 | CPU | 3.14 GiB | 29.67% | 35.49% |
| A100 | 256 MiB cache | 27.25 GiB | 39.87% | 42.30% |
| L4 | 256 MiB cache | 27.19 GiB | 39.11% | 42.41% |

The cache moved about 8.7 times as many visible host-to-device bytes as CPU placement. No visible host-to-device copy overlapped a kernel or a CUDA graph span in these 18 request windows. Both placements also spent over half their time outside traced GPU spans. These measurements establish a transfer cost. They leave the cause of the remaining time open.

## Evidence

The extracts and their receipts use Nsight Systems 2025.1.3.140. No copy crossed a request boundary. All 18 output sequences matched the corresponding uninstrumented greedy requests on the same GPU with the same placement. Each receipt gives the report and SQLite checksums and all three token fingerprints. The six binary reports have verified private local copies. The repository contains their extracts and receipts.

## How to read the files

Each `GPU/placement/memcpy.json` contains three client request windows. Request 0 is the first call after server startup. Requests 1 and 2 repeat that prompt with prompt caching off. Each window includes prefill and decode. Model loading and startup occur before the first window. These runs use greedy decoding.

The [request table](request-windows.csv) gives bytes and event counts for each copy direction. HtoD means host to device. DtoH means device to host. DtoD means device to device. The table gives the fraction of each request covered by kernels, explicit copies, and whole CUDA graphs. Concurrent intervals count once in each union. The overlap column measures time when both a kernel and a host-to-device copy ran. Each extract preserves other copy types and the top kernels by summed time.

Byte counts measure transfer payload. Repeated uploads count each time. The extractor counts an explicit copy when both endpoints fall within a request. The boundary count flags events that cross either endpoint. Direct access to mapped host memory and traffic outside the traced process tree fall outside this byte count. PCIe link counters in the timed runs cover different activity. [NVIDIA's Nsight Systems analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

Nsight traced CUDA graphs as single spans. Those spans include gaps between nodes and can hide individual kernel and copy events. The explicit copy totals can therefore undercount traffic. The union of traced GPU spans includes graphs, visible kernels, copies, and memory fills. A kernel-active interval can include stalls on memory. To tell whether memory or arithmetic limits a kernel, measure bandwidth and instruction throughput. Time outside traced GPU spans can include CPU expert evaluation, driver work, and client overhead. A CPU trace would distinguish those causes.

## Reproduce the profile

Use a CUDA host with the pinned server, control GGUF, CUDA headers and Nsight Systems. Start from the repository root. The script creates a new output directory per run. Set `NSYS`, `CC`, or `CUDA_HOME` to select other tool locations.

```sh
benchmarks/systems/profile/run.sh /absolute/path/to/llama-server /absolute/path/to/control.gguf resident profile-resident
benchmarks/systems/profile/run.sh /absolute/path/to/llama-server /absolute/path/to/control.gguf cpu-experts profile-cpu-experts
benchmarks/systems/profile/run.sh /absolute/path/to/llama-server /absolute/path/to/control.gguf expert-cache profile-expert-cache
```

The script records the trace, SQLite export, control requests, token fingerprints, and derived JSON. Regenerate the table with the following command.

```sh
python3 benchmarks/systems/profile/summarize_profiles.py benchmarks/results/systems-20261204/profiling
```
