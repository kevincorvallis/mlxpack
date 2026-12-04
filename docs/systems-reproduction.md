# Reproduce the hardware and inference study

Start from the study checkout, which extends commit `310a67dfdd5933b694d873d1d63f12c6fd185786`. The commands below run on the machine under test. Keep the client and server on that machine. The study uses release builds and one request at a time.

## Characterize a machine

1. Check free space on the intended volume and look for active GPU jobs.
2. Set `scratch` to an existing directory on that volume. Set `out` to a new results directory.
3. Run the memory and storage probes. Use a separate result name for each repetition.

```sh
mkdir -p "$out"
python3 benchmarks/systems/hardware.py --sections cpu,gpu \
  --mem-mib 512 --gpu-mib 512 --seconds 3 --out "$out/memory-1.json"
python3 benchmarks/systems/hardware.py --sections storage --storage-dir "$scratch" \
  --file-mib 2048 --seconds 16 --throughput-only --out "$out/storage-1.json"
python3 benchmarks/systems/hardware.py --sections storage --storage-dir "$scratch" \
  --file-mib 2048 --seconds 4 --random-only --out "$out/latency.json"
```

For the historical Mac runs, use both storage commands above. On each CUDA VM, omit `--throughput-only` and skip the separate latency command. The CUDA trials recorded latency and bandwidth together.

The storage probe creates a temporary regular file. It uses `O_DIRECT` on Linux and `F_NOCACHE` on macOS. Inspect the process disk counters in each window. On a virtual disk, the guest cannot tell what the storage server cached. Check the cloud disk type separately from the interface the guest sees. A mapped NVMe device can represent network storage.

Memory-copy figures report payload bytes per second. The GPU device-to-device probe also reports the sum of logical reads and writes. Mac and CUDA use different copy engines. These figures measure copy throughput. Model kernels use different access patterns.

## Run the common control

The [control manifest](../benchmarks/systems/control.json) pins the publisher, file size, SHA-256, encoding and llama.cpp commit. Both builds must use the same source revision. Inspect free space for the 4,213,512,256-byte GGUF, the source tree and the build. Download the GGUF directly on the test host.

```sh
pin=benchmarks/systems/control.json
model="$PWD/OLMoE-1B-7B-0125-Q4_K_M.gguf"
weight_url=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["url"])' "$pin")
test -s "$model" || curl -fLSs "$weight_url" -o "$model"
src_rev=7a7142b20f012d06e9a351e3ab0bc9b6553b9475
curl -fLSs "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$src_rev" -o engine.tar.gz
tar xzf engine.tar.gz
src="$PWD/llama.cpp-$src_rev"
```

The source archive used for this study had SHA-256 `747471d795cc8c402bd66cf7b5978d3834c8517084701d7faa7e6a2e41b987fc`. Point `src` at the extracted tree. Configure one backend per machine.

```sh
# Mac Studio
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF

# NVIDIA. Use 80 for A100 or 89 for L4.
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
```

For the study’s CUDA builds, CMake used CUDA 12.9, GCC 12 and `LLAMA_OPENSSL=OFF`. The build receipts list backend flags and file hashes. The archive includes the four-thread runner. [A100 build](../benchmarks/results/systems-20261204/control/a100-build.json) · [L4 build](../benchmarks/results/systems-20261204/control/l4-build.json) · [Runner at CUDA build](../benchmarks/results/systems-20261204/control/resident-at-cuda-build.py)

Build the server with `cmake --build "$src/build" --target llama-server --parallel 4`. Set `model` to the local GGUF. Set `backend` to `Metal` or `CUDA`. Use an unused output path for each run.

```sh
python3 benchmarks/systems/resident.py --server "$src/build/bin/llama-server" \
  --model "$model" --backend "$backend" --placement resident --out "$out/resident"
```

Repeat with `--placement cpu-experts` to keep expert weights on the CPU. Use `--placement expert-cache` for a 256 MiB GPU expert cache. Inspect the placement messages and any backend fallback. The fixed GGUF remains unchanged across these interventions. The artificial cache limit tests software placement on a model small enough to fit on each accelerator.

The runner verifies the GGUF and sends the same raw input IDs to every backend. It fixes the context capacity at 2,048, the prompt processing batch and microbatch at 512, and the output at 64 tokens. It disables prompt reuse, server warmup, flash attention and drafting. It uses greedy decoding with EOS suppressed. The first request has its own record. Five more requests share loaded weights. File verification reads the GGUF before server launch, so the first request cannot serve as a cold-disk startup test.

The Metal build disabled its expert cache when CPU weights used the default repacked layout. Use `--no-repack` on this arm. Run a separate CPU-expert arm with the same setting. Save the failure log when a backend disables the cache.

For fixed-output trials, add `--replay-reference benchmarks/results/systems-20261204/control/metal-resident/request-01.json`. Keep its sibling manifest in place. The runner checks the prompt IDs and forces the reference output IDs with the engine's token grammar. Each output must contain all 64 reference tokens. Compare these times to other grammar runs. For the CPU sensitivity test, add `--threads 1 --repeats 3` to the CPU-expert replay. The other comparisons used four workers.

Every streaming event carries its returned token IDs and an arrival timestamp. The client computes decode throughput from the intervals after the first token. It leaves interval metrics empty when the server groups tokens. The raw record also includes llama.cpp’s prompt and generation timers. Compare input and output IDs before attributing differences to hardware. Different generated tokens can select different experts.

## Repeat the large checkpoint trials

Use the existing working Streamlx environment on Trinity. Check [shard identity](../benchmarks/results/systems-20261204/large/model-identity.json) and verify the compact pack. Run `python3 benchmarks/systems/large.py --help` for input and output arguments. Each observed arm has a `manifest.json` with exact settings, mount types, source hashes and pack identity. Use the same checkpoint, pack layout, prompt, expert budget, output length and drafting setting for a paired comparison.

Use a separate output directory per arm. Set `qwen`, `deepseek`, and the two pack variables to the local directories.

```sh
pins=benchmarks/results/systems-20261204/large/model-identity.json
python3 benchmarks/systems/large.py --identity "$pins" --model "$qwen" \
  --pack "$qwen_pack" --pairs 3 --out "$out/qwen-envoy"
python3 benchmarks/systems/large.py --identity "$pins" --model "$deepseek" \
  --pack "$deepseek_pack" --pairs 3 --out "$out/deepseek-envoy"
python3 benchmarks/systems/large.py --identity "$pins" --model "$qwen" \
  --pack "$qwen_pack" --draft-head auto --pairs 3 --out "$out/qwen-spec-envoy"
python3 benchmarks/systems/crossover.py --identity "$pins" --model "$qwen" \
  --pack "$qwen_pack" --internal-temp /private/tmp --blocks 3 --out "$out"
```

The runner starts a fresh process for each request. It invalidates only the checkpoint files and sidecar for the cold condition, then checks residency. The next run starts with the OS cache left by its paired predecessor. Record how many bytes remain. Large checkpoints cannot fit in this Mac’s file cache. During split-placement trials, the sidecar changes drives and the source shards stay on the Envoy.

The large-model TTFT clock starts at process launch. The resident server TTFT clock starts at the HTTP request. Keep these populations separate. The Mac measures MLX peak allocations and process RSS independently. Adding them would count some memory twice. Its SMC power sensor covers the whole machine. NVML reads the NVIDIA board energy counter before and after each request. Device-wide power samples also retain their time coverage. Compare energy only within the same sensor scope.

Use the [CUDA profiler instructions](../benchmarks/results/systems-20261204/profiling/README.md) to collect explicit copies and kernel spans. The timed controls run without Nsight.

## Rebuild the analysis

```sh
python3 benchmarks/systems/analyze_layouts.py
python3 benchmarks/systems/summarize_large.py benchmarks/results/systems-20261204/large
python3 benchmarks/systems/plot_large.py benchmarks/results/systems-20261204/large/trials.csv \
  benchmarks/results/systems-20261204/analysis/large-model-trials.png
python3 benchmarks/systems/summarize_hardware.py
python3 benchmarks/systems/study_matrix.py
```

The analysis scripts that generate figures use Matplotlib. Use the pinned source tree and build flags in each build receipt to reproduce the native backends. The summaries preserve each timing and cache convention. Each measured row links to its source. The matrix uses empty cells for unavailable measurements.
