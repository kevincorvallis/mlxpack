# Benchmark protocol

The test machine was a 36 GiB M4 Max Mac Studio (500 GB internal SSD) with an external 4 TB OWC Envoy Ultra SSD. The Envoy Ultra connected over an 80 Gb/s Thunderbolt 5 link (USB4 v2, PCIe 4.0 x4 at 16.0 GT/s, OWC Aura Ultra IV 4TB). The machine ran macOS 27.0.1, MLX 0.32.5, and MLX-LM 0.32.2. All 21 Qwen source shards reported the same revision. Together they held 106,275,548,677 bytes. [Hardware and source hashes](../benchmarks/results/environment.json) [Pinned Qwen3.8-Flash-Next checkpoint](https://huggingface.co/d9beuD/Qwen3.8-Flash-Next-oQ4e-mtp/tree/0b047d1542f6778de69baa70c9663c9c99838832)

## Generation

Each command started a fresh process, used the same 29-token coding prompt, and generated 48 tokens with greedy decoding. The expert budget was 8 GiB. Thinking and drafting were off. The process used the original checkpoint for prompt processing.

The comparison covered all six orders of stock, compact, and full. Each layout ran six times. The table reports the median for each layout. The operating system managed its file cache throughout. These runs measure short, repeated requests on this machine. A separate pilot used eight runs and produced the same output in every run. [Three-layout measurements](../benchmarks/results/decode-layouts.json) · [Pilot measurements](../benchmarks/results/decode-pilot.json)

| Layout | Added GiB | Tokens/s | Read calls | Requested GB | Process disk GB during decode | Whole command | Peak MLX GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0.00 | 8.63 | 49,887 | 15.45 | 15.16 | 10.04 s | 12.73 |
| Compact | 7.03 | 9.83 | 22,255 | 15.50 | 14.65 | 9.46 s | 12.73 |
| Full | 63.28 | 9.78 | 5,619 | 15.52 | 15.55 | 9.42 s | 12.73 |

Each group of three included all layouts. Compact beat stock in 6 of six groups. Full beat stock in 6 of six groups. The compact pack used one ninth of the full pack’s extra disk space. Their throughput ranges overlapped across the six groups.

Read calls count the reader’s requests to the operating system during decode. Requested bytes include any gaps within a combined read. The macOS process counter measures disk traffic attributed to the process. It can include files outside the checkpoint. Peak MLX allocations exclude other process memory. The generation timer includes the first token in its numerator although prompt processing already selected it.

### Cold file cache (`--evict-file-cache`)

On macOS, a read with `F_NOCACHE` still hits the file cache when another read left the page resident. To isolate SSD reads from cross-run cache warmth, `benchmarks/compare_pack.py --evict-file-cache` drops all 21 shards and both packs with `msync(MS_INVALIDATE)` before every run. It verifies 0.00 GB resident with `mincore`. Each run also records synchronous decode read wait (`decode_fetch_seconds`) and pool hits and misses.

This second 18-run test repeated all six permutations on the same Mac and prompt. It used a version 3 compact pack and the existing version 1 full pack. Every run started with 0.00 GB cached and produced the same 48 token IDs and text. [Cold-cache three-layout measurements](../benchmarks/results/decode-layouts-cold.json)

| Layout | Added GiB | Tokens/s | Read wait | Effective TB5 rate | Read calls | Requested GB | Process disk GB during decode | Whole command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0.00 | 7.46 | 3.91 s | 3.94 GB/s | 49,833 | 15.43 | 15.46 | 13.29 s |
| Compact | 7.03 | 8.20 | 3.22 s | 4.81 GB/s | 22,247 | 15.50 | 15.04 | 12.50 s |
| Full | 63.28 | 8.11 | 3.39 s | 4.58 GB/s | 5,614 | 15.49 | 15.53 | 13.57 s |

Compact cut read wait by 17.7% (3.06–3.31 s vs 3.79–3.99 s for stock). It beat stock in 6 of 6 groups on read wait and 5 of 6 on tokens/s. Full cut read wait by 13.5% (3.27–3.48 s) and beat stock in 6 of 6 groups on both metrics. Compact beat full on read wait in 6 of 6 groups. On decode speed, compact and full tied (8.20 vs 8.11 tok/s, 3 of 6 groups each).

All 18 runs stayed in the medians. Two runs saw swap spikes: group 1 stock (+8.0 GiB swap, 26.75 s wall) and group 2 compact (+2.8 GiB swap). Group 2 was the only block where compact trailed stock on decode speed, though it still cut read wait (3.31 vs 3.81 s). Excluding the prefill-selected first token (`(n - 1) / decode_seconds`) yields 7.31 (stock), 8.03 (compact), and 7.94 tok/s (full) with the same relative gains.

![Run-by-run consistency across all 6 cold-cache permutation groups](permutation-consistency.png)

Single-piece 800 KiB weight reads go straight into pool slot buffers with zero copy. Multi-piece spans in a full pack copy all 15.5 GB through per-thread scratch. Compact keeps weight reads zero-copy and shares shard pages warmed during prefill. It coalesces only the six small 50 KiB scale and bias rows into one 300 KiB read.

### Longer decode and a second model family (cold cache)

Two additional cold-cache tests checked whether the gain holds over longer responses and across a second MoE architecture with larger scale and bias rows. Both ran `n = 2` counterbalanced pairs (`stock, compact, compact, stock`, four runs total per model, single prompt) with `--evict-file-cache`. Every run started at 0.00 GB cached and matched every output token and text.

![Cold-cache read wait reduction and decode throughput gain across Qwen3.8 and DeepSeek-V4.1](cross-model-benchmark.png)

| Workload | Budget | Added GiB | Stock tok/s | Compact tok/s | Stock read wait | Compact read wait | Effective TB5 rate | Read calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 (99 GiB, 154 tok, 57 GB read) | 8 GiB | 7.03 | 6.23 | 7.20 (+15.6%) | 15.22 s | 11.95 s (-21.5%) | 3.74 → 4.78 GB/s | 183,706 → 82,104 |
| DeepSeek-V4.1 (319 GiB, 24 tok, 45 GB read) | 4 GiB | 31.64 | 1.89 | 2.17 (+14.7%) | 8.71 s | 7.81 s (-10.4%) | 5.16 → 5.76 GB/s | 30,791 → 13,794 |

On the 154-token Qwen3.8 answer (the prompt reached EOS at 154 visible tokens, 155 IDs), compact beat stock on every run with zero overlap. Whole-command wall time dropped 12.0% (32.00 to 28.15 seconds). Post-first-token medians (`(n - 1) / decode_seconds`) are 6.19 vs 7.15 tok/s (+15.6%). [Qwen 154-token cold measurements](../benchmarks/results/decode-qwen-154tok-cold.json)

The second test used the 319.18 GiB `DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp` checkpoint (53 shards: 9.91 GiB trunk, 114.75 GiB SSD Engram, 187.03 GiB SSD experts). Each scale or bias row is 360 KiB, 7.2 times larger than Qwen's 50 KiB. Building the 31.64 GiB version 3 compact pack took 21.00 seconds (versus 185.62 GiB for a full pack). Compact beat stock on every run on both decode speed (2.14–2.19 vs 1.73–2.05 tok/s) and read wait (7.79–7.83 vs 8.16–9.27 seconds). Post-first-token medians are 1.81 vs 2.08 tok/s (+14.7%). Peak MLX memory stayed flat at 16.07 GB across all four runs. The JSON receipt records `revision: null`; all 53 local shards matched Hugging Face commit `cc479345049765aef63d85601527686baed36ef1` by size and download ETag (without rehashing 319 GiB). [DeepSeek-V4.1 cold measurements](../benchmarks/results/decode-deepseek-cold.json)

### Unified RAM vs. Internal Apple SSD vs. Thunderbolt 5 SSD

A controlled 3-tier test ran `mlx-community/Qwen3-30B-A3B-4bit` (16.01 GiB, 48 layers, 128 experts, 4-bit affine) across unified RAM, the internal SSD (`AP0512Z`), and Thunderbolt 5. Each expert has three 768 KiB weight rows and six 48 KiB scale and bias rows (288 KiB compact). Every SSD run used `--budget-gib 2` (~13% of experts resident) and evicted shards and packs before starting (`0.00 GB` via `mincore`). Drives ran interleaved across 12 cold runs. The unified RAM row reports four warm steady-state runs after one warmup, avoiding cold Metal JIT and GPU clock ramp. Fresh-process cold resident runs (36.7 tok/s median) remain in the JSON receipt. The JSON receipt does not pin a Hugging Face revision hash for `Qwen3-30B-A3B-4bit`. Post-first-token medians are 6.06 (TB5 compact), 5.33 (TB5 stock), 5.04 (internal compact), and 4.49 tok/s (internal stock). The 1.69 GiB version 3 compact pack built in 1.37 seconds on Thunderbolt 5 and opened after `shutil.copytree` onto the internal SSD volume. All runs across all three tiers produced identical 128-token outputs. [Three-tier measurements](../benchmarks/results/tier-compare-qwen30b-cold.json)

![Unified RAM vs Internal Apple SSD vs Thunderbolt 5 SSD on one M4 Max](storage-tiers-benchmark.png)

| Tier & layout (128 tokens) | Peak MLX | Decode speed | Cold read wait | Effective SSD rate | Read calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unified RAM (`streamlx all_held`, warm) | 17.2 GB | 108.1 tok/s | 0.00 s | — | 0 |
| Unified RAM (stock `mlx-lm`, warm) | 17.3 GB | 104.1 tok/s | 0.00 s | — | 0 |
| External TB5 SSD · compact v3 | 3.36 GB | 6.10 tok/s | 10.06 s | 5.60 GB/s | 82,752 |
| External TB5 SSD · stock | 3.36 GB | 5.38 tok/s | 12.83 s | 4.38 GB/s | 185,185 |
| Internal Apple SSD (500 GB) · compact v3 | 3.36 GB | 5.08 tok/s | 13.78 s | 4.07 GB/s | 82,390 |
| Internal Apple SSD (500 GB) · stock | 3.36 GB | 4.52 tok/s | 17.14 s | 3.21 GB/s | 181,363 |

A 6-thread cold `F_NOCACHE` `preadv` sweep (50 KiB to 4 MiB, 4 KiB-aligned offsets) confirmed why Thunderbolt 5 beat the internal SSD. It swept a 2 GiB span on the internal SSD and a 63.28 GiB span on TB5. At 50 KiB, the internal SSD dropped to 1.18 GB/s while TB5 held 1.59 GB/s (+35%), despite the 31x wider span. At 300 KiB, they jumped to 5.37 and 5.83 GB/s. Both plateaued near 6.3 GB/s from 1 to 4 MiB. [Block-size sweep measurements](../benchmarks/results/ssd-block-sweep.json)

## Served coding requests

Each server loaded the same model with a 24 GiB MLX limit and its native draft head. Each request used greedy decoding and disabled thinking. The two coding prompts had 1,921 and 2,002 tokens. Each response had 128 generated tokens and zero cached prompt tokens.

![Served 2,000-token coding requests and matched-hardware oMLX comparison](served-and-omlx.png)

| Prompt | Run order | Stock response time | Full response time | Stock decode | Full decode |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,921 tokens | Stock first | 26.96 s | 22.65 s | 10.7 tok/s | 12.3 tok/s |
| 1,921 tokens | Full first | 24.01 s | 22.85 s | 11.0 tok/s | 12.5 tok/s |
| 2,002 tokens | Stock first | 21.00 s | 19.39 s | 13.1 tok/s | 15.2 tok/s |
| 2,002 tokens | Full first | 21.21 s | 19.45 s | 13.3 tok/s | 15.3 tok/s |

All four full-pack responses finished sooner and matched the stock response text. Time to first visible text varied with run order. In the reversed 1,921-token case it was 12.41 seconds for stock and 12.60 for full. The tables report observed runs. [Stock-first results](../benchmarks/results/chat-stock-first.json) · [Full-first results](../benchmarks/results/chat-packed-first.json)

The compact pack also returned both stock answers byte for byte. The requests took 22.38 and 19.16 seconds. Each compact observation comes from one run per prompt. [Compact results](../benchmarks/results/chat-compact.json)

## Repeat the comparisons

Create both packs from the same local checkpoint. Choose new directories with enough free space. The shell variables below stand for your local paths.

```sh
mlxpack pack "$model" --layout compact --output "$compact"
mlxpack pack "$model" --layout full --output "$full"
python benchmarks/compare_pack.py "$model" "$full" --compact "$compact" --out bench-runs/layouts
python benchmarks/compare_pack.py "$model" "$full" --compact "$compact" --evict-file-cache --out bench-runs/layouts-cold
python benchmarks/compare_pack.py "$model" "$compact" --tokens 256 --evict-file-cache --out bench-runs/qwen-long-cold
python benchmarks/compare_pack.py "$deepseek_model" "$deepseek_compact" --budget-gib 4 --tokens 24 --evict-file-cache --out bench-runs/deepseek-cold
```

For the served comparison, check out upstream commit `4d5b997a1a45057ee24b725ef5474c2329779575`. Pass that checkout to the runner.

```sh
python benchmarks/compare_chat.py "$model" "$full" --stock-source "$upstream" --out bench-runs/stock-first
python benchmarks/compare_chat.py "$model" "$full" --stock-source "$upstream" --order packed-first --out bench-runs/full-first
```

The full pack took 41.39 seconds to build. The compact pack took 4.91 seconds. Both payloads passed a separate SHA-256 readback. Independent source checks compared bytes from the first, middle, and last experts in all 48 layers. [Full-pack checks](../benchmarks/results/full-pack-verification.json) · [Compact-pack checks](../benchmarks/results/compact-pack-verification.json)

## oMLX on the same Mac

The compact fork and oMLX 0.8.5rc2 each served the same request four times. They used the same Qwen shards and external SSD. Each held 64 of 512 experts in each of the 48 layers, or 8,493,465,600 expert bytes. Both used MLX 0.32.5 with their own MLX-LM versions. [Official oMLX release](https://github.com/jundot/omlx/releases/tag/v0.8.5rc2)

| Median across four fresh servers | Compact | oMLX |
| --- | ---: | ---: |
| Request to last event | 7.81 s | 8.57 s |
| Request to first visible text | 3.10 s | 3.77 s |
| Server-reported decode | 10.27 tok/s | 9.68 tok/s |

The shared HTTP client started its clock after each server loaded the model. Every request had 29 input tokens, 48 output tokens, and zero cached tokens. Both servers used greedy decoding with thinking and drafting off. The run order was oMLX, oMLX, compact, compact, compact, oMLX, compact, oMLX.

Compact finished the request 8.8% sooner by median. The outputs matched within each engine and differed between engines. The model can select different experts when it generates different text. Server decode clocks also use engine-specific timing. The wall-clock row measures the user-visible result for this prompt. [Per-run times, configuration, text and hashes](../benchmarks/results/omlx-http.json)

To repeat one pair, start from this checkout. Set `omlx_cli` to the executable from the official release. Use a new output directory for each run.

```sh
python benchmarks/http/benchmark_omlx.py --cli "$omlx_cli" --model "$model" --label omlx-1 --out bench-runs/http-omlx-1
python benchmarks/http/benchmark_release.py --source . --model "$model" --pack "$compact" --label compact-1 --out bench-runs/http-compact-1
```

## Verification

The suite has 156 tests (including 28 pack and CLI tests, 9 macOS file-cache benchmark tests, and 1 generation report test). On macOS CI, all non-Inkling tests pass and 16 skip when Inkling variants are absent from MLX-LM. On the 99 GiB Qwen checkpoint, a version 3 compact pack built in 6.88 seconds and passed SHA-256 verification in 3.51 seconds. That pack opened after `chmod` and after `shutil.copytree` to a new inode. An offline HTTP smoke test also served the same eight tokens through stock, compact, and full layouts.
