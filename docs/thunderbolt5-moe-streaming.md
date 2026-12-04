# Running 99 GiB and 319 GiB MoE models on a 36 GiB Mac over Thunderbolt 5

Apple's unified memory pricing creates a practical question if you buy a base Mac Studio. Mine has 36 GiB of RAM and a 500 GB internal SSD. Upgrading to 128 GiB or 512 GiB of RAM costs thousands of dollars. A 4 TB Thunderbolt 5 SSD (OWC Envoy Ultra, 80 Gb/s USB4 v2, PCIe 4.0 x4) costs $1,149 to $1,379. It holds several giant checkpoints at once.

Can you run models 3x to 9x larger than your RAM by streaming them off a Thunderbolt 5 SSD? And how does that compare to Apple's internal SSD, unified memory, and tokens per second per dollar?

Here is the honest summary from measuring three MoE models (16 GiB, 99 GiB, and 319 GiB) on one 36 GiB M4 Max Mac Studio:

- **99 GiB `Qwen3.8-Flash-Next` (2.7x RAM)** runs in **13.0 GB peak MLX memory** at **8.20 tok/s** cold (9.83 tok/s OS cache). Served with native drafting, it reaches 12.3 to 15.3 tok/s, usable for daily coding.
- **319 GiB `DeepSeek-V4.1-Flash` (8.9x RAM)** runs in **16.1 GB peak MLX memory** at **2.17 tok/s** cold. It will not even fit on the 500 GB internal SSD.
- **Unified RAM is still much faster.** On a 16 GiB MoE (`Qwen3-30B-A3B-4bit`) on this same M4 Max, warm unified RAM hit **108.1 tok/s** vs **6.10 tok/s** streaming off Thunderbolt 5 (17.7x).
- **External Thunderbolt 5 beat the 500 GB internal Apple SSD by +19% to +20%.** On the same model and 2 GiB pool, TB5 hit 6.10 vs 5.08 tok/s compact (5.38 vs 4.52 stock).
- **Compact packing matched full packing at 1/9th the disk space.** Packing **7.03 GiB** of scales and biases beat the **63.28 GiB** full pack on cold read wait (6/6 groups, 3.22 vs 3.39 s). It tied full packing on decode speed (8.20 vs 8.11 tok/s, 3/6 groups), with 0.00 GB cached via `mincore`.

![Streaming a 99 GiB MoE model on a 36 GiB Mac over Thunderbolt 5: cold read-wait breakdown, decode speed, and extra SSD space](layout-benchmark.png)

## Why sparse MoEs work over Thunderbolt 5 (and the bandwidth math)

Dense models read every weight on every token. Streaming a 100 GB dense model off a 6 GB/s SSD stalls around 0.06 tok/s. Sparse MoE models only route each token through a small subset of experts. Most of the model stays cold on disk while the shared trunk, attention layers, and a small pool of hot experts live in unified memory.

Ian Hubbard's MIT-licensed [Streamlx](https://github.com/srcterm/streamlx) provides the core streaming engine: preallocated expert pools, router-rank eviction, coalesced `preadv`, and pipelined draft decoding. [mlxpack](https://github.com/kevincorvallis/mlxpack) now tracks upstream commit `49aa03b` (including [PR #23](https://github.com/srcterm/streamlx/pull/23), [PR #24](https://github.com/srcterm/streamlx/pull/24), and [PR #25](https://github.com/srcterm/streamlx/pull/25)). The recorded cold-cache receipts in `benchmarks/results/` ran on upstream baseline `4d5b997`. The runtime patch is about 35 lines across `reader.py`, `pool.py`, and `cli.py`, plus a standalone `expert_pack.py`. Weights, routers, and MLX kernels stay untouched, so every layout produces bit-exact tokens.

Two numbers govern whether a model feels interactive over Thunderbolt 5: **bytes missed per token** and **sustained SSD read throughput**.

| Model | Checkpoint size | Peak MLX RAM | Cold SSD read / token | Effective TB5 read rate | Cold decode speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next (48 tok, 8 GiB pool) | 99 GiB (2.7x RAM) | 13.0 GB | 323 MB/tok | 4.81 GB/s (compact) | 8.20 tok/s (12 to 15 served) |
| Qwen3.8-Flash-Next (154 tok, 8 GiB pool) | 99 GiB (2.7x RAM) | 13.0 GB | 371 MB/tok | 4.78 GB/s (compact) | 7.20 tok/s |
| DeepSeek-V4.1-Flash (24 tok, 4 GiB pool) | 319 GiB (8.9x RAM) | 16.1 GB | 1,873 MB/tok | 5.76 GB/s (compact) | 2.17 tok/s |

The math explains both outcomes immediately. On Qwen3.8, each token misses about 117 to 134 experts (323 to 371 MB). At 4.8 GB/s over Thunderbolt 5, SSD read wait is 67 to 77 ms per token. On 319 GiB DeepSeek-V4.1, each token misses about 144 much larger experts (1.87 GB per token). Even at **5.76 GB/s** over 80 Gb/s Thunderbolt 5, raw I/O alone takes 325 ms per token. That sets a ~3 tok/s ceiling before GPU compute.

## Unified RAM vs. Internal Apple SSD vs. Thunderbolt 5 SSD

A 99 GiB or 319 GiB model cannot fit in 36 GiB RAM or on the 500 GB internal SSD (57 GiB free). To measure all three tiers apples to apples on one M4 Max, I tested `mlx-community/Qwen3-30B-A3B-4bit` (16.01 GiB, 48 layers, 128 experts, 4-bit affine). It ran across unified RAM, the internal Apple SSD (`AP0512Z`), and the Thunderbolt 5 SSD (`OWC Envoy Ultra`).

For SSD streaming, I set `--budget-gib 2` (~13% of experts resident, matching Qwen3.8's ~13% ratio at 8 GiB). Every SSD run evicted shards and packs before starting (`0.00 GB` via `mincore`). Every run across all three tiers produced the exact same 128 token IDs and output text.

![Unified RAM vs Internal Apple SSD vs Thunderbolt 5 SSD on one M4 Max, plus raw cold F_NOCACHE preadv sweep](storage-tiers-benchmark.png)

| Tier & layout (Qwen3-30B-A3B-4bit, 128 tok) | Peak MLX RAM | Decode speed | Cold read wait | Effective SSD rate | Read calls | vs Unified RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unified RAM (`streamlx all_held`, warm) | 17.2 GB | 108.1 tok/s | 0.00 s | — | 0 | 1.0x |
| Unified RAM (stock `mlx-lm`, warm) | 17.3 GB | 104.1 tok/s | 0.00 s | — | 0 | 1.0x |
| External TB5 SSD · compact v3 (2 GiB pool) | 3.36 GB | 6.10 tok/s | 10.06 s | 5.60 GB/s | 82,752 | 17.7x slower |
| External TB5 SSD · stock (2 GiB pool) | 3.36 GB | 5.38 tok/s | 12.83 s | 4.38 GB/s | 185,185 | 20.1x slower |
| Internal Apple SSD · compact v3 (2 GiB pool) | 3.36 GB | 5.08 tok/s | 13.78 s | 4.07 GB/s | 82,390 | 21.3x slower |
| Internal Apple SSD · stock (2 GiB pool) | 3.36 GB | 4.52 tok/s | 17.14 s | 3.21 GB/s | 181,363 | 23.9x slower |

Two things stand out. First, SSD streaming does not compete with unified RAM on speed (108.1 vs 6.10 tok/s). That gap reflects 410 GB/s RAM vs 5.6 GB/s over SSD, along with per-layer syncs on the host. The unified RAM row uses four warm steady-state runs after one warmup to skip cold Metal JIT and GPU clock ramp. Fresh-process cold resident runs (36.7 tok/s median) remain in `tier-compare-qwen30b-cold.json`. Second, the external 4 TB Thunderbolt 5 SSD beat the 500 GB internal Apple SSD by **+19% to +20%** on both layouts.

A raw 6-thread cold `F_NOCACHE` `preadv` sweep across 50 KiB to 4 MiB explains why. The sweep read a 2 GiB span on the internal SSD and a 63.28 GiB span on the TB5 SSD. Right-panel markers show Qwen3.8 row sizes (50, 300, and 800 KiB); Qwen3-30B sits right beside them at 48, 288, and 768 KiB. Both drives fall off a 4x to 5x cliff at 50 KiB. The TB5 drive beat the internal SSD by **+35%** at 50 to 128 KiB (1.59 vs 1.18 GB/s), despite a 31x wider span. Both plateau near 6.3 GB/s at 2 to 4 MiB. Compact packing boosted both drives by +12% to +13%. The same v3 compact pack copied from TB5 onto the internal SSD opened with zero rebuild.

## The storage twist: why 7 GiB beats 63 GiB on read wait and disk space

`Qwen3.8-Flash-Next-oQ4e-mtp` uses 4-bit affine quantization (group size 64) with 512 experts across 48 layers. A checkpoint splits each expert's three projections (`gate_proj`, `up_proj`, `down_proj`) into nine separate tensors across 21 shards:

| Part | Rows per expert | Bytes per row | 16 KiB Apple Silicon pages | Share of expert bytes |
| --- | ---: | ---: | ---: | ---: |
| `weight` | 3 | 819,200 (800 KiB) | 50.00 (exact) | 88.9% |
| `scales` | 3 | 51,200 (50 KiB) | 3.125 (unaligned) | 5.6% |
| `biases` | 3 | 51,200 (50 KiB) | 3.125 (unaligned) | 5.6% |

Every cache miss pulls 2.64 MiB off disk. Stock Streamlx issues nine reads per miss (49,833 reads for 48 tokens), holding the Thunderbolt 5 SSD to **3.94 GB/s**. A **full pack** (63.28 GiB) copies all nine rows into one 2.64 MiB read (5,614 reads). A **compact pack** (7.03 GiB) packs only the six 50 KiB scale and bias rows into one 300 KiB read (22,247 reads). It leaves the 800 KiB weight rows in the original shards.

Across all six permutations of `(stock, compact, full)` (18 cold runs, 0.00 GB cached at start via `msync(MS_INVALIDATE)` and `mincore`, exact token match across all 18):

| Layout | Extra disk | Cold decode | Cold read wait | Effective TB5 rate | Read calls | Decode disk read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 7.46 tok/s | 3.91 s (3.79 to 3.99 s) | 3.94 GB/s | 49,833 | 15.46 GB |
| Compact | 7.03 GiB | 8.20 tok/s (+9.9%) | 3.22 s (3.06 to 3.31 s, -17.7%) | 4.81 GB/s | 22,247 | 15.04 GB |
| Full | 63.28 GiB | 8.11 tok/s (+8.7%) | 3.39 s (3.27 to 3.48 s, -13.5%) | 4.58 GB/s | 5,614 | 15.53 GB |

Compact beat both stock and full on cold read wait in 6 of 6 permutation groups, with zero range overlap against stock. On decode speed, compact beat stock in 5 of 6 groups and tied full (8.20 vs 8.11 tok/s, 3 of 6 groups). It did that with 1/9th the disk space and 6x less build time. Three mechanisms explain why.

![How compact packing removes the 50 KiB SSD cliff while keeping weights zero-copy](packing-architecture.png)

![Run-by-run consistency across all 6 cold-cache permutation groups](permutation-consistency.png)

**Zero-copy weights vs scratch copy-out.** On macOS, `F_NOCACHE` serializes multi-iovec `preadv` as one device read per iovec. Streamlx avoids that by reading single-piece spans straight into MLX pool slot memory with zero copy. Multi-piece spans read into a per-thread scratch buffer and copy each piece out (`x[:] = buf[...]`). A full pack forces all 15.5 GB through that scratch copy. Compact keeps all 13.8 GB of 800 KiB weight reads zero-copy and copies only the 1.7 GB of scales and biases.

**Small-read latency vs Thunderbolt 5 bandwidth.** As the block-size sweep above shows, 800 KiB reads already hit 6.24 GB/s on Thunderbolt 5 and align cleanly to 16 KiB pages. The six scattered 50 KiB scale and bias reads per expert sit at the bottom of the 1.59 GB/s cliff. Compact removes the small-read penalty without duplicating 89% of the model.

**Shared shard overlap with prefill.** Prompt prefill streams sequentially from the original shards (`prefer_pack=False`). Keeping weights in the shards lets compact reuse pages warmed during loading and prefill. Independent macOS `proc_pid_rusage` v2 counters measured 15.04 GB of decode disk traffic for compact vs 15.53 GB for full.

## Longer decode and 319 GiB DeepSeek-V4.1 (cold cache)

To check longer generation and a second architecture with larger scale and bias rows, I ran two more cold-cache tests with the same eviction checks:

![Thunderbolt 5 streaming from 99 GiB to 319 GiB on a 36 GiB Mac: cold read-wait reduction and decode speed gain](cross-model-benchmark.png)

**Full 154-token Python answer on Qwen3.8 (57 GB cold SSD traffic per run).** Letting the coding prompt run to EOS (154 tokens, four runs in `stock, compact, compact, stock` order) made the gain bigger because read wait dominates longer responses. Compact lifted effective Thunderbolt 5 throughput from **3.74 to 4.78 GB/s** (+28%) and cut read wait by **21.5%** (15.22 to 11.95 seconds, zero overlap). Decode speed rose **+15.6%** (6.23 to 7.20 tok/s). End-to-end wall time dropped **12.0%** (32.00 to 28.15 seconds).

**319 GiB DeepSeek-V4.1-Flash on the same 36 GiB Mac (45 GB cold SSD traffic per run).** `DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp` splits into a 9.91 GiB resident trunk, 114.75 GiB of SSD Engram tables, and 187.03 GiB of 2.5-bit SSD experts. Each expert is 11.95 MiB. Its weight rows are 2.8 to 4.2 MiB, and each scale or bias row is **360 KiB** (7.2x larger than Qwen's 50 KiB). A full pack would cost 185.62 GiB and exceed Streamlx's 4 MiB merge cap. A compact pack cost **31.64 GiB** and built in **21.0 seconds**.

360 KiB rows already sit near the top of the block-size curve (6.10 GB/s raw, 5.16 GB/s stock in inference). As expected, the read-wait drop was smaller at **-10.4%** (8.71 to 7.81 seconds at a 4 GiB expert budget). Compact pushed sustained random expert reads to **5.76 GB/s** and beat stock on every run with zero overlap. Cold decode speed rose **+14.7%** (1.89 to 2.17 tok/s).

## Cost vs. inference performance (tok/s per $1,000)

Does streaming off a Thunderbolt 5 SSD beat buying unified RAM on price-performance? Using verified late-2026 US Apple Store and OWC prices alongside our runs and published community unified-RAM numbers, the answer splits by scenario:

![Hardware economics: Thunderbolt 5 SSD streaming vs. buying Apple unified RAM](cost-performance.png)

| Hardware configuration (US list, late 2026) | Approx. price | 99 GiB Qwen3.8 decode | Qwen tok/s per $1k | 319 GiB DeepSeek-V4.1 decode | DeepSeek tok/s per $1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36 GB Mac Studio (M4 Max launch / M5 Max) + 4 TB TB5 SSD | $3,148 to $3,648 | 8.2 tok/s cold *(12 to 15 served)* | 2.2 to 2.6 *(3.4 to 4.9 served)* | 2.17 tok/s cold *(measured)* | 0.59 to 0.69 |
| 128 GB Mac Studio (M5 Max, 1 TB SSD, Apple Store) | $5,399 | ~33 to 59 tok/s *(cited M4 Max plain; 71 to 83 MTP)* | ~6.1 to 10.9 *(13 to 15+ MTP)* | Cannot fit in RAM | — |
| 512 GB Mac Studio (M3 Ultra launch, discontinued Mar 2026) | $9,499 | Fits in RAM | — | 20.2 tok/s *(cited oMLX plain; 32 MTP)* | 2.13 |
| 512 GB Mac Studio (M5 Ultra, Apple Store, Oct 2026) | $22,299 | Fits in RAM | — | 49.6 tok/s *(cited oMLX plain)* | 2.22 |

*Apple US list: $1,999 M4 Max launch, $2,499 M5 Max base (36 GB / 512 GB), $5,399 M5 Max (128 GB / 1 TB). M5 Ultra 512 GB is $22,299. OWC direct: $1,149 for 4 TB Envoy Ultra ($699 for 2 TB). Unified-RAM rows are rough estimates from external MLX and oMLX community reports on other prompts and engines, not measurements from our harness.*

The takeaway is blunt:

- **Buying new for ~100 GiB daily coding:** Buy **128 GB unified RAM** ($5,099 to $5,399 on M5 Max). It delivers 4x to 6x higher speed and 3x to 5x better tok/s per dollar than 36 GB plus a TB5 SSD.
- **Already owning a 32 to 36 GB Mac:** You cannot upgrade soldered RAM. Adding a $699 to $1,149 Thunderbolt 5 SSD unlocks 99 to 319 GiB models today without replacing the computer.
- **Running 300+ GiB models or storing many checkpoints:** Fitting 319 GiB DeepSeek-V4.1 in RAM now requires a **$22,299** 512 GB M5 Ultra. The 96 to 512 GB upgrade alone costs $15,500. TB5 streaming is far slower (2.17 vs 49.6 tok/s), yet it avoids an $18,600+ hardware jump. Apple also charges +$1,800 to upgrade internal storage from 512 GB to 4 TB. The external 4 TB TB5 drive costs less and ran +19% to +20% faster than the base 500 GB internal SSD.

## Portable manifests and honest limits

Earlier pack versions checked each file's device, inode, and change time, which broke on copies across volumes or permission changes. Version 3 manifests store file size, modification time, and a SHA-256 hash of 16 evenly spaced 64 KiB blocks (whole file when smaller). Cold startup fingerprinting across 21 Qwen shards (106 GB) takes 61 ms, and packs survive `chmod`, `cp -p`, and `rsync -a` across drives.

A few limits to keep in mind:

- All local runs used one 36 GiB M4 Max Mac Studio, its 500 GB internal SSD (`AP0512Z`), and one 4 TB OWC Envoy Ultra. A 1 TB+ internal Apple SSD has more NAND channels and may close the gap with TB5.
- Both secondary cold-cache workloads (154-token Qwen3.8 and 24-token DeepSeek-V4.1) used `n = 2` counterbalanced pairs (four runs each, single prompt). Served compact chat used one run per prompt. Treat those percentages as small-sample measurements.
- `generate.py` reports `completion_tokens / decode_seconds`, which includes the prefill-selected first token. Excluding that token gives 7.31 → 8.03 tok/s (Qwen 48-tok), 6.19 → 7.15 (Qwen 154-tok), and 1.81 → 2.08 (DeepSeek 24-tok), keeping every relative gain identical.
- The `Qwen3.8-Flash-Next` receipts pin Hugging Face commit `0b047d1542f6778de69baa70c9663c9c99838832`. `DeepSeek-V4.1` and `Qwen3-30B` omit commit hashes in their original JSON receipts (DeepSeek's 53 local shards later matched `cc479345049765aef63d85601527686baed36ef1` by size and ETag).
- Compact packing needs quantized experts with separate 2D scale or bias tensors (affine, MXFP4, MXFP8, NVFP4). Unquantized float experts have nothing for compact mode to group.
- Cold CLI benchmarks used `--draft-head none` to isolate SSD reads cleanly. Served runs with Qwen's native draft head enabled are in [docs/benchmarks.md](benchmarks.md).

All scripts, raw per-run JSON receipts, and the 156-test suite are in the repo if you want to measure your own Mac and SSD.
