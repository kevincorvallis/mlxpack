# Running 99 GiB and 319 GiB MoE models on a 36 GiB Mac over Thunderbolt 5

Apple's unified memory pricing creates an obvious question if you buy a base Mac Studio. Mine has 36 GiB of RAM and a 512 GB internal SSD. Upgrading to 128 GiB or 512 GiB of RAM costs thousands of dollars. A 4 TB Thunderbolt 5 external SSD (OWC Envoy Ultra, 80 Gb/s USB4 v2, PCIe 4.0 x4) costs a few hundred dollars. It holds several giant checkpoints at once.

Can you actually run models 3x to 9x larger than your RAM by streaming them off a Thunderbolt 5 SSD?

The short answer is yes, for sparse Mixture-of-Experts (MoE) models, up to a clear Thunderbolt 5 bandwidth wall. On a 36 GiB M4 Max over Thunderbolt 5:

- A **99 GiB `Qwen3.8-Flash-Next`** checkpoint (2.7x RAM) runs in **13.0 GB peak MLX memory** at **8.20 tok/s** cold (9.83 tok/s OS cache). Served with native drafting, it hits 12.3 to 15.3 tok/s, fast enough for everyday local coding.
- A **319 GiB `DeepSeek-V4.1-Flash`** checkpoint (8.9x RAM) runs in **16.1 GB peak MLX memory** at **2.17 tok/s** cold. That checkpoint is too large to even fit on the internal 500 GB SSD.

While measuring that setup, I ran into a storage surprise. Even on an 80 Gb/s Thunderbolt 5 SSD, stock safetensors left roughly 20% of SSD throughput on the table because of scattered 50 KiB reads. Packing all 63.28 GiB of Qwen experts into contiguous chunks helped. Packing only the **7.03 GiB** of quantization scales and biases was faster than the 63.28 GiB full pack, even on a verified cold file cache.

![Streaming a 99 GiB MoE model on a 36 GiB Mac over Thunderbolt 5: cold read-wait breakdown, decode speed, and extra SSD space](layout-benchmark.png)

## Why sparse MoEs work over Thunderbolt 5 (and the bandwidth math)

Dense models read every weight on every token. Streaming a 100 GB dense model off a 6 GB/s SSD stalls around 0.06 tok/s. Sparse MoE models only route each token through a small subset of experts. Most of the model stays cold on disk while the shared trunk, attention layers, and a small pool of hot experts live in unified memory.

Ian Hubbard's [Streamlx](https://github.com/srcterm/streamlx) handles the core streaming engine: preallocated expert pools, router-rank eviction, coalesced `preadv`, and pipelined draft decoding. I built [Streamlx Pack](https://github.com/kevincorvallis/streamlx-pack) on upstream commit `4d5b997` as a standalone benchmark fork while upstream lands its P1 and P3 refactors ([PR #23](https://github.com/srcterm/streamlx/pull/23), [PR #24](https://github.com/srcterm/streamlx/pull/24)). The core runtime patch is about 35 lines across `reader.py`, `pool.py`, and `cli.py`, plus a standalone `expert_pack.py`. Weights, routers, and MLX kernels stay untouched, so every layout produces bit-exact tokens.

Two numbers govern whether a model feels interactive over Thunderbolt 5: **bytes missed per token** and **sustained SSD read throughput**.

| Model | Checkpoint size | Peak MLX RAM | Cold SSD read / token | Effective TB5 read rate | Cold decode speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next (48 tok, 8 GiB pool) | 99 GiB (2.7x RAM) | 13.0 GB | 323 MB/tok | 4.81 GB/s (compact) | 8.20 tok/s (12 to 15 served) |
| Qwen3.8-Flash-Next (154 tok, 8 GiB pool) | 99 GiB (2.7x RAM) | 13.0 GB | 371 MB/tok | 4.78 GB/s (compact) | 7.20 tok/s |
| DeepSeek-V4.1-Flash (24 tok, 4 GiB pool) | 319 GiB (8.9x RAM) | 16.1 GB | 1,873 MB/tok | 5.76 GB/s (compact) | 2.17 tok/s |

The math explains both outcomes immediately. On Qwen3.8, each token misses about 117 to 134 experts (323 to 371 MB). At 4.8 GB/s over Thunderbolt 5, SSD read wait is only 67 to 77 ms per token. On 319 GiB DeepSeek-V4.1, each token misses about 144 much larger experts (1.87 GB per token). Even at **5.76 GB/s** over 80 Gb/s Thunderbolt 5, raw I/O alone takes 325 ms per token. That sets a ~3 tok/s ceiling before GPU compute.

## The storage twist: why 7 GiB beats 63 GiB on Thunderbolt 5

`Qwen3.8-Flash-Next-oQ4e-mtp` uses 4-bit affine quantization (group size 64) with 512 experts across 48 layers. A checkpoint splits each expert's three projections (`gate_proj`, `up_proj`, `down_proj`) into nine separate tensors across 21 shards:

| Part | Rows per expert | Bytes per row | 16 KiB Apple Silicon pages | Share of expert bytes |
| --- | ---: | ---: | ---: | ---: |
| `weight` | 3 | 819,200 (800 KiB) | 50.00 (exact) | 88.9% |
| `scales` | 3 | 51,200 (50 KiB) | 3.125 (unaligned) | 5.6% |
| `biases` | 3 | 51,200 (50 KiB) | 3.125 (unaligned) | 5.6% |

Every cache miss pulls 2.64 MiB off disk. Stock Streamlx issues nine reads per miss (49,833 reads for 48 tokens), holding the Thunderbolt 5 SSD to **3.94 GB/s**. A **full pack** (63.28 GiB) copies all nine rows into one 2.64 MiB read (5,614 reads). A **compact pack** (7.03 GiB) packs only the six 50 KiB scale and bias rows into one 300 KiB read (22,247 reads). It leaves the 800 KiB weight rows in the original shards.

To prevent OS page-cache warmth from skewing the runs, `benchmarks/compare_pack.py --evict-file-cache` runs `msync(MS_INVALIDATE)` across all 21 shards and both packs before every run. It verifies 0.00 GB resident with `mincore`. Every run also logs `decode_fetch_seconds` (synchronous SSD read wait) and checks exact token equality.

Across all six permutations of `(stock, compact, full)` (18 cold runs, 0.00 GB cached at start, exact token match across all 18):

| Layout | Extra disk | Cold decode | Cold read wait | Effective TB5 rate | Read calls | Decode disk read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 7.46 tok/s | 3.91 s (3.79 to 3.99 s) | 3.94 GB/s | 49,833 | 15.46 GB |
| Compact | 7.03 GiB | 8.20 tok/s (+9.9%) | 3.22 s (3.06 to 3.31 s, -17.7%) | 4.81 GB/s | 22,247 | 15.04 GB |
| Full | 63.28 GiB | 8.11 tok/s (+8.7%) | 3.39 s (3.27 to 3.48 s, -13.5%) | 4.58 GB/s | 5,614 | 15.53 GB |

Compact beat both stock and full on cold read wait in 6 of 6 permutation groups, with zero range overlap against stock. Three mechanisms explain why.

**Zero-copy weights vs scratch copy-out.** On macOS, `F_NOCACHE` serializes multi-iovec `preadv` as one device read per iovec. Streamlx avoids that by reading single-piece spans straight into MLX pool slot memory with zero copy. Multi-piece spans read into a per-thread scratch buffer and copy each piece out (`x[:] = buf[...]`). A full pack forces all 15.5 GB through that scratch copy. Compact keeps all 13.8 GB of 800 KiB weight reads zero-copy and copies only the 1.7 GB of scales and biases.

**Small-read latency vs Thunderbolt 5 bandwidth.** Over PCIe 4.0 x4 on Thunderbolt 5, 800 KiB reads already saturate bandwidth and align cleanly to 16 KiB pages. The six scattered 50 KiB scale and bias reads per expert are latency-bound and cross 4 KiB and 16 KiB boundaries. Compact removes the small-read bottleneck without duplicating 89% of the model.

**Shared shard overlap with prefill.** Prompt prefill streams sequentially from the original shards (`prefer_pack=False`). Keeping weights in the shards lets compact reuse pages warmed during loading and prefill. Independent macOS `proc_pid_rusage` v2 counters measured 15.04 GB of decode disk traffic for compact vs 15.53 GB for full.

## Longer decode and 319 GiB DeepSeek-V4.1 (cold cache)

One 48-token prompt on one model is easy to overfit. I ran two harder cold-cache benchmarks with the same `msync(MS_INVALIDATE)` and `mincore` eviction checks:

![Thunderbolt 5 streaming from 99 GiB to 319 GiB on a 36 GiB Mac: cold read-wait reduction and decode speed gain](cross-model-benchmark.png)

**Full 154-token Python answer on Qwen3.8 (57 GB cold SSD traffic per run).** Letting the coding prompt run to EOS (154 tokens, four runs in `stock, compact, compact, stock` order) made the gain bigger because read wait dominates longer responses. Compact lifted effective Thunderbolt 5 throughput from **3.74 to 4.78 GB/s** (+28%) and cut read wait by **21.5%** (15.22 to 11.95 seconds, zero overlap). Decode speed rose **+15.6%** (6.23 to 7.20 tok/s). End-to-end wall time dropped **12.0%** (32.00 to 28.15 seconds).

**319 GiB DeepSeek-V4.1-Flash on the same 36 GiB Mac (45 GB cold SSD traffic per run).** `DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp` splits into a 9.91 GiB resident trunk, 114.75 GiB of SSD Engram tables, and 187.03 GiB of 2.5-bit SSD experts. Each expert is 11.95 MiB. Its weight rows are 2.8 to 4.2 MiB, and each scale or bias row is **360 KiB** (7.2x larger than Qwen's 50 KiB). A full pack would cost 185.62 GiB and exceed Streamlx's 4 MiB merge cap. A compact pack cost **31.64 GiB** and built in **21.0 seconds**.

360 KiB rows already push Thunderbolt 5 harder than Qwen's 50 KiB rows (5.16 GB/s stock). As expected, the read-wait drop was smaller at **-10.4%** (8.71 to 7.81 seconds at a 4 GiB expert budget). Compact pushed sustained random expert reads to **5.76 GB/s** and beat stock on every run with zero overlap. Cold decode speed rose **+14.7%** (1.89 to 2.17 tok/s).

## Portable manifests and honest limits

Earlier pack versions checked each file's device, inode, and change time, which broke if you moved a pack between drives or changed permissions. Version 3 manifests store file size, modification time, and a SHA-256 hash of 16 evenly spaced 64 KiB blocks (whole file when smaller). Cold startup fingerprinting across 21 Qwen shards (106 GB) takes 61 ms, and packs now survive `chmod`, `cp -p`, and `rsync -a`.

Where this setup works and where it stops:

- **Great fit (80 to 150 GiB MoEs on 36 GiB RAM + TB5):** Interactive 8 to 15 tok/s coding without paying for 128 GiB+ RAM.
- **Bandwidth-bound (300 GiB+ MoEs on TB5):** Runs in 16 GB peak MLX memory. At 1.87 GB/token, it hits the 5.8 GB/s TB5 ceiling near 2 to 3 tok/s.
- **Hardware and format caveats:** All runs used one 36 GiB M4 Max and an 80 Gb/s OWC Envoy Ultra (PCIe 4.0 x4). Slower drives could favor full packing, and unquantized float experts have no 2D scales or biases for compact mode. Cold CLI runs used `--draft-head none` to isolate SSD reads. Served runs with native drafting are in [docs/benchmarks.md](benchmarks.md).

All scripts, raw per-run JSON receipts, and the 130-test suite are in the repo if you want to measure your own Mac and SSD.
