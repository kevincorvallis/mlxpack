# Packing only quantization scales and biases beats full expert packing on Apple Silicon

When I started running a 99 GiB Qwen3.8 MoE model off an external NVMe SSD on my 36 GiB Mac Studio, the fix looked obvious. A checkpoint stores each expert's weights, scales, and biases in nine separate tensors across 21 shards. Every cache miss triggers nine scattered reads. Packing all nine rows for each expert into one contiguous file should cut read calls nearly 9x and speed up decode.

It did speed things up, by 8.7% cold and 13.4% with an unmanaged OS cache, for 63.28 GiB of extra disk. The surprise was the second layout I built as a disk-saving compromise. Packing only the scales and biases took 7.03 GiB (one ninth the space) and left the weight matrices in the original shards. It beat the 63.28 GiB full pack on both throughput and SSD read wait.

That held even after I evicted every shard and pack from the macOS file cache before each run and verified 0.00 GB resident with `mincore`.

![Qwen3.8-Flash-Next 99 GiB cold-cache decode breakdown, speed, and extra disk across stock, compact, and full layouts](layout-benchmark.png)

## Why a fork of Streamlx

Ian Hubbard's [Streamlx](https://github.com/srcterm/streamlx) already handles the hard parts: preallocated expert pools, score-based eviction, coalesced `preadv`, and pipelined draft decoding. I built [Streamlx Pack](https://github.com/kevincorvallis/streamlx-pack) on upstream commit `4d5b997` as a standalone benchmark fork while upstream lands its P1 and P3 refactors ([PR #23](https://github.com/srcterm/streamlx/pull/23), [PR #24](https://github.com/srcterm/streamlx/pull/24)).

The core hook is tiny: about 35 lines across `reader.py`, `pool.py`, and `cli.py`, plus a standalone `expert_pack.py` builder and verifier. The weights, router, and MLX kernels stay untouched, so every layout outputs the exact same greedy token IDs and text.

## What one expert miss actually reads

`Qwen3.8-Flash-Next-oQ4e-mtp` uses 4-bit affine quantization (group size 64) with 512 experts across 48 trunk layers. Each routed expert has three projections (`gate_proj`, `up_proj`, `down_proj`) and three parts per projection:

| Part | Rows per expert | Bytes per row | 16 KiB Apple Silicon pages | Share of expert bytes |
| --- | ---: | ---: | ---: | ---: |
| `weight` | 3 | 819,200 (800 KiB) | 50.00 (exact) | 88.9% |
| `scales` | 3 | 51,200 (50 KiB) | 3.125 (unaligned) | 5.6% |
| `biases` | 3 | 51,200 (50 KiB) | 3.125 (unaligned) | 5.6% |

Every missing expert pulls 2.64 MiB (2.76 MB) off disk. Stock Streamlx issues nine separate reads per miss. Full packing merges all nine into one 2.64 MiB read (cutting read calls from 49,833 to 5,614 over 48 tokens). Compact packing keeps the three 800 KiB weight rows in the original shards. It groups only the six 50 KiB scale and bias rows into one 300 KiB read (22,247 read calls).

## Why compact beats full even on a cold cache

On my first unmanaged-cache runs, compact edged out full (9.83 vs 9.78 tok/s). My first guess was an OS page-cache artifact, since macOS can still serve `F_NOCACHE` reads from pages that another read left warm.

To rule that out, I added `--evict-file-cache` to `benchmarks/compare_pack.py`. Before every run, it calls `msync(MS_INVALIDATE)` across all 21 shards and both packs, then checks `mincore` to confirm 0.00 GB resident. I also added `decode_fetch_seconds` to `streamlx generate --report-json` to separate synchronous SSD read wait from GPU and host time.

Across all six permutations of `(stock, compact, full)` (18 runs total, 0.00 GB cached at the start of every run, bit-exact tokens across all 18):

| Layout | Extra disk | Cold decode | Cold read wait | Read calls | Disk read (decode) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 7.46 tok/s | 3.91 s (3.79 to 3.99 s) | 49,833 | 15.46 GB |
| Compact | 7.03 GiB | 8.20 tok/s (+9.9%) | 3.22 s (3.06 to 3.31 s, -17.7%) | 22,247 | 15.04 GB |
| Full | 63.28 GiB | 8.11 tok/s (+8.7%) | 3.39 s (3.27 to 3.48 s, -13.5%) | 5,614 | 15.53 GB |

Compact beat both stock and full on read wait in 6 of 6 permutation groups, with zero range overlap against stock. Three things explain why.

**Zero-copy weights vs scratch copy-out.** On macOS, `F_NOCACHE` serializes multi-iovec `preadv` as one device read per iovec. Streamlx avoids that by reading single-piece spans directly into MLX pool slot memory with zero copy. Multi-piece spans read into a per-thread scratch buffer and copy each piece out (`x[:] = buf[...]`). A full pack forces all 15.5 GB of misses through that scratch copy. Compact keeps all 13.8 GB of 800 KiB weight reads zero-copy and copies only the 1.7 GB of scales and biases.

**Small-read latency vs large-read bandwidth.** On an external PCIe/USB4 NVMe drive (OWC Envoy Ultra), 800 KiB reads already sit near sequential bandwidth saturation. They also land on exact 16 KiB Apple Silicon page boundaries. The six scattered 50 KiB scale and bias reads are latency-bound and cross 4 KiB and 16 KiB boundaries. Compact removes the small-read penalty without duplicating 89% of the checkpoint.

**Shared shard overlap with prefill.** Prompt prefill streams sequentially from the original shards (`prefer_pack=False`). Keeping weight rows in the original shards lets compact reuse pages warmed during loading and prefill. Independent macOS `proc_pid_rusage` v2 counters measured 15.04 GB of decode disk reads for compact vs 15.53 GB for full.

## Testing longer generation and a 319 GiB second model

One 48-token prompt on one model is easy to overfit. I ran two more cold-cache tests with the same `msync(MS_INVALIDATE)` and `mincore` checks:

![Cold-cache read wait reduction and decode throughput gain across Qwen3.8 48-token, Qwen3.8 154-token, and DeepSeek-V4.1 319 GiB workloads](cross-model-benchmark.png)

**Full 154-token Python answer on Qwen3.8 (57 GB cold SSD traffic per run).** Letting the coding prompt run to EOS (154 tokens, four runs in `stock, compact, compact, stock` order) amplified the gain. Read wait dominates longer decode runs. Compact cut read calls from 183,706 to 82,104 and cut read wait by **21.5%** (15.22 to 11.95 seconds, zero overlap). Decode speed rose **+15.6%** (6.23 to 7.20 tok/s), and total wall time dropped **12.0%** (32.00 to 28.15 seconds).

**319 GiB DeepSeek-V4.1-Flash on the same 36 GiB Mac.** `DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp` has a 9.91 GiB resident trunk, 114.75 GiB of SSD Engram tables, and 187.03 GiB of SSD experts (2.5-bit affine). Each expert is 11.95 MiB. Its weight rows are 2.8 to 4.2 MiB, and each scale or bias row is **360 KiB** (7.2x larger than Qwen's 50 KiB). A full pack would take 185.62 GiB and exceed Streamlx's 4 MiB packed merge cap. A compact pack took **31.64 GiB** and built in **21.0 seconds**.

DeepSeek's 360 KiB scale and bias rows sit closer to NVMe bandwidth saturation than Qwen's 50 KiB rows. As expected, the read-wait drop was smaller at **-10.4%** (8.71 to 7.81 seconds across 45 GB of cold decode reads at a 4 GiB budget). Compact still cut read calls 2.23x (30,791 to 13,794) and beat stock on every run with zero overlap. Cold decode speed rose **+14.7%** (1.89 to 2.17 tok/s).

## Portable manifests and honest limits

Earlier pack versions recorded each file's device, inode, and change time. That broke if you copied a pack to another drive or changed file permissions. Version 3 manifests store each file's size, modification time, and a SHA-256 hash of 16 evenly spaced 64 KiB blocks (whole file when smaller). Cold startup fingerprinting across 21 Qwen shards (106 GB) takes 61 ms. Packs now survive `chmod`, `cp -p`, and `rsync -a`.

A few real limits:

- Everything here ran on one 36 GiB M4 Max Mac Studio and one fast external NVMe drive (OWC Envoy Ultra). On a drive with lower random IOPS, or on a model with smaller weight rows, full packing could overtake compact.
- Compact packing needs quantized experts with separate 2D scale or bias tensors (affine, MXFP4, MXFP8, NVFP4). Unquantized float experts have nothing for compact mode to group.
- All cold-cache CLI benchmarks ran with `--draft-head none` to isolate raw SSD read latency cleanly. Served benchmarks with Qwen's native draft head enabled are in [docs/benchmarks.md](benchmarks.md). Both compact and full cut end-to-end latency on 2,000-token coding prompts while returning byte-identical answers.

All scripts, raw per-run JSON receipts, and the 130-test suite live in the repo if you want to test on your own Mac and drive.
