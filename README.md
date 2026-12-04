# mlxpack

Compact SSD expert packing for MLX MoE streaming on Apple Silicon.

Can you run 99 GiB to 319 GiB MoE models on a 36 GiB Mac by streaming them off a Thunderbolt 5 SSD? Yes, with clear tradeoffs against unified memory, and with two storage surprises.

On a 36 GiB M4 Max Mac Studio (500 GB internal SSD) with an 80 Gb/s Thunderbolt 5 SSD (OWC Envoy Ultra, PCIe 4.0 x4):

- **99 GiB `Qwen3.8-Flash-Next` (2.7x RAM)** runs in **13.0 GB peak MLX memory** at **8.20 tok/s** cold (9.83 tok/s OS cache). Served with native drafting, it hits 12.3 to 15.3 tok/s.
- **319 GiB `DeepSeek-V4.1-Flash` (8.9x RAM)** runs in **16.1 GB peak MLX memory** at **2.17 tok/s** cold. It sustains **5.76 GB/s** of random expert reads over Thunderbolt 5.
- **Three-tier test on 16 GiB `Qwen3-30B-A3B-4bit`:** Warm unified RAM hit **108.1 tok/s** vs **6.10 tok/s** on TB5 compact (17.7x gap). External TB5 beat the 500 GB internal Apple SSD by **+19% to +20%** (6.10 vs 5.08 tok/s compact, 5.38 vs 4.52 tok/s stock).
- **Compact matches full packing at 1/9th the disk space.** Packing **7.03 GiB** of scales and biases beat the **63.28 GiB** full pack on cold read wait (6/6 groups, 3.22 vs 3.39 s). It matched full packing on decode speed (8.20 vs 8.11 tok/s, 3/6 groups) with 6x faster builds.

`mlxpack` builds on Ian Hubbard's MIT-licensed [Streamlx](https://github.com/srcterm/streamlx/tree/4d5b997a1a45057ee24b725ef5474c2329779575) engine. It pins upstream commit `4d5b997` so all cold-cache receipts stay comparable against one baseline. Upstream has since merged [PR #23](https://github.com/srcterm/streamlx/pull/23), [PR #24](https://github.com/srcterm/streamlx/pull/24), and [PR #25](https://github.com/srcterm/streamlx/pull/25). The runtime change spans about 35 lines across `reader.py`, `pool.py`, and `cli.py`, plus a standalone `expert_pack.py`. Weights, routers, and MLX kernels stay untouched, so every layout matches stock Streamlx token for token.

Read the full write-up (including cost per tok/s): [Running 99 GiB and 319 GiB MoE models on a 36 GiB Mac over Thunderbolt 5](docs/thunderbolt5-moe-streaming.md).

The [Metal and CUDA study](docs/systems-study.md) compares identical OLMoE weights across three accelerators and measures cold and primed expert streaming on the Mac.

## Unified RAM vs. Internal SSD vs. Thunderbolt 5 SSD

On `Qwen3-30B-A3B-4bit` (16.01 GiB, 128 tokens, same engine, 2 GiB pool for SSD runs), every SSD run started at 0.00 GB cached via `mincore`. The unified RAM row reports four warm steady-state runs after one warmup, avoiding cold Metal JIT and GPU clock ramp. Fresh-process cold resident runs (36.7 tok/s median) remain in the JSON receipt. All 15 runs produced exact token matches:

| Tier & layout | Peak MLX | Decode speed | Cold read wait | Effective SSD rate | Read calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unified RAM (`all_held`, warm) | 17.2 GB | 108.1 tok/s | 0.00 s | — | 0 |
| External TB5 SSD · compact v3 | 3.36 GB | 6.10 tok/s (+20% vs int.) | 10.06 s | 5.60 GB/s | 82,752 |
| External TB5 SSD · stock | 3.36 GB | 5.38 tok/s (+19% vs int.) | 12.83 s | 4.38 GB/s | 185,185 |
| Internal Apple SSD (500 GB) · compact v3 | 3.36 GB | 5.08 tok/s | 13.78 s | 4.07 GB/s | 82,390 |
| Internal Apple SSD (500 GB) · stock | 3.36 GB | 4.52 tok/s | 17.14 s | 3.21 GB/s | 181,363 |

![Unified RAM vs Internal Apple SSD vs Thunderbolt 5 SSD on one M4 Max](docs/storage-tiers-benchmark.png)

## Why compact packing beats full packing on read wait and disk space

A quantized MoE checkpoint scatters each expert's weights, scales, and biases across nine separate tensors. On `Qwen3.8-Flash-Next` (98.98 GiB), each cache miss needs three 800 KiB weight rows and six 50 KiB scale and bias rows. Those scattered 50 KiB reads fall off a 4x random-read cliff and hold Thunderbolt 5 down to **3.94 GB/s**.

A **full pack** (63.28 GiB) copies all nine rows into one 2.64 MiB read (**4.58 GB/s**). A **compact pack** (7.03 GiB) packs only the six 50 KiB scale and bias rows into one 300 KiB read (**4.81 GB/s**). It leaves the 800 KiB weights in the original shards.

Every cold-cache run cleared the OS file cache (`--evict-file-cache`, `msync(MS_INVALIDATE)`, 0.00 GB via `mincore`). Compact beat full on read wait in 6 of 6 groups and tied it on decode speed:

- **Zero-copy weights vs scratch copy-out:** Single-piece 800 KiB weight reads go straight into MLX pool slot buffers with zero copy. Multi-piece spans in a full pack copy all 15.5 GB through per-thread scratch.
- **Small-read latency vs TB5 bandwidth:** Over PCIe 4.0 x4 on Thunderbolt 5, 800 KiB reads already hit 6.24 GB/s on exact 16 KiB pages. The six unaligned 50 KiB reads per expert drop to 1.59 GB/s.
- **Shared shard cache with prefill:** Prefill reads from the original shards, so compact weight reads reuse shard pages warmed during loading and prefill.

## Larger-than-RAM results (99 GiB and 319 GiB)

### Three layouts on Qwen3.8-Flash-Next (99 GiB on 36 GiB RAM + TB5 SSD)

All six permutations of stock, compact, and full ran in both cold-cache and OS-managed modes (36 runs total). Every run produced the exact same 48 token IDs and text.

| Layout | Extra disk | Cold decode | Cold read wait | Effective TB5 rate | OS-cache decode | Read calls (cold) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 7.46 tok/s | 3.91 s | 3.94 GB/s | 8.63 tok/s | 49,833 |
| Compact | 7.03 GiB | 8.20 tok/s (+9.9%) | 3.22 s (-17.7%) | 4.81 GB/s | 9.83 tok/s (+14.0%) | 22,247 |
| Full | 63.28 GiB | 8.11 tok/s (+8.7%) | 3.39 s (-13.5%) | 4.58 GB/s | 9.78 tok/s (+13.4%) | 5,614 |

![Streaming a 99 GiB MoE model on a 36 GiB Mac over Thunderbolt 5](docs/layout-benchmark.png)

### Longer decode and 319 GiB DeepSeek-V4.1 (cold cache)

Compact packing also beat stock on every run (zero overlap) across two harder cold-cache workloads (`n = 2` counterbalanced pairs / 4 runs each, single prompt). One ran a full 154-token Qwen3.8 response (57 GB read per run). The second ran a 319 GiB `DeepSeek-V4.1-Flash` model (1.87 GB/token off SSD, 360 KiB scale and bias rows).

| Model & workload | Peak MLX | Extra disk | Stock | Compact | TB5 read wait | Effective TB5 rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 (99 GiB, 48 tok, 18 runs, 8 GiB pool) | 13.0 GB | 7.03 GiB | 7.46 tok/s | 8.20 tok/s (+9.9%) | -17.7% (3.91 → 3.22 s) | 3.94 → 4.81 GB/s |
| Qwen3.8 (99 GiB, 154 tok, 4 runs, 8 GiB pool) | 13.0 GB | 7.03 GiB | 6.23 tok/s | 7.20 tok/s (+15.6%) | -21.5% (15.22 → 11.95 s) | 3.74 → 4.78 GB/s |
| DeepSeek-V4.1 (319 GiB, 24 tok, 4 runs, 4 GiB pool) | 16.1 GB | 31.64 GiB | 1.89 tok/s | 2.17 tok/s (+14.7%) | -10.4% (8.71 → 7.81 s) | 5.16 → 5.76 GB/s |

![Thunderbolt 5 streaming from 99 GiB to 319 GiB on a 36 GiB Mac](docs/cross-model-benchmark.png)

See [docs/benchmarks.md](docs/benchmarks.md) for the full protocol, served 2,000-token coding runs with native drafting, and a matched-hardware oMLX comparison.

## Quick start

Use an Apple Silicon Mac for inference. Create a Python 3.10+ virtual environment and install `mlxpack`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Start with the compact layout. Set the paths to an existing local MLX checkpoint and a new directory on your SSD.

```sh
model='/path/to/local/checkpoint'
pack='/path/on/ssd/expert-pack'

mlxpack pack "$model" --layout compact --output "$pack" --dry-run
mlxpack pack "$model" --layout compact --output "$pack"
STREAMLX_EXPERT_PACK="$pack" mlxpack generate "$model" --prompt 'Write a Python palindrome check.'
```

To serve an OpenAI-compatible API on your Mac, run the following command.

```sh
STREAMLX_EXPERT_PACK="$pack" mlxpack serve "$model" --host 127.0.0.1 --port 8080
```

Use `http://127.0.0.1:8080/v1` as the base URL. Omit `STREAMLX_EXPERT_PACK` to run the original disk layout. `streamlx` stays installed as a CLI alias, and all upstream `generate`, `serve`, and `validate` options work unchanged. [Upstream usage guide](README.upstream.md)

## Pack options

| Option | Effect |
| --- | --- |
| `--layout full` | Copy the routed weight, scale, and bias rows for the selected trunk layers. This is the CLI default. |
| `--layout compact` | Copy the scales and biases. The checkpoint supplies the weight rows. |
| `--layers 0,2` | Pack only the listed trunk layers. The default includes every supported trunk layer. |
| `--dry-run` | Print the payload size in bytes before writing. |
| `--verify` | Check the model and layout, then read the entire pack and verify its SHA-256 checksum. |

Each pack needs its own new directory. The writer publishes it atomically once the copy finishes. New packs write manifest version 3, which checks each file's size, modification time, sampled SHA-256 blocks, and tensor layout. Version 3 packs survive metadata changes and copies that keep modification times (such as `cp -p` or `rsync -a`). Rebuild the pack after replacing shards or editing their content. Older version 1 and version 2 packs still open. The original checkpoint supplies prompt processing, unpacked layers, and draft heads.

## Reproduce

The test suite builds small MLX checkpoints, compares streamed outputs with resident models bit for bit, and tests manifest verification and macOS file-cache eviction.

```sh
python -m unittest discover -s tests -v
```

Benchmark runners verify output equality and save per-run measurements. See [docs/benchmarks.md](docs/benchmarks.md) and [docs/related-work.md](docs/related-work.md).

## Credits

Ian Hubbard built Streamlx, including its expert cache, prefetch, speculative decoding, and server. `mlxpack` adds the compact and full pack formats, reader integration, and cold-cache layout benchmarks. [Upstream source](https://github.com/srcterm/streamlx) · [Prior work](docs/related-work.md) · [MIT license](LICENSE)
