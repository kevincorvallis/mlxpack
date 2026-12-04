# Streamlx Pack

Packing only quantization scales and biases beats full expert packing for SSD MoE streaming on Apple Silicon, at one ninth the extra disk space.

This fork builds on Ian Hubbard's [Streamlx](https://github.com/srcterm/streamlx/tree/4d5b997a1a45057ee24b725ef5474c2329779575) (`4d5b997`). It lives as a separate benchmark repo while upstream lands its P1 and P3 refactors ([PR #23](https://github.com/srcterm/streamlx/pull/23), [PR #24](https://github.com/srcterm/streamlx/pull/24)). The core runtime change spans about 35 lines in `reader.py`, `pool.py`, and `cli.py`, plus a standalone `expert_pack.py`. Weights, routers, and MLX kernels stay untouched, so outputs match stock Streamlx token for token.

Read the full engineering breakdown in [Why compact beats full packing](docs/why-compact-beats-full.md).

## Why compact beats full

A quantized MoE checkpoint stores each expert's weights, scales, and biases in nine separate tensors across multiple shards. On `Qwen3.8-Flash-Next` (98.98 GiB), each missing expert needs three 800 KiB weight rows and six scattered 50 KiB scale and bias rows.

A **full pack** (63.28 GiB) copies all nine rows together into one 2.64 MiB read. A **compact pack** (7.03 GiB) packs only the six 50 KiB scale and bias rows into one 300 KiB read. It leaves the 800 KiB weights in the original shards.

Compact beats full even from a verified cold file cache (`--evict-file-cache`, `msync(MS_INVALIDATE)`, 0.00 GB cached via `mincore`):

- **Zero-copy weights vs scratch copy-out:** Single-piece 800 KiB weight reads go straight into MLX pool slot buffers with zero copy. Multi-piece spans in a full pack copy all 15.5 GB through per-thread scratch.
- **Small-read latency vs bandwidth:** On external NVMe, 800 KiB reads already saturate bandwidth on exact 16 KiB pages. The six unaligned 50 KiB reads per expert are latency-bound.
- **Shared shard cache with prefill:** Prefill reads from the original shards, so compact weight reads reuse shard pages warmed during loading and prefill.

## Results

### Three layouts on Qwen3.8-Flash-Next (99 GiB on a 36 GiB M4 Max)

All six permutations of stock, compact, and full ran in both OS-managed and cold-cache modes (36 runs total). Every run produced the exact same 48 token IDs and text.

| Layout | Extra disk | Decode (cold cache) | Read wait (cold) | Decode (OS cache) | Read calls (cold) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 7.46 tok/s | 3.91 s | 8.63 tok/s | 49,833 |
| Compact | 7.03 GiB | 8.20 tok/s (+9.9%) | 3.22 s (-17.7%) | 9.83 tok/s (+14.0%) | 22,247 |
| Full | 63.28 GiB | 8.11 tok/s (+8.7%) | 3.39 s (-13.5%) | 9.78 tok/s (+13.4%) | 5,614 |

Compact beat both stock and full on cold read wait in 6 of 6 permutation groups.

![Cold-cache decode breakdown, generation speed, and extra disk space for stock, compact, and full layouts](docs/layout-benchmark.png)

### Longer decode and a 319 GiB second model (cold cache)

Compact packing also beat stock on every run (zero overlap) across two harder cold-cache tests. One ran a full 154-token Qwen3.8 response (57 GB read per run). The second ran a 319 GiB `DeepSeek-V4.1-Flash` model whose scale and bias rows are 360 KiB (7.2x larger than Qwen's 50 KiB).

| Model & workload | Extra disk | Stock | Compact | Read wait change | Read calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 (99 GiB, 48 tok, 8 GiB budget) | 7.03 GiB | 7.46 tok/s | 8.20 tok/s (+9.9%) | -17.7% (3.91 → 3.22 s) | 49,833 → 22,247 |
| Qwen3.8 (99 GiB, 154 tok, 8 GiB budget) | 7.03 GiB | 6.23 tok/s | 7.20 tok/s (+15.6%) | -21.5% (15.22 → 11.95 s) | 183,706 → 82,104 |
| DeepSeek-V4.1 (319 GiB, 24 tok, 4 GiB budget) | 31.64 GiB | 1.89 tok/s | 2.17 tok/s (+14.7%) | -10.4% (8.71 → 7.81 s) | 30,791 → 13,794 |

![Cold-cache read wait reduction and decode speed gain across Qwen3.8 and DeepSeek-V4.1](docs/cross-model-benchmark.png)

All tests ran on a 36 GiB M4 Max with an external OWC Envoy Ultra SSD. See [docs/benchmarks.md](docs/benchmarks.md) for the full protocol, served 2,000-token coding runs with native drafting, and a matched-hardware oMLX comparison.

## Quick start

Use an Apple Silicon Mac for inference. Create a Python 3.10+ virtual environment and install the fork.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Start with the compact layout. Set the paths to an existing local MLX checkpoint and a new directory on the SSD.

```sh
model='/path/to/local/checkpoint'
pack='/path/on/ssd/expert-pack'

streamlx pack "$model" --layout compact --output "$pack" --dry-run
streamlx pack "$model" --layout compact --output "$pack"
STREAMLX_EXPERT_PACK="$pack" streamlx generate "$model" --prompt 'Write a Python palindrome check.'
```

To serve an OpenAI-compatible API on your Mac, run the following command.

```sh
STREAMLX_EXPERT_PACK="$pack" streamlx serve "$model" --host 127.0.0.1 --port 8080
```

Use `http://127.0.0.1:8080/v1` as the base URL. Omit `STREAMLX_EXPERT_PACK` to run the original disk layout. The upstream `generate`, `serve`, and `validate` commands are available. [Upstream usage guide](README.upstream.md)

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

Ian Hubbard built Streamlx, including its expert cache, prefetch, speculative decoding, and server. This fork adds the pack format, reader integration, and cold-cache layout benchmarks. [Upstream source](https://github.com/srcterm/streamlx) · [Prior work](docs/related-work.md) · [MIT license](LICENSE)
