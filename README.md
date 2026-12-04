# mlxpack

`mlxpack` speeds up SSD streaming for quantized mixture-of-experts (MoE) models on Apple Silicon. It adds expert packing to [Streamlx](https://github.com/srcterm/streamlx/tree/49aa03b). A compact pack groups an expert's small scale and bias rows into one read. The reader still gets the weights from the original checkpoint.

![How compact packing removes the 50 KiB SSD cliff while keeping weights zero-copy](docs/packing-architecture.png)

## Benchmarks

I ran models up to 319 GiB on a 36 GiB M4 Max Mac Studio with an OWC Envoy Ultra SSD over Thunderbolt 5. I cleared the OS file cache for the checkpoint and pack before each SSD run. Stock Streamlx and the compact pack produced identical output tokens in these tests.

| Model | Output tokens | Peak MLX memory | Stock | Compact | Extra disk |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next (99 GiB) | 48 | 13.0 GB | 7.46 tokens/s | 8.20 tokens/s | 7.03 GiB |
| Qwen3.8-Flash-Next (99 GiB) | 154 | 13.0 GB | 6.23 tokens/s | 7.20 tokens/s | 7.03 GiB |
| DeepSeek-V4.1-Flash (319 GiB) | 24 | 16.1 GB | 1.89 tokens/s | 2.17 tokens/s | 31.64 GiB |

![Thunderbolt 5 streaming from 99 GiB to 319 GiB on a 36 GiB Mac](docs/cross-model-benchmark.png)

In the 48-token Qwen test, compact used about one ninth as much extra disk space as the 63.28 GiB full pack. The two packs decoded at about the same speed. Compact spent less time waiting for reads in all six test groups.

![Streaming a 99 GiB MoE model on a 36 GiB Mac over Thunderbolt 5](docs/layout-benchmark.png)

![Run-by-run consistency across all 6 cold-cache permutation groups](docs/permutation-consistency.png)

On a separate 16 GiB Qwen model, warm unified memory reached 108.1 tokens/s. With compact packing and a cold file cache, the external SSD reached 6.10 tokens/s and the 500 GB internal SSD reached 5.08 tokens/s.

![Unified RAM vs Internal Apple SSD vs Thunderbolt 5 SSD on one M4 Max](docs/storage-tiers-benchmark.png)

Over HTTP with Qwen's native draft head, compact finished 2,000-token coding requests sooner than stock. On matched hardware with 64 of 512 experts resident, it also finished 8.8% sooner than oMLX 0.8.5rc2 by median.

![Served 2,000-token coding requests and matched-hardware oMLX comparison](docs/served-and-omlx.png)

For ~100 GiB models, buying 128 GB unified RAM beats 36 GB plus a Thunderbolt 5 SSD on tokens/s per dollar. Streaming helps when you already own a 36 GB Mac or want 300+ GiB models without a $22,299 512 GB M5 Ultra.

![Hardware economics: Thunderbolt 5 SSD streaming vs. buying Apple unified RAM](docs/cost-performance.png)

[Benchmark protocol and raw results](docs/benchmarks.md) · [Thunderbolt 5 write-up](docs/thunderbolt5-moe-streaming.md) · [Metal and CUDA study](docs/systems-study.md)

## Quick start

Use Python 3.10 or later on an Apple Silicon Mac. Run these commands from the repo root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Use a local quantized MLX MoE checkpoint with separate expert scale or bias matrices. For SSD streaming, point `model` to the checkpoint on your SSD and `pack` to a new directory on that drive.

```sh
model='/path/on/ssd/checkpoint'
pack='/path/on/ssd/expert-pack'

mlxpack pack "$model" --layout compact --output "$pack" --dry-run
mlxpack pack "$model" --layout compact --output "$pack"
STREAMLX_EXPERT_PACK="$pack" mlxpack generate "$model" --prompt 'Write a Python palindrome check.'
```

Keep the original checkpoint. Rebuild the pack if you replace or edit its shards.

Use `--verify` to check an existing pack and its payload hash. Use `--layout full` to pack weights, scales, and biases. Full is the default when you build a pack.

To start a local OpenAI-compatible server, run this command.

```sh
STREAMLX_EXPERT_PACK="$pack" mlxpack serve "$model" --host 127.0.0.1 --port 8080
```

Set your client's base URL to `http://127.0.0.1:8080/v1`. Omit `STREAMLX_EXPERT_PACK` to use the original layout. [Streamlx usage guide](README.upstream.md)

## Credits

Ian Hubbard built Streamlx. This repo adds expert packing on Streamlx `49aa03b`; recorded benchmark receipts ran on baseline `4d5b997`. [Upstream source](https://github.com/srcterm/streamlx) · [MIT license](LICENSE)
