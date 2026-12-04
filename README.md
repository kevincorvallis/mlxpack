# Streamlx Pack

I built this fork to cut SSD reads while running a 99 GiB Qwen model on my 36 GiB Mac Studio. It adds two optional disk layouts and keeps the original weights, router, and MLX kernels. [Upstream Streamlx](https://github.com/srcterm/streamlx/tree/4d5b997a1a45057ee24b725ef5474c2329779575)

A checkpoint stores each expert’s weights, scales, and biases in separate tensors. During generation, fetching one missing expert can take several reads. A **full pack** places its rows next to each other. A **compact pack** groups just the scales and biases and fetches the larger weights from the checkpoint.

## Results

With the OS file cache unmanaged, the compact pack delivered **14.0% faster generation** with 7.03 GiB of extra disk. The full pack delivered **13.4%** with 63.28 GiB. With the macOS file cache evicted before every run (`--evict-file-cache`), compact ran **9.9% faster** and cut read wait by **17.7%** (3.91 s to 3.22 s). Full ran **8.7% faster** and cut read wait by **13.5%** (3.91 s to 3.39 s). Every cold run started at 0.00 GB cached. All 36 runs produced the same 48 token IDs and text.

| Layout | Additional disk | Decode (OS cache) | Decode (cold cache) | Read wait (cold) | Read calls (cold) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 8.63 tok/s | 7.46 tok/s | 3.91 s | 49,833 |
| Compact | 7.03 GiB | 9.83 tok/s (+14.0%) | 8.20 tok/s (+9.9%) | 3.22 s (-17.7%) | 22,247 |
| Full | 63.28 GiB | 9.78 tok/s (+13.4%) | 8.11 tok/s (+8.7%) | 3.39 s (-13.5%) | 5,614 |

Compact edges out full even from a cold cache because each 819 KiB weight row reads straight into its pool slot with zero copy. Full packs read all 15.5 GB through per-thread scratch and copy each piece out. Compact packs coalesce only the six 50 KiB scale and bias rows per expert for one ninth the extra disk.

![Median generation speed and extra disk space for stock, compact, and full layouts](docs/layout-benchmark.png)

The benchmark uses the 98.98 GiB Qwen3.8-Flash-Next checkpoint on a 36 GiB M4 Max with an external OWC Envoy Ultra. See the [measurements and test protocol](docs/benchmarks.md).

A second test sent the same chat request to four fresh servers per engine. Median response time was **7.81 s for compact** and **8.57 s for oMLX 0.8.5rc2**. Both generated 48 tokens. Their answers differed. [Matched-hardware comparison](docs/benchmarks.md#omlx-on-the-same-mac)

## Quick start

Use an Apple Silicon Mac for inference. From this checkout, create a Python 3.10+ virtual environment and install the fork.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Start with the compact layout on this Qwen checkpoint. Set the paths to an existing local MLX checkpoint and a new directory on the SSD.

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

Each pack needs its own new directory. The writer publishes it once the copy finishes. New packs write manifest version 3, which checks each file's size, modification time, sampled SHA-256 blocks, and tensor layout. Version 3 packs survive metadata changes and copies that keep modification times (such as `cp -p` or `rsync -a`). Rebuild the pack after replacing the shards or changing their content. Older version 1 and version 2 packs still open. The original checkpoint supplies prompt processing, unpacked layers, and draft heads.

## Reproduce

The test suite creates its own small MLX checkpoints. It compares the streamed model’s output with the resident model and checks the bytes in each expert slot.

```sh
python -m unittest discover -s tests -v
```

The benchmark scripts check output equality and save per-run measurements. See the [benchmark instructions](docs/benchmarks.md) and [related projects](docs/related-work.md).

## Credits

Ian Hubbard built Streamlx, including its expert cache, prefetch, speculative decoding, and server. This fork adds the pack format, reader integration, and layout benchmarks. Other inference engines have also used expert-major storage. [Upstream source](https://github.com/srcterm/streamlx) · [Prior work](docs/related-work.md) · [MIT license](LICENSE)
