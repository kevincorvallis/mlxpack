#!/usr/bin/env bash
# Profile three control requests in a new directory on a CUDA host.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 /path/to/llama-server /path/to/control.gguf placement new-directory [--no-repack]" >&2
    exit 2
fi
script_dir=$(cd "$(dirname "$0")" && pwd)
server=$1
model=$2
placement=$3
output=$4
shift 4
case "$placement" in resident|cpu-experts|expert-cache) ;; *) echo "Unknown placement" >&2; exit 2 ;; esac
if [[ $# -eq 1 && $1 != --no-repack ]]; then
    echo "Expected --no-repack as the optional argument" >&2
    exit 2
fi
mkdir "$output"
nsys=${NSYS:-nsys}
"${CC:-cc}" -fPIC -shared -I"${CUDA_HOME:-/usr/local/cuda}/include" "$script_dir/markers.c" -ldl -o "$output/markers.so"
"$nsys" --version > "$output/nsys-version.txt"
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=false -o "$output/trace" \
    python3 "$script_dir/profile_requests.py" --server "$server" --model "$model" --placement "$placement" \
    --markers "$output/markers.so" --out "$output/control" "$@"
"$nsys" export --type=sqlite -o "$output/trace.sqlite" "$output/trace.nsys-rep"
python3 "$script_dir/extract_memcpy.py" "$output/trace.sqlite" "$output/memcpy.json"
python3 "$script_dir/receipt.py" "$output"
