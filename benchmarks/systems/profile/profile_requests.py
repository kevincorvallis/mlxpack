"""Wrap each control request with a named NVTX range for Nsight Systems."""
import argparse
import ctypes
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resident


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--markers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--placement", required=True, choices=["resident", "cpu-experts", "expert-cache"])
    parser.add_argument("--no-repack", action="store_true")
    args = parser.parse_args()
    markers = ctypes.CDLL(str(args.markers.resolve()))
    markers.start.argtypes = [ctypes.c_char_p]
    markers.start.restype = None
    markers.finish.argtypes = []
    markers.finish.restype = None
    complete = resident.completion
    count = 0

    def marked(*values, **kwargs):
        nonlocal count
        markers.start(f"streamlx-request-{count}".encode())
        count += 1
        try:
            return complete(*values, **kwargs)
        finally:
            markers.finish()

    resident.completion = marked
    args.backend = "CUDA"
    args.replay_reference = None
    args.repeats = 2
    resident.run(args)


if __name__ == "__main__":
    main()
