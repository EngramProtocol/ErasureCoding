#!/usr/bin/env python3
"""What zfec's Decoder does when a share number appears twice.

The zfec README asks for "k of the blocks which were produced by the encoding
step", so repeated share numbers are outside the documented input; this script
only records what happens, which is why ecp.proto.codec.decode refuses such
input before calling zfec. Each case runs in a child process with a timeout.

Usage: python tools/zfec_repeated_numbers.py [--timeout 10]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import platform

CASES = {
    "distinct": (0, 1, 2),
    "distinct_with_parity": (0, 3, 4),
    "repeated_primary": (0, 0, 1),
    "repeated_parity": (3, 3, 4),
}


def child(case: str, queue) -> None:
    import zfec
    k, m = 3, 5
    blocks = [bytes([i]) * 8 for i in range(k)]
    shares = zfec.Encoder(k, m).encode(blocks)
    nums = CASES[case]
    out = zfec.Decoder(k, m).decode(tuple(shares[i] for i in nums), nums)
    queue.put(b"".join(out) == b"".join(blocks))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for each case")
    args = ap.parse_args()
    import zfec
    print(f"Python {platform.python_version()} ({platform.machine()}), zfec {zfec.__version__} at {zfec.__file__}")
    for case, nums in CASES.items():
        queue = mp.Queue()
        proc = mp.Process(target=child, args=(case, queue))
        proc.start()
        proc.join(args.timeout)
        if proc.is_alive():
            proc.kill()
            proc.join()
            result = f"no return within {args.timeout:g} s (child killed)"
        elif proc.exitcode != 0:
            result = f"child exited with code {proc.exitcode}"
        else:
            result = "returns the blocks" if queue.get() else "returns wrong blocks"
        print(f"  share numbers {nums}: {result}")


if __name__ == "__main__":
    main()
