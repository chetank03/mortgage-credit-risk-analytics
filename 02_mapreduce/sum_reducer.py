#!/usr/bin/env python3
"""Sum job reduce: add up per-reducer partial counts. Values are one integer
or comma-separated integers; mapper is `cat`."""
import sys

key, tot = None, None
for line in sys.stdin:
    k, v = line.rstrip("\n").split("\t", 1)
    nums = [int(x) for x in v.split(",")]
    if k != key:
        if key is not None:
            print(f"{key}\t{','.join(map(str, tot))}")
        key, tot = k, nums
    else:
        tot = [a + b for a, b in zip(tot, nums)]
if key is not None:
    print(f"{key}\t{','.join(map(str, tot))}")
