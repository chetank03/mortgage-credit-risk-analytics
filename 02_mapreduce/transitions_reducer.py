#!/usr/bin/env python3
"""Job 1 reduce: rebuild each loan's monthly path, count month-to-month moves.

Input is grouped (not ordered) by loan, so each loan's months are sorted here.
Counts are combined in memory and written once per reducer:
    vintage|from|to \t count      (summed across reducers by sum job)
plus one line per loan's final state (vintage|end|state) for loan counts.
"""
import os
import sys

# Hadoop -files puts each shipped file in its own cache dir and links them
# into the task's working directory, so look there for common.py.
sys.path.insert(0, os.getcwd())
from collections import Counter
from common import vintage

counts = Counter()


def flush(loan, months):
    months.sort()
    states = [s for _, s in months]
    v = vintage(loan)
    for a, b in zip(states, states[1:]):
        if a in ("PREPAID", "DEFAULT", "OTHER"):
            break                       # nothing after a terminal state
        counts[f"{v}|{a}|{b}"] += 1
    end = next((s for s in states if s in ("PREPAID", "DEFAULT", "OTHER")), states[-1])
    counts[f"{v}|end|{end}"] += 1


loan, months = None, []
for line in sys.stdin:
    k, val = line.rstrip("\n").split("\t", 1)
    if k != loan:
        if loan is not None:
            flush(loan, months)
        loan, months = k, []
    p, s = val.split("|")
    months.append((p, s))
if loan is not None:
    flush(loan, months)
for k, n in sorted(counts.items()):
    print(f"{k}\t{n}")
