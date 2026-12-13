#!/usr/bin/env python3
"""Job 2 reduce: join each loan to its state, then count per vintage x state:
    vintage|state \t loans,defaulted,prepaid
'defaulted' = ever 90+ days delinquent or zero balance 02/03/09 (same event as
the model label, over the loan's whole observed life); 'prepaid' = zero balance
code 01 without a prior default. Summed across reducers by the sum job.
"""
import os
import sys

# Hadoop -files puts each shipped file in its own cache dir and links them
# into the task's working directory, so look there for common.py.
sys.path.insert(0, os.getcwd())
from collections import defaultdict
from common import vintage

agg = defaultdict(lambda: [0, 0, 0])


def flush(loan, st, bad, pre):
    if st is None:
        return                          # perf rows without an orig row: skip
    a = agg[f"{vintage(loan)}|{st}"]
    a[0] += 1
    a[1] += bad
    a[2] += int(pre and not bad)


loan, st, bad, pre = None, None, 0, 0
for line in sys.stdin:
    k, val = line.rstrip("\n").split("\t", 1)
    if k != loan:
        if loan is not None:
            flush(loan, st, bad, pre)
        loan, st, bad, pre = k, None, 0, 0
    f = val.split("|")
    if f[0] == "O":
        st = f[1]
    else:
        bad |= int(f[1])
        pre |= int(f[2])
if loan is not None:
    flush(loan, st, bad, pre)
for k, (n, b, p) in sorted(agg.items()):
    print(f"{k}\t{n},{b},{p}")
