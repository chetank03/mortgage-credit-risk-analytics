#!/usr/bin/env python3
"""Job 2 map (reduce-side join): tag orig and perf rows by loan id.
    loan_id \t O|state          from origination
    loan_id \t P|bad|prepaid    from performance (one per month)
"""
import os
import sys

# Hadoop -files puts each shipped file in its own cache dir and links them
# into the task's working directory, so look there for common.py.
sys.path.insert(0, os.getcwd())
from common import DEFAULT_ZB, parse

for line in sys.stdin:
    r = parse(line)
    if not r:
        continue
    if r[0] == "O":
        print(f"{r[1]}\tO|{r[2]}")
    else:
        _, loan, _, dq, zb = r
        bad = int(dq == "RA" or zb in DEFAULT_ZB or (dq.isdigit() and int(dq) >= 3))
        print(f"{loan}\tP|{bad}|{int(zb == '01')}")
