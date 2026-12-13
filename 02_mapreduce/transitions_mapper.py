#!/usr/bin/env python3
"""Job 1 map: key every performance row by loan id -> loan_id \t period|state."""
import os
import sys

# Hadoop -files puts each shipped file in its own cache dir and links them
# into the task's working directory, so look there for common.py.
sys.path.insert(0, os.getcwd())
from common import parse, state

for line in sys.stdin:
    r = parse(line)
    if r and r[0] == "P":
        s = state(r[3], r[4])
        if s:
            print(f"{r[1]}\t{r[2]}|{s}")
