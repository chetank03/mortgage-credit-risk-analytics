"""Shared parsing for the MapReduce jobs (Hadoop Streaming, Python 3).

Accepts both layouts:
  raw Freddie text      perf: 35 '|' fields, orig: 31 fields
  re-export from Parquet perf: loan_id|period|delinq_status|zero_balance_code
                         orig: loan_id|state
Raw text was deleted after each ingestion batch (proposal storage plan), so
most quarters are re-exported from Parquet; 2007Q1 raw text is kept and used
to check both layouts give identical results.
"""
DEFAULT_ZB = {"02", "03", "09"}


def parse(line):
    """Return ('P', loan_id, period, delinq, zbc) or ('O', loan_id, state) or None."""
    f = line.rstrip("\n").split("|")
    if len(f) >= 35:
        return ("P", f[0], f[1], f[3], f[8])
    if len(f) == 4:
        return ("P", f[0], f[1], f[2], f[3])
    if len(f) >= 31:
        return ("O", f[19], f[16])
    if len(f) == 2:
        return ("O", f[0], f[1])
    return None


def vintage(loan_id):
    """F07Q10000001 -> 2007 (origination year encoded in the loan id)."""
    return 2000 + int(loan_id[1:3])


def state(delinq, zbc):
    """Monthly state: C, 30, 60, 90+, or a terminal PREPAID / DEFAULT / OTHER."""
    if zbc == "01":
        return "PREPAID"
    if zbc in DEFAULT_ZB:
        return "DEFAULT"
    if zbc:
        return "OTHER"
    if delinq == "RA":
        return "90+"
    try:
        d = int(delinq)
    except ValueError:
        return None          # XX / blank: unknown month
    return ("C", "30", "60")[d] if d < 3 else "90+"
