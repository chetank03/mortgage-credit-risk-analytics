"""Out-of-time experiments from the proposal (Figure 1, questions 2-3).

Shared by train_local.py (pandas) and mllib_baseline.py (Spark) so both use
the same rows. Cutoffs are strict: a training row's 12-month outcome window
must end by the cutoff, so no label comes from after it ("the model is never
trained on months after its cutoff").
"""


def month(y, m):
    return y * 12 + m


EXPERIMENTS = {
    # Q3: would a model trained on data available before 2007 catch the crisis?
    "pre2007": {
        "train_end": month(2006, 12),
        "train_full": True,     # small set, exported in full

        "tests": {
            "2007 vintage (backtest)": {"vintage": [2007]},
            "2008 vintage": {"vintage": [2008]},
            "2018-19 vintages": {"vintage": [2018, 2019]},
            "2020 vintage": {"vintage": [2020]},
            "2021 vintage": {"vintage": [2021]},
            "2022 vintage": {"vintage": [2022]},
        },
    },
    # Q2/Q3: pre-2020 model on the pandemic period and the 2022 rate rise.
    "pre2020": {
        "train_end": month(2019, 12),
        "train_full": False,    # exported as a 10% loan sample

        "tests": {
            "pandemic obs 2020-21": {"obs_year": [2020, 2021]},
            "rate rise obs 2022-23": {"obs_year": [2022, 2023]},
        },
    },
}
