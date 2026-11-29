"""Explain the archived 61 versus the published 58 SICdb events.

The published outcome is a central-laboratory sodium of at least 150 mmol/L
charted at 24–72 hours and before ICU discharge. The archived y150 flag also
counts a value charted at or after discharge.
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

H24 = 24 * 3600
H72 = 72 * 3600
SIC = Path(r"F:\SICDB\laboratory.csv.gz")
ROOT = Path(__file__).resolve().parent
COHORT = ROOT / "sicdb_cohort.csv"
if not COHORT.exists():
    COHORT = Path(r"F:\MIMIC\direction_screen\hypernatremia\sicdb_cohort.csv")
sic = pd.read_csv(COHORT)
base = sic[(sic.eligible == 1) & ((sic.na_fu - sic.na_fu_after) > 0)].copy()
print("base", len(base), "archived y150", int(base.y150.sum()), flush=True)
stay = dict(zip(base.stay_id.astype(int), base.icu_seconds.to_numpy()))
pos = {int(s): i for i, s in enumerate(base.stay_id.astype(int))}
n = len(base)
in_max = np.full(n, -np.inf)
in_n = np.zeros(n, np.int32)
out_max = np.full(n, -np.inf)
out_n = np.zeros(n, np.int32)
in_ge150_rows = np.zeros(n, np.int32)
out_ge150_rows = np.zeros(n, np.int32)
with gzip.open(SIC, "rt", encoding="utf-8", errors="replace") as handle:
    next(handle)
    for line in handle:
        parts = line.split(",", 5)
        if len(parts) < 5 or parts[2] != "469":
            continue
        case = int(parts[1])
        i = pos.get(case)
        if i is None:
            continue
        off = int(parts[3])
        val = float(parts[4])
        if not (100 <= val <= 180) or not (H24 <= off < H72):
            continue
        if off < stay[case]:
            in_n[i] += 1
            if val > in_max[i]:
                in_max[i] = val
            if val >= 150:
                in_ge150_rows[i] += 1
        else:
            out_n[i] += 1
            if val > out_max[i]:
                out_max[i] = val
            if val >= 150:
                out_ge150_rows[i] += 1

keep = in_n >= 1
print("in-ICU sodium 24-72 h before discharge", int(keep.sum()), flush=True)
print("in-ICU max >=150", int(((in_max >= 150) & keep).sum()), flush=True)
print("archived y150 among that set", int(base.y150.to_numpy()[keep].sum()), flush=True)
archived = base.y150.to_numpy() == 1
in_event = in_max >= 150
only_after = archived & ~in_event & keep
print("archived event but in-ICU max <150", int(only_after.sum()), flush=True)
detail = base.loc[only_after, ["stay_id", "icu_seconds", "y150", "na_fu", "na_fu_after"]].copy()
idx = np.flatnonzero(only_after)
detail["in_icu_max"] = in_max[idx]
detail["in_icu_n"] = in_n[idx]
detail["after_discharge_max"] = out_max[idx]
detail["after_discharge_n"] = out_n[idx]
detail["after_ge150_rows"] = out_ge150_rows[idx]
print(detail.to_string(index=False), flush=True)
both = (in_event & (out_max >= 150) & keep)
print("in-ICU event that also has a later value >=150", int(both.sum()), flush=True)
print("duplicate in-ICU rows >=150 beyond one", int(((in_ge150_rows > 1) & keep).sum()), flush=True)
