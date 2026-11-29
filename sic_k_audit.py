"""Why is potassium missing in 62% of the SICdb analysis set?"""
import gzip
from pathlib import Path
import pandas as pd

H24, H72 = 24 * 3600, 72 * 3600
sic = pd.read_csv(r"F:\MIMIC\direction_screen\hypernatremia\sicdb_cohort.csv")
sic = sic[(sic.icu_seconds > H24) & (sic.na_n >= 1) & (sic.sodium_min >= 135) & (sic.sodium_max <= 145)].copy()
# Restrict to stays with an in-ICU sodium at 24-72 h the same way as the analysis:
# the stored na_fu includes post-discharge in the old builder, so use the cohort flag
# only as the candidate set and require chemistry potassium status from the file,
# then intersect with stays that have an in-window sodium by scanning sodium 469.
stay = dict(zip(sic.stay_id.astype(int), sic.icu_seconds.to_numpy()))
pos = {int(s): i for i, s in enumerate(sic.stay_id.astype(int))}
n = len(sic)
k_chem = [0] * n
k_bg = [0] * n
na_in = [0] * n
labels = {}
# names
with gzip.open(r"F:\SICDB\d_references.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
    header = f.readline()
    for line in f:
        parts = line.split(",")
        if not parts or not parts[0].isdigit():
            continue
        rid = int(parts[0])
        if rid in {463, 453, 685, 469, 455, 686}:
            labels[rid] = parts[1][:80] if len(parts) > 1 else ""
print("labels", labels, flush=True)
with gzip.open(r"F:\SICDB\laboratory.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
    f.readline()
    for line in f:
        parts = line.split(",", 5)
        if len(parts) < 5:
            continue
        try:
            lab = int(parts[2])
        except ValueError:
            continue
        if lab not in {463, 453, 685, 469}:
            continue
        case = int(parts[1])
        i = pos.get(case)
        if i is None:
            continue
        off = int(parts[3])
        val = float(parts[4])
        if lab == 469 and H24 <= off < H72 and off < stay[case] and 100 <= val <= 180:
            na_in[i] += 1
        if not (0 <= off < H24):
            continue
        if lab == 463 and 1.5 <= val <= 8:
            k_chem[i] += 1
        elif lab in {453, 685} and 1.5 <= val <= 8:
            k_bg[i] += 1
import numpy as np
na_in = np.array(na_in)
k_chem = np.array(k_chem)
k_bg = np.array(k_bg)
keep = na_in >= 1
print("analysis", int(keep.sum()), flush=True)
kc, kb = k_chem[keep] > 0, k_bg[keep] > 0
print("chem", int(kc.sum()), "missing_chem", int((~kc).sum()), "frac_missing", round(float((~kc).mean()), 4))
print("bg_among_missing_chem", int((~kc & kb).sum()), "neither", int((~kc & ~kb).sum()), "either", int((kc | kb).sum()))
print("missing_if_either_used", round(float((~(kc | kb)).mean()), 4))
