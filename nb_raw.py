"""Unrounded patient-cluster net-benefit percentiles for the locked M4 minus M3 contrast."""
import os
os.environ.setdefault("PGPASSWORD", "local")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from operating_point import clean_urine, read_sql

def prep(df):
    df = df.copy()
    df["urine_ml"] = clean_urine(df["urine_ml"])
    df["sodium_rise"] = df.sodium_last - df.sodium_min
    df["y"] = (df.na_max >= 150).astype(int)
    return df

text = Path(r"F:\MIMIC\direction_screen\hypernatremia\finish_submission.py").read_text(encoding="utf-8")
msql = text.split('MIMIC_SQL = """')[1].split('"""')[0]
esql = text.split('EICU_SQL = """')[1].split('"""')[0].replace(
    "SELECT p.stay_id, pt.hospitalid,", "SELECT p.stay_id, pt.hospitalid, pt.uniquepid,", 1)
print("load", flush=True)
mimic, eicu = prep(read_sql("mimiciv31", msql)), prep(read_sql("eicu", esql))
y_m = mimic.y.to_numpy().astype(int)
y = eicu.y.to_numpy().astype(int)
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
M4 = M3 + ["age", "sex_male", "potassium_min", "potassium_max", "creatinine_max", "bun_max",
           "bicarbonate_min", "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max",
           "platelets_min", "urine_ml"]

def pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000))])

p3 = pipe().fit(mimic[M3], y_m).predict_proba(eicu[M3])[:, 1]
p4 = pipe().fit(mimic[M4], y_m).predict_proba(eicu[M4])[:, 1]
rng = np.random.default_rng(42)
patients = eicu.uniquepid.to_numpy()
uniq = pd.unique(patients)
groups = {u: np.flatnonzero(patients == u) for u in uniq}
samples = []
for _ in range(1000):
    draw = rng.choice(uniq, size=len(uniq), replace=True)
    samples.append(np.concatenate([groups[u] for u in draw]))

def nb(p, t, yy):
    pos = p >= t
    tp = np.sum(pos & (yy == 1))
    fp = np.sum(pos & (yy == 0))
    return tp / len(yy) - fp / len(yy) * (t / (1 - t))

for t in (0.01, 0.02, 0.03, 0.05):
    vals = np.array([nb(p4[s], t, y[s]) - nb(p3[s], t, y[s]) for s in samples if len(s) > 50])
    lo, hi = np.quantile(vals, [0.025, 0.975])
    print(t, "n", len(vals), "lo", f"{lo:.8f}", "hi", f"{hi:.8f}", "neg", int(np.sum(vals < 0)), flush=True)
