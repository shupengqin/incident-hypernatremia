"""Patient-cluster calibration intervals for M1 and M2."""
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
from sicdb_external import joint_calib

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
mimic, eicu = prep(read_sql("mimiciv31", msql)), prep(read_sql("eicu", esql))
y_m = mimic.y.to_numpy().astype(int)
y = eicu.y.to_numpy().astype(int)

def pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000))])

preds = {}
for name, cols in (("M1", ["sodium_last"]), ("M2", ["sodium_last", "sodium_max"])):
    preds[name] = pipe().fit(mimic[cols], y_m).predict_proba(eicu[cols])[:, 1]
rng = np.random.default_rng(42)
uniq = pd.unique(eicu.uniquepid)
groups = {u: np.flatnonzero(eicu.uniquepid.to_numpy() == u) for u in uniq}
samples = [np.concatenate([groups[u] for u in rng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(400)]
for name, p in preds.items():
    slopes, ice = [], []
    for s in samples:
        if y[s].min() == y[s].max():
            continue
        a, b, _ = joint_calib(y[s], p[s])
        ice.append(a)
        slopes.append(b)
    print(name, "slope", [round(float(x), 3) for x in np.quantile(slopes, [0.025, 0.975])],
          "ice", [round(float(x), 3) for x in np.quantile(ice, [0.025, 0.975])], flush=True)
