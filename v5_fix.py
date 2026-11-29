"""Reported V5 checks.

Laboratory predictors end at 22 hours in both databases. Urine output stays the
original 24-hour total in both. A second fit drops urine. Alert differences use
patient-cluster resampling. Thresholds are chosen inside eICU-CRD.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("PGPASSWORD", "local")
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from operating_point import clean_urine, read_sql

ROOT = Path(__file__).resolve().parent
TEXT = (ROOT / "finish_submission.py").read_text(encoding="utf-8")
MIMIC_SQL = TEXT.split('MIMIC_SQL = """')[1].split('"""')[0]
EICU_SQL = TEXT.split('EICU_SQL = """')[1].split('"""')[0].replace(
    "SELECT p.stay_id, pt.hospitalid,",
    "SELECT p.stay_id, pt.hospitalid, pt.uniquepid,",
    1,
)
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
LABS = ["potassium_min", "potassium_max", "creatinine_max", "bun_max", "bicarbonate_min",
        "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max", "platelets_min"]
M4 = M3 + ["age", "sex_male"] + LABS + ["urine_ml"]
M4_NO_URINE = [c for c in M4 if c != "urine_ml"]


def prep(df):
    df = df.copy()
    df["urine_ml"] = clean_urine(df["urine_ml"])
    df["sodium_rise"] = df.sodium_last - df.sodium_min
    df["y"] = (df.na_max >= 150).astype(int)
    return df


def pipe():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def groups_of(ids):
    uniq = pd.unique(ids)
    return [np.flatnonzero(ids == u) for u in uniq]


def boot_delta(y, a, b, groups, nboot=1000):
    rng = np.random.default_rng(42)
    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    diffs = []
    n = len(groups)
    for _ in range(nboot):
        s = np.concatenate([groups[i] for i in rng.choice(n, size=n, replace=True)])
        if y[s].min() == y[s].max():
            continue
        diffs.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"point": round(point, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def match_once(y, p3, p4):
    events = max(int(y.sum()), 1)
    n = len(y)
    fpr, tpr, thr = roc_curve(y, p3)
    out = []
    for t in (0.01, 0.02, 0.03, 0.05):
        flag4 = p4 >= t
        sens4 = (flag4 & (y == 1)).sum() / events
        j = int(np.argmin(np.abs(tpr - sens4)))
        t3 = thr[j] if np.isfinite(thr[j]) else p3.max()
        flag3 = p3 >= t3
        n4 = int(flag4.sum())
        order = np.argsort(-p3, kind="mergesort")
        flag_same = np.zeros(n, dtype=bool)
        if n4:
            flag_same[order[:n4]] = True
        out.append((
            1000.0 * (flag3.sum() - flag4.sum()) / n,
            1000.0 * ((flag4 & (y == 1)).sum() - (flag_same & (y == 1)).sum()) / n,
        ))
    return out


print("primary", flush=True)
mimic = prep(read_sql("mimiciv31", MIMIC_SQL))
eicu = prep(read_sql("eicu", EICU_SQL))
y = eicu.y.to_numpy().astype(int)
p3 = pipe().fit(mimic[M3], mimic.y).predict_proba(eicu[M3])[:, 1]
p4 = pipe().fit(mimic[M4], mimic.y).predict_proba(eicu[M4])[:, 1]
print("locked", round(roc_auc_score(y, p3), 4), round(roc_auc_score(y, p4), 4), flush=True)
point = match_once(y, p3, p4)
groups = groups_of(eicu.uniquepid.to_numpy())
rng = np.random.default_rng(42)
draws = []
for _ in range(1000):
    s = np.concatenate([groups[i] for i in rng.choice(len(groups), size=len(groups), replace=True)])
    if y[s].min() == y[s].max():
        continue
    draws.append(match_once(y[s], p3[s], p4[s]))
arr = np.array(draws)
labels = ["1%", "2%", "3%", "5%"]
matched = []
for i, label in enumerate(labels):
    alert_lo, alert_hi = np.quantile(arr[:, i, 0], [0.025, 0.975])
    det_lo, det_hi = np.quantile(arr[:, i, 1], [0.025, 0.975])
    matched.append({
        "threshold": label,
        "extra_m3_alerts_per_1000": round(float(point[i][0]), 1),
        "alert_ci": [round(float(alert_lo), 1), round(float(alert_hi), 1)],
        "extra_m4_events_per_1000_at_same_alerts": round(float(point[i][1]), 1),
        "event_ci": [round(float(det_lo), 1), round(float(det_hi), 1)],
    })
print("matched", matched, flush=True)

MIMIC_22 = """
WITH cohort AS (
  SELECT p.stay_id, p.age, p.sex_male, p.urine_ml, i.intime, i.outtime
  FROM screen.paper_mimic p
  JOIN mimiciv_icu.icustays i ON i.stay_id = p.stay_id
  WHERE i.outtime > i.intime + interval '24 hours'
), kept AS (
  SELECT c.*, o.na_max
  FROM cohort c
  JOIN LATERAL (
    SELECT max(x.sodium) AS na_max FROM screen.chem x
    WHERE x.stay_id = c.stay_id AND x.hr >= 24 AND x.hr < 72
      AND x.hr < EXTRACT(EPOCH FROM (c.outtime - c.intime)) / 3600.0
      AND x.sodium BETWEEN 100 AND 180
  ) o ON o.na_max IS NOT NULL
), chem AS (
  SELECT stay_id,
         min(sodium) FILTER (WHERE hr >= 0 AND hr < 22 AND sodium BETWEEN 100 AND 180) AS sodium_min,
         max(sodium) FILTER (WHERE hr >= 0 AND hr < 22 AND sodium BETWEEN 100 AND 180) AS sodium_max,
         (array_agg(sodium ORDER BY hr DESC) FILTER (WHERE hr >= 0 AND hr < 22 AND sodium BETWEEN 100 AND 180))[1] AS sodium_last,
         min(potassium) FILTER (WHERE hr >= 0 AND hr < 22 AND potassium BETWEEN 1.5 AND 8) AS potassium_min,
         max(potassium) FILTER (WHERE hr >= 0 AND hr < 22 AND potassium BETWEEN 1.5 AND 8) AS potassium_max,
         max(creatinine) FILTER (WHERE hr >= 0 AND hr < 22 AND creatinine BETWEEN 0.1 AND 25) AS creatinine_max,
         max(bun) FILTER (WHERE hr >= 0 AND hr < 22 AND bun BETWEEN 1 AND 250) AS bun_max,
         min(bicarbonate) FILTER (WHERE hr >= 0 AND hr < 22 AND bicarbonate BETWEEN 2 AND 60) AS bicarbonate_min,
         min(glucose) FILTER (WHERE hr >= 0 AND hr < 22 AND glucose BETWEEN 10 AND 1500) AS glucose_min,
         max(glucose) FILTER (WHERE hr >= 0 AND hr < 22 AND glucose BETWEEN 10 AND 1500) AS glucose_max
  FROM screen.chem GROUP BY stay_id
), cbc AS (
  SELECT stay_id,
         min(hemoglobin) FILTER (WHERE hr >= 0 AND hr < 22 AND hemoglobin BETWEEN 2 AND 25) AS hemoglobin_min,
         max(wbc) FILTER (WHERE hr >= 0 AND hr < 22 AND wbc BETWEEN 0.1 AND 200) AS wbc_max,
         min(platelet) FILTER (WHERE hr >= 0 AND hr < 22 AND platelet BETWEEN 1 AND 2000) AS platelets_min
  FROM screen.hgb GROUP BY stay_id
)
SELECT k.stay_id, k.age, k.sex_male, k.urine_ml, k.na_max,
       chem.sodium_min, chem.sodium_max, chem.sodium_last,
       chem.potassium_min, chem.potassium_max, chem.creatinine_max, chem.bun_max,
       chem.bicarbonate_min, chem.glucose_min, chem.glucose_max,
       cbc.hemoglobin_min, cbc.wbc_max, cbc.platelets_min,
       (chem.sodium_last IS NULL) AS no_sodium_before_22
FROM kept k
LEFT JOIN chem ON chem.stay_id = k.stay_id
LEFT JOIN cbc ON cbc.stay_id = k.stay_id
"""
EICU_22 = """
WITH cohort AS (
  SELECT p.stay_id, p.age, p.sex_male, p.urine_any AS urine_ml, pt.uniquepid
  FROM screen.paper_eicu p
  JOIN patient pt ON pt.patientunitstayid = p.stay_id
  WHERE pt.unitdischargeoffset > 24 * 60
), kept AS (
  SELECT c.*, o.na_max
  FROM cohort c
  JOIN LATERAL (
    SELECT max(x.val) AS na_max FROM screen.lab_core x
    WHERE x.stay_id = c.stay_id AND x.analyte = 'sodium' AND x.hr >= 24 AND x.hr < 72
      AND x.hr < (SELECT unitdischargeoffset FROM patient WHERE patientunitstayid = c.stay_id) / 60.0
      AND x.val BETWEEN 100 AND 180
  ) o ON o.na_max IS NOT NULL
), labs AS (
  SELECT stay_id,
         min(val) FILTER (WHERE analyte = 'sodium' AND hr >= 0 AND hr < 22 AND val BETWEEN 100 AND 180) AS sodium_min,
         max(val) FILTER (WHERE analyte = 'sodium' AND hr >= 0 AND hr < 22 AND val BETWEEN 100 AND 180) AS sodium_max,
         (array_agg(val ORDER BY hr DESC) FILTER (WHERE analyte = 'sodium' AND hr >= 0 AND hr < 22 AND val BETWEEN 100 AND 180))[1] AS sodium_last,
         min(val) FILTER (WHERE analyte = 'potassium' AND hr >= 0 AND hr < 22 AND val BETWEEN 1.5 AND 8) AS potassium_min,
         max(val) FILTER (WHERE analyte = 'potassium' AND hr >= 0 AND hr < 22 AND val BETWEEN 1.5 AND 8) AS potassium_max,
         max(val) FILTER (WHERE analyte = 'creatinine' AND hr >= 0 AND hr < 22 AND val BETWEEN 0.1 AND 25) AS creatinine_max,
         max(val) FILTER (WHERE analyte = 'bun' AND hr >= 0 AND hr < 22 AND val BETWEEN 1 AND 250) AS bun_max,
         min(val) FILTER (WHERE analyte = 'bicarb' AND hr >= 0 AND hr < 22 AND val BETWEEN 2 AND 60) AS bicarbonate_min,
         min(val) FILTER (WHERE analyte = 'glucose' AND hr >= 0 AND hr < 22 AND val BETWEEN 10 AND 1500) AS glucose_min,
         max(val) FILTER (WHERE analyte = 'glucose' AND hr >= 0 AND hr < 22 AND val BETWEEN 10 AND 1500) AS glucose_max,
         min(val) FILTER (WHERE analyte = 'hgb' AND hr >= 0 AND hr < 22 AND val BETWEEN 2 AND 25) AS hemoglobin_min,
         max(val) FILTER (WHERE analyte = 'wbc' AND hr >= 0 AND hr < 22 AND val BETWEEN 0.1 AND 200) AS wbc_max,
         min(val) FILTER (WHERE analyte = 'plt' AND hr >= 0 AND hr < 22 AND val BETWEEN 1 AND 2000) AS platelets_min
  FROM screen.lab_core GROUP BY stay_id
)
SELECT c.stay_id, c.uniquepid, c.age, c.sex_male, c.urine_ml, k.na_max,
       labs.sodium_min, labs.sodium_max, labs.sodium_last,
       labs.potassium_min, labs.potassium_max, labs.creatinine_max, labs.bun_max,
       labs.bicarbonate_min, labs.glucose_min, labs.glucose_max,
       labs.hemoglobin_min, labs.wbc_max, labs.platelets_min,
       (labs.sodium_last IS NULL) AS no_sodium_before_22
FROM kept k
JOIN cohort c ON c.stay_id = k.stay_id
LEFT JOIN labs ON labs.stay_id = c.stay_id
"""
print("window", flush=True)
m22 = prep(read_sql("mimiciv31", MIMIC_22))
e22 = prep(read_sql("eicu", EICU_22))
m_use = m22.loc[~m22.no_sodium_before_22]
e_use = e22.loc[~e22.no_sodium_before_22]
yg = groups_of(e_use.uniquepid.to_numpy())
y22 = e_use.y.to_numpy().astype(int)
a3 = pipe().fit(m_use[M3], m_use.y).predict_proba(e_use[M3])[:, 1]
a4 = pipe().fit(m_use[M4], m_use.y).predict_proba(e_use[M4])[:, 1]
a4u = pipe().fit(m_use[M4_NO_URINE], m_use.y).predict_proba(e_use[M4_NO_URINE])[:, 1]
window = {
    "excluded_mimic": int(m22.no_sodium_before_22.sum()),
    "excluded_eicu": int(e22.no_sodium_before_22.sum()),
    "mimic_n": int(len(m_use)),
    "mimic_events": int(m_use.y.sum()),
    "eicu_n": int(len(e_use)),
    "eicu_events": int(y22.sum()),
    "with_24h_urine": {
        "m3": round(float(roc_auc_score(y22, a3)), 4),
        "m4": round(float(roc_auc_score(y22, a4)), 4),
        "delta": boot_delta(y22, a4, a3, yg),
    },
    "without_urine": {
        "m4": round(float(roc_auc_score(y22, a4u)), 4),
        "delta": boot_delta(y22, a4u, a3, yg),
    },
}
print(window, flush=True)
result = {"matched": matched, "window22": window}
(ROOT / "v5_fix.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print("wrote", flush=True)
