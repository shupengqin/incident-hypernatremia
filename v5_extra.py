"""Storetime audit and an earlier 22-hour fit.

The manuscript storetime count comes from this file. The 22-hour block here
cuts MIMIC urine at 22 hours and is not the reported analysis. Use v5_fix.py
for the reported window, which keeps 24-hour urine in both databases.
"""
import gzip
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

OUT = Path(r"F:\MIMIC\direction_screen\hypernatremia")
TEXT = (OUT / "finish_submission.py").read_text(encoding="utf-8")
MIMIC_SQL = TEXT.split('MIMIC_SQL = """')[1].split('"""')[0]
EICU_SQL = TEXT.split('EICU_SQL = """')[1].split('"""')[0].replace(
    "SELECT p.stay_id, pt.hospitalid,",
    "SELECT p.stay_id, pt.hospitalid, pt.uniquepid,",
    1,
)
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
M4 = M3 + [
    "age", "sex_male", "potassium_min", "potassium_max", "creatinine_max", "bun_max",
    "bicarbonate_min", "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max",
    "platelets_min", "urine_ml",
]
URINE_ITEMS = (
    "226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489"
)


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


def per1000(count, n):
    return round(1000.0 * count / n, 1)


def matched(y, p3, p4):
    n = len(y)
    events = int(y.sum())
    fpr, tpr, thr = roc_curve(y, p3)
    rows = []
    for t in (0.01, 0.02, 0.03, 0.05):
        flag4 = p4 >= t
        sens4 = float((flag4 & (y == 1)).sum() / events)
        j = int(np.argmin(np.abs(tpr - sens4)))
        t3 = float(thr[j]) if np.isfinite(thr[j]) else float(p3.max())
        flag3 = p3 >= t3
        # Same number of alerts: threshold at the M4 alert quantile.
        n_alert4 = int(flag4.sum())
        if n_alert4 <= 0:
            t_same = float(p3.max()) + 1
        else:
            t_same = float(np.partition(p3, -n_alert4)[-n_alert4])
        flag_same = p3 >= t_same
        # If the quantile ties, trim to the M4 alert count from the top.
        if int(flag_same.sum()) > n_alert4:
            order = np.argsort(-p3)
            keep = np.zeros(n, dtype=bool)
            keep[order[:n_alert4]] = True
            flag_same = keep
        rows.append({
            "m4_threshold": t,
            "sensitivity": round(sens4, 3),
            "m4_alerts_per_1000": per1000(n_alert4, n),
            "m3_alerts_per_1000_at_same_sensitivity": per1000(int(flag3.sum()), n),
            "m4_detected_per_1000": per1000(int((flag4 & (y == 1)).sum()), n),
            "m3_detected_per_1000_at_same_alert_count": per1000(int((flag_same & (y == 1)).sum()), n),
        })
    return rows


def boot_delta(y, a, b, groups, nboot=1000):
    rng = np.random.default_rng(42)
    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    diffs = []
    for _ in range(nboot):
        draw = rng.choice(len(groups), size=len(groups), replace=True)
        s = np.concatenate([groups[i] for i in draw])
        if y[s].min() == y[s].max():
            continue
        diffs.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"point": round(point, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4), "nboot": len(diffs)}


def agg_window(database, sql):
    return read_sql(database, sql)


print("load primary", flush=True)
mimic = prep(read_sql("mimiciv31", MIMIC_SQL))
eicu = prep(read_sql("eicu", EICU_SQL))
y_m = mimic.y.to_numpy().astype(int)
y = eicu.y.to_numpy().astype(int)
p3 = pipe().fit(mimic[M3], y_m).predict_proba(eicu[M3])[:, 1]
p4 = pipe().fit(mimic[M4], y_m).predict_proba(eicu[M4])[:, 1]
print("locked", round(roc_auc_score(y, p3), 4), round(roc_auc_score(y, p4), 4), flush=True)

out = {
    "locked_check": {"m3": round(float(roc_auc_score(y, p3)), 4), "m4": round(float(roc_auc_score(y, p4)), 4)},
    "matched_sensitivity": matched(y, p3, p4),
}

print("storetime", flush=True)
store = read_sql("mimiciv31", """
SELECT count(*) AS sodium_rows,
       count(*) FILTER (WHERE le.storetime >= i.intime + interval '24 hours') AS stored_at_or_after_24h,
       count(*) FILTER (WHERE le.storetime IS NULL) AS storetime_missing
FROM (
  SELECT p.stay_id FROM screen.paper_mimic p
  JOIN mimiciv_icu.icustays i ON i.stay_id = p.stay_id
  JOIN LATERAL (
    SELECT max(c.sodium) AS na_max FROM screen.chem c
    WHERE c.stay_id = p.stay_id AND c.hr >= 24 AND c.hr < 72
      AND c.hr < EXTRACT(EPOCH FROM (i.outtime - i.intime)) / 3600.0
      AND c.sodium BETWEEN 100 AND 180
  ) o ON o.na_max IS NOT NULL
  WHERE i.outtime > i.intime + interval '24 hours'
) s
JOIN mimiciv_icu.icustays i ON i.stay_id = s.stay_id
JOIN mimiciv_hosp.labevents le
  ON le.hadm_id = i.hadm_id AND le.itemid = 50983
 AND le.charttime >= i.intime AND le.charttime < i.intime + interval '24 hours'
 AND le.valuenum BETWEEN 100 AND 180
""")
out["storetime_sodium_50983"] = {k: int(store.iloc[0][k]) for k in store.columns}
print(out["storetime_sodium_50983"], flush=True)

print("window 22", flush=True)
MIMIC_22 = """
WITH cohort AS (
  SELECT p.stay_id, p.age, p.sex_male, p.urine_ml, i.intime
  FROM screen.paper_mimic p
  JOIN mimiciv_icu.icustays i ON i.stay_id = p.stay_id
  JOIN LATERAL (
    SELECT max(c.sodium) AS na_max FROM screen.chem c
    WHERE c.stay_id = p.stay_id AND c.hr >= 24 AND c.hr < 72
      AND c.hr < EXTRACT(EPOCH FROM (i.outtime - i.intime)) / 3600.0
      AND c.sodium BETWEEN 100 AND 180
  ) o ON o.na_max IS NOT NULL
  WHERE i.outtime > i.intime + interval '24 hours'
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
  FROM screen.chem
  GROUP BY stay_id
), cbc AS (
  SELECT stay_id,
         min(hemoglobin) FILTER (WHERE hr >= 0 AND hr < 22 AND hemoglobin BETWEEN 2 AND 25) AS hemoglobin_min,
         max(wbc) FILTER (WHERE hr >= 0 AND hr < 22 AND wbc BETWEEN 0.1 AND 200) AS wbc_max,
         min(platelet) FILTER (WHERE hr >= 0 AND hr < 22 AND platelet BETWEEN 1 AND 2000) AS platelets_min
  FROM screen.hgb
  GROUP BY stay_id
), urine AS (
  SELECT i.stay_id, sum(o.value) AS urine_22
  FROM cohort i
  JOIN mimiciv_icu.outputevents o
    ON o.stay_id = i.stay_id
   AND o.charttime >= i.intime AND o.charttime < i.intime + interval '22 hours'
   AND o.itemid IN (""" + URINE_ITEMS + """)
  GROUP BY i.stay_id
)
SELECT c.stay_id, c.age, c.sex_male,
       chem.sodium_min, chem.sodium_max, chem.sodium_last,
       chem.potassium_min, chem.potassium_max, chem.creatinine_max, chem.bun_max,
       chem.bicarbonate_min, chem.glucose_min, chem.glucose_max,
       cbc.hemoglobin_min, cbc.wbc_max, cbc.platelets_min,
       COALESCE(u.urine_22, c.urine_ml) AS urine_ml,
       o.na_max,
       (chem.sodium_last IS NULL) AS no_sodium_before_22
FROM cohort c
LEFT JOIN chem ON chem.stay_id = c.stay_id
LEFT JOIN cbc ON cbc.stay_id = c.stay_id
LEFT JOIN urine u ON u.stay_id = c.stay_id
JOIN LATERAL (
  SELECT max(x.sodium) AS na_max FROM screen.chem x
  WHERE x.stay_id = c.stay_id AND x.hr >= 24 AND x.hr < 72
    AND x.hr < EXTRACT(EPOCH FROM ((SELECT outtime FROM mimiciv_icu.icustays WHERE stay_id = c.stay_id) - c.intime)) / 3600.0
    AND x.sodium BETWEEN 100 AND 180
) o ON o.na_max IS NOT NULL
"""
# The lateral outtime subquery is awkward. Rebuild cohort join more simply below if this fails.
EICU_22 = """
WITH cohort AS (
  SELECT p.stay_id, p.age, p.sex_male, p.urine_any AS urine_ml, pt.uniquepid
  FROM screen.paper_eicu p
  JOIN patient pt ON pt.patientunitstayid = p.stay_id
  JOIN LATERAL (
    SELECT max(c.val) AS na_max FROM screen.lab_core c
    WHERE c.stay_id = p.stay_id AND c.analyte = 'sodium' AND c.hr >= 24 AND c.hr < 72
      AND c.hr < pt.unitdischargeoffset / 60.0 AND c.val BETWEEN 100 AND 180
  ) o ON o.na_max IS NOT NULL
  WHERE pt.unitdischargeoffset > 24 * 60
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
  FROM screen.lab_core
  GROUP BY stay_id
)
SELECT c.stay_id, c.uniquepid, c.age, c.sex_male,
       labs.sodium_min, labs.sodium_max, labs.sodium_last,
       labs.potassium_min, labs.potassium_max, labs.creatinine_max, labs.bun_max,
       labs.bicarbonate_min, labs.glucose_min, labs.glucose_max,
       labs.hemoglobin_min, labs.wbc_max, labs.platelets_min,
       c.urine_ml, o.na_max,
       (labs.sodium_last IS NULL) AS no_sodium_before_22
FROM cohort c
LEFT JOIN labs ON labs.stay_id = c.stay_id
JOIN LATERAL (
  SELECT max(x.val) AS na_max FROM screen.lab_core x
  WHERE x.stay_id = c.stay_id AND x.analyte = 'sodium' AND x.hr >= 24 AND x.hr < 72
    AND x.hr < (SELECT unitdischargeoffset FROM patient WHERE patientunitstayid = c.stay_id) / 60.0
    AND x.val BETWEEN 100 AND 180
) o ON o.na_max IS NOT NULL
"""

# Simpler mimic SQL without the fragile outtime lookup: carry outtime in the cohort.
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
  FROM screen.chem
  GROUP BY stay_id
), cbc AS (
  SELECT stay_id,
         min(hemoglobin) FILTER (WHERE hr >= 0 AND hr < 22 AND hemoglobin BETWEEN 2 AND 25) AS hemoglobin_min,
         max(wbc) FILTER (WHERE hr >= 0 AND hr < 22 AND wbc BETWEEN 0.1 AND 200) AS wbc_max,
         min(platelet) FILTER (WHERE hr >= 0 AND hr < 22 AND platelet BETWEEN 1 AND 2000) AS platelets_min
  FROM screen.hgb
  GROUP BY stay_id
), urine AS (
  SELECT k.stay_id, sum(o.value) AS urine_22
  FROM kept k
  JOIN mimiciv_icu.outputevents o
    ON o.stay_id = k.stay_id
   AND o.charttime >= k.intime AND o.charttime < k.intime + interval '22 hours'
   AND o.itemid IN (""" + URINE_ITEMS + """)
  GROUP BY k.stay_id
)
SELECT k.stay_id, k.age, k.sex_male, k.na_max,
       chem.sodium_min, chem.sodium_max, chem.sodium_last,
       chem.potassium_min, chem.potassium_max, chem.creatinine_max, chem.bun_max,
       chem.bicarbonate_min, chem.glucose_min, chem.glucose_max,
       cbc.hemoglobin_min, cbc.wbc_max, cbc.platelets_min,
       COALESCE(u.urine_22, k.urine_ml) AS urine_ml,
       (chem.sodium_last IS NULL) AS no_sodium_before_22
FROM kept k
LEFT JOIN chem ON chem.stay_id = k.stay_id
LEFT JOIN cbc ON cbc.stay_id = k.stay_id
LEFT JOIN urine u ON u.stay_id = k.stay_id
"""

m22 = prep(read_sql("mimiciv31", MIMIC_22))
e22 = prep(read_sql("eicu", EICU_22))
print("22 n", len(m22), len(e22), "no sodium", int(m22.no_sodium_before_22.sum()), int(e22.no_sodium_before_22.sum()), flush=True)
# Same eligibility as the primary extract. Drop stays with no sodium before 22 hours from this sensitivity only.
m22_use = m22.loc[~m22.no_sodium_before_22].copy()
e22_use = e22.loc[~e22.no_sodium_before_22].copy()
y22m = m22_use.y.to_numpy().astype(int)
y22 = e22_use.y.to_numpy().astype(int)
a3 = pipe().fit(m22_use[M3], y22m).predict_proba(e22_use[M3])[:, 1]
a4 = pipe().fit(m22_use[M4], y22m).predict_proba(e22_use[M4])[:, 1]
patients = e22_use.uniquepid.to_numpy()
uniq = pd.unique(patients)
groups = [np.flatnonzero(patients == u) for u in uniq]
delta = boot_delta(y22, a4, a3, groups)
out["hour22"] = {
    "mimic_excluded_no_sodium_before_22": int(m22.no_sodium_before_22.sum()),
    "eicu_excluded_no_sodium_before_22": int(e22.no_sodium_before_22.sum()),
    "mimic_n": int(len(m22_use)),
    "mimic_events": int(y22m.sum()),
    "eicu_n": int(len(e22_use)),
    "eicu_events": int(y22.sum()),
    "m3": round(float(roc_auc_score(y22, a3)), 4),
    "m4": round(float(roc_auc_score(y22, a4)), 4),
    "delta_patient_cluster": delta,
    "urine": "MIMIC urine is output charted before 22 hours; eICU urine remains the first-day total used in the primary model",
}
print("22", out["hour22"], flush=True)

print("sicdb", flush=True)
sic = pd.read_csv(OUT / "sicdb_cohort.csv")
sic = sic[(sic.eligible == 1) & (sic.na_fu > 0)].copy()
print("sic rows", len(sic), "events", int((sic.y150 == 1).sum()), "k missing", int(sic.potassium_min.isna().sum()), flush=True)
need = set(sic.loc[sic.potassium_min.isna(), "stay_id"].astype(np.int64))
kbg_min = {i: np.inf for i in need}
kbg_max = {i: -np.inf for i in need}
kbg_n = {i: 0 for i in need}
with gzip.open(r"F:\SICDB\laboratory.csv.gz", "rt", encoding="utf-8", errors="replace") as handle:
    next(handle)
    for line in handle:
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            case_id = int(parts[1])
        except ValueError:
            continue
        if case_id not in need:
            continue
        try:
            lab_id = int(parts[2])
            off = int(parts[3])
            val = float(parts[4])
        except ValueError:
            continue
        if lab_id not in (453, 685) or off < 0 or off >= 24 * 3600 or not (1.5 <= val <= 8):
            continue
        kbg_n[case_id] += 1
        if val < kbg_min[case_id]:
            kbg_min[case_id] = val
        if val > kbg_max[case_id]:
            kbg_max[case_id] = val
filled = sic.copy()
n_fill = 0
for idx, row in filled.loc[filled.potassium_min.isna()].iterrows():
    case_id = int(row.stay_id)
    if kbg_n.get(case_id, 0) > 0:
        filled.at[idx, "potassium_min"] = kbg_min[case_id]
        filled.at[idx, "potassium_max"] = kbg_max[case_id]
        n_fill += 1
filled["sodium_rise"] = filled.sodium_last - filled.sodium_min
filled["y"] = (filled.y150 == 1).astype(int)
ys = filled.y.to_numpy().astype(int)
# Locked coefficients applied after substituting blood-gas potassium: refit is the development model, external potassium only changes.
base = sic.copy()
base["sodium_rise"] = base.sodium_last - base.sodium_min
base["y"] = (base.y150 == 1).astype(int)
model4 = pipe().fit(mimic[M4], y_m)
model3 = pipe().fit(mimic[M3], y_m)
s3 = model3.predict_proba(base[M3])[:, 1]
s4 = model4.predict_proba(base[M4])[:, 1]
s4_fill = model4.predict_proba(filled[M4])[:, 1]
no_k = [c for c in M4 if c not in ("potassium_min", "potassium_max")]
model_nok = pipe().fit(mimic[no_k], y_m)
s_nok = model_nok.predict_proba(base[no_k])[:, 1]
# eICU increment without potassium, same development rule.
e_nok = model_nok.predict_proba(eicu[no_k])[:, 1]
e3 = model3.predict_proba(eicu[M3])[:, 1]

def pair(yvec, a, b):
    rng = np.random.default_rng(42)
    point = float(roc_auc_score(yvec, a) - roc_auc_score(yvec, b))
    diffs = []
    idx = np.arange(len(yvec))
    for _ in range(2000):
        s = rng.choice(idx, size=len(yvec), replace=True)
        if yvec[s].min() == yvec[s].max():
            continue
        diffs.append(roc_auc_score(yvec[s], a[s]) - roc_auc_score(yvec[s], b[s]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "auroc_a": round(float(roc_auc_score(yvec, a)), 4),
        "auroc_b": round(float(roc_auc_score(yvec, b)), 4),
        "delta": round(point, 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
    }

out["sicdb"] = {
    "n": int(len(base)),
    "events": int(ys.sum()),
    "central_potassium_missing": int(sic.potassium_min.isna().sum()),
    "filled_from_blood_gas": n_fill,
    "still_missing_both": int(filled.potassium_min.isna().sum()),
    "locked_m4_minus_m3": pair(base.y.to_numpy().astype(int), s4, s3),
    "blood_gas_fill_m4_minus_m3": pair(ys, s4_fill, s3),
    "refit_without_potassium_on_sicdb": pair(base.y.to_numpy().astype(int), s_nok, s3),
    "refit_without_potassium_on_eicu": pair(y, e_nok, e3),
}
print("sicdb", out["sicdb"], flush=True)
path = OUT / "v5_extra.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("wrote", path, flush=True)
