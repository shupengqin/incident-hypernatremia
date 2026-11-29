"""Hyperosmolar therapy (0-24 h and 0-72 h) and neurologic-admission sensitivity analyses in MIMIC-IV and eICU-CRD."""
import json
import os
from pathlib import Path

os.environ.setdefault("PGPASSWORD", "local")
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from operating_point import clean_urine, read_sql

ROOT = Path(__file__).resolve().parent
TEXT = (ROOT / "finish_submission.py").read_text(encoding="utf-8")
MIMIC_SQL = TEXT.split('MIMIC_SQL = """')[1].split('"""')[0]
EICU_SQL = TEXT.split('EICU_SQL = """')[1].split('"""')[0].replace(
    "SELECT p.stay_id, pt.hospitalid,",
    "SELECT p.stay_id, pt.hospitalid, pt.uniquepid, pt.unittype,",
    1,
)
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
M4 = M3 + [
    "age", "sex_male", "potassium_min", "potassium_max", "creatinine_max", "bun_max",
    "bicarbonate_min", "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max",
    "platelets_min", "urine_ml",
]
MIMIC_ITEMS = "225161, 228341, 227531, 220987, 220988, 220989, 220990, 220991, 220992"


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
    return {
        "m3": round(float(roc_auc_score(y, b)), 4),
        "m4": round(float(roc_auc_score(y, a)), 4),
        "delta": round(point, 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
        "n": int(len(y)),
        "events": int(y.sum()),
    }


print("load cohorts", flush=True)
mimic = prep(read_sql("mimiciv31", MIMIC_SQL))
eicu = prep(read_sql("eicu", EICU_SQL))

print("load MIMIC hyperosmolar and neuro flags", flush=True)
m_flags = read_sql("mimiciv31", f"""
WITH base AS (
  SELECT p.stay_id, i.hadm_id, i.intime, i.outtime, i.first_careunit
  FROM screen.paper_mimic p
  JOIN mimiciv_icu.icustays i ON i.stay_id = p.stay_id
  WHERE i.outtime > i.intime + interval '24 hours'
), ht AS (
  SELECT b.stay_id,
         bool_or(e.starttime < b.intime + interval '24 hours'
                 AND COALESCE(e.endtime, e.starttime) > b.intime) AS ht_0_24,
         bool_or(e.starttime < LEAST(b.outtime, b.intime + interval '72 hours')
                 AND COALESCE(e.endtime, e.starttime) > b.intime) AS ht_0_72
  FROM base b
  JOIN mimiciv_icu.inputevents e ON e.stay_id = b.stay_id
  WHERE e.itemid IN ({MIMIC_ITEMS})
  GROUP BY b.stay_id
), srv AS (
  SELECT b.stay_id,
         bool_or(s.curr_service IN ('NMED', 'NSURG')) AS neuro_service
  FROM base b
  JOIN mimiciv_hosp.services s ON s.hadm_id = b.hadm_id
  WHERE s.transfertime <= b.intime + interval '24 hours'
  GROUP BY b.stay_id
)
SELECT b.stay_id,
       COALESCE(ht.ht_0_24, false) AS ht_0_24,
       COALESCE(ht.ht_0_72, false) AS ht_0_72,
       (b.first_careunit IN (
           'Neuro Surgical Intensive Care Unit (Neuro SICU)',
           'Neuro Intermediate', 'Neuro Stepdown', 'Neurology'
       ) OR COALESCE(srv.neuro_service, false)) AS is_neuro
FROM base b
LEFT JOIN ht ON ht.stay_id = b.stay_id
LEFT JOIN srv ON srv.stay_id = b.stay_id
""")
mimic = mimic.merge(m_flags, on="stay_id", how="left")

print("load eICU hyperosmolar and neuro flags", flush=True)
e_flags = read_sql("eicu", """
WITH base AS (
  SELECT p.stay_id, pt.unitdischargeoffset, pt.unittype
  FROM screen.paper_eicu p
  JOIN patient pt ON pt.patientunitstayid = p.stay_id
  WHERE pt.unitdischargeoffset > 24 * 60
), inf AS (
  SELECT b.stay_id,
         bool_or(i.infusionoffset >= 0 AND i.infusionoffset < 24 * 60) AS inf_0_24,
         bool_or(i.infusionoffset >= 0 AND i.infusionoffset < LEAST(b.unitdischargeoffset, 72 * 60)) AS inf_0_72
  FROM base b
  JOIN infusiondrug i ON i.patientunitstayid = b.stay_id
  WHERE i.infusionoffset >= 0 AND i.infusionoffset < 72 * 60
    AND i.drugname ~* '(mannitol|hypertonic|23\\.4|(^|[^0-9.])3\\s*%)'
    AND i.drugname !~* '(0\\.9|0\\.45|0\\.225|0\\.2|d5|dextrose|hco3|bicarb|albumin|amino|lipid|propofol|potassium|kcl|magnesium|calcium|lidocaine|amiodarone|heparin|insulin)'
  GROUP BY b.stay_id
), trt AS (
  SELECT b.stay_id,
         bool_or(t.treatmentoffset >= 0 AND t.treatmentoffset < 24 * 60) AS trt_0_24,
         bool_or(t.treatmentoffset >= 0 AND t.treatmentoffset < LEAST(b.unitdischargeoffset, 72 * 60)) AS trt_0_72
  FROM base b
  JOIN treatment t ON t.patientunitstayid = b.stay_id
  WHERE t.treatmentoffset >= 0 AND t.treatmentoffset < 72 * 60
    AND t.treatmentstring ~* '(mannitol|hypertonic)'
  GROUP BY b.stay_id
), ndx AS (
  SELECT DISTINCT patientunitstayid AS stay_id, true AS neuro_dx
  FROM admissiondx
  WHERE admitdxpath ILIKE '%All Diagnosis%'
    AND split_part(admitdxpath, '|', 5) = 'Neurology'
)
SELECT b.stay_id,
       (COALESCE(inf.inf_0_24, false) OR COALESCE(trt.trt_0_24, false)) AS ht_0_24,
       (COALESCE(inf.inf_0_72, false) OR COALESCE(trt.trt_0_72, false)) AS ht_0_72,
       (b.unittype = 'Neuro ICU' OR COALESCE(ndx.neuro_dx, false)) AS is_neuro
FROM base b
LEFT JOIN inf ON inf.stay_id = b.stay_id
LEFT JOIN trt ON trt.stay_id = b.stay_id
LEFT JOIN ndx ON ndx.stay_id = b.stay_id
""")
eicu = eicu.merge(e_flags, on="stay_id", how="left")


def summarize_exposure(df, name):
    n = len(df)
    ev = int(df.y.sum())
    b24 = df.ht_0_24.astype(bool)
    b72 = df.ht_0_72.astype(bool)
    post = b72 & ~b24
    unexp = ~b72
    neuro = df.is_neuro.astype(bool)
    return {
        "cohort": name,
        "total_stays": n,
        "total_events": ev,
        "ht_0_24_stays": int(b24.sum()),
        "ht_0_24_events": int(df.loc[b24, "y"].sum()),
        "ht_24_72_only_stays": int(post.sum()),
        "ht_24_72_only_events": int(df.loc[post, "y"].sum()),
        "ht_0_72_stays": int(b72.sum()),
        "ht_0_72_events": int(df.loc[b72, "y"].sum()),
        "unexposed_0_72_stays": int(unexp.sum()),
        "unexposed_0_72_events": int(df.loc[unexp, "y"].sum()),
        "neuro_stays": int(neuro.sum()),
        "neuro_events": int(df.loc[neuro, "y"].sum()),
        "non_neuro_stays": int((~neuro).sum()),
        "non_neuro_events": int(df.loc[~neuro, "y"].sum()),
    }


out = {
    "exposure_mimic": summarize_exposure(mimic, "MIMIC-IV"),
    "exposure_eicu": summarize_exposure(eicu, "eICU-CRD"),
    "analyses": {},
}
print("MIMIC exposure:", out["exposure_mimic"], flush=True)
print("eICU exposure:", out["exposure_eicu"], flush=True)

# Locked primary models
m3_full = pipe().fit(mimic[M3], mimic.y)
m4_full = pipe().fit(mimic[M4], mimic.y)
p3_full = m3_full.predict_proba(eicu[M3])[:, 1]
p4_full = m4_full.predict_proba(eicu[M4])[:, 1]


def eval_subset(label, m_mask, e_mask, do_refit=True):
    e_sub = eicu.loc[e_mask]
    y_sub = e_sub.y.to_numpy().astype(int)
    g_sub = groups_of(e_sub.uniquepid.to_numpy())
    res = {
        "locked": boot_delta(y_sub, p4_full[e_mask.to_numpy()], p3_full[e_mask.to_numpy()], g_sub),
    }
    if do_refit:
        m_sub = mimic.loc[m_mask]
        a3 = pipe().fit(m_sub[M3], m_sub.y).predict_proba(e_sub[M3])[:, 1]
        a4 = pipe().fit(m_sub[M4], m_sub.y).predict_proba(e_sub[M4])[:, 1]
        res["refit"] = boot_delta(y_sub, a4, a3, g_sub)
        res["refit"]["mimic_n"] = int(len(m_sub))
        res["refit"]["mimic_events"] = int(m_sub.y.sum())
    out["analyses"][label] = res
    print(label, res, flush=True)


eval_subset("no_ht_0_24_both", ~mimic.ht_0_24, ~eicu.ht_0_24, do_refit=True)
eval_subset("no_ht_0_72_both", ~mimic.ht_0_72, ~eicu.ht_0_72, do_refit=True)
eval_subset("non_neuro_both", ~mimic.is_neuro, ~eicu.is_neuro, do_refit=True)
eval_subset("neuro_only_eicu", mimic.is_neuro, eicu.is_neuro, do_refit=False)
eval_subset("non_neuro_and_no_ht_0_72_both", (~mimic.is_neuro) & (~mimic.ht_0_72),
            (~eicu.is_neuro) & (~eicu.ht_0_72), do_refit=True)

dest = ROOT / "hyperosmolar_neuro_result.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("wrote", dest, flush=True)
