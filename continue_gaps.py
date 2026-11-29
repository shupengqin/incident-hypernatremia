"""Finish the checks that were still missing from the fourth-round revision."""
import gzip
import json
import math
import os
os.environ.setdefault("PGPASSWORD", "local")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from operating_point import clean_urine, read_sql
from sicdb_external import joint_calib

OUT = Path(__file__).resolve().parent

def logit():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])

def prep(df):
    df = df.copy()
    df["urine_ml"] = clean_urine(df["urine_ml"])
    df["sodium_rise"] = df.sodium_last - df.sodium_min
    df["y"] = (df.na_max >= 150).astype(int)
    return df

def _sql_block(name):
    text = (OUT / "finish_submission.py").read_text(encoding="utf-8")
    return text.split(f'{name} = """')[1].split('"""')[0]

def raw_equation(model, names):
    coef = model.named_steps["clf"].coef_[0]
    intercept = float(model.named_steps["clf"].intercept_[0])
    center = model.named_steps["sc"].mean_
    scale = model.named_steps["sc"].scale_
    med = model.named_steps["imp"].statistics_
    beta = coef / scale
    b0 = intercept - float(np.sum(coef * center / scale))
    rows = [{"variable": n, "beta": round(float(b), 6), "median": round(float(m), 4)}
            for n, b, m in zip(names, beta, med)]
    return b0, beta, med, rows

def riley(phi=0.01403, parameters=16, r2=0.028, shrinkage=0.9):
    """Binary criteria from pmsampsize_bin, translated from the package source."""
    n1 = math.ceil(parameters / ((shrinkage - 1) * math.log(1 - (r2 / shrinkage))))
    e1 = n1 * phi
    ln_null = e1 * math.log(e1 / n1) + (n1 - e1) * math.log(1 - e1 / n1)
    max_r2 = 1 - math.exp(2 * ln_null / n1)
    nag = r2 / max_r2
    s2 = r2 / (r2 + 0.05 * max_r2)
    n2 = math.ceil(parameters / ((s2 - 1) * math.log(1 - (r2 / s2))))
    n3_pkg = math.ceil(((1.96 / 0.05) ** 2) * phi * (1 - phi))
    n3_tight = math.ceil(((1.96 / 0.005) ** 2) * phi * (1 - phi))
    return {
        "cox_snell_r2": r2,
        "max_r2": round(max_r2, 4),
        "nagelkerke_r2": round(nag, 4),
        "shrinkage_n": n1,
        "shrinkage_events": math.ceil(n1 * phi),
        "optimism_n": n2,
        "optimism_events": math.ceil(n2 * phi),
        "optimism_shrinkage": round(s2, 4),
        "prevalence_n_margin_0.05": n3_pkg,
        "prevalence_n_margin_0.005": n3_tight,
        "final_n": max(n1, n2, n3_pkg),
        "note": "Equations are those in pmsampsize::pmsampsize_bin. The R package was not executed.",
    }

result = {"riley": riley()}
print("riley", result["riley"], flush=True)

print("load", flush=True)
mimic = prep(read_sql("mimiciv31", _sql_block("MIMIC_SQL")))
eicu = prep(read_sql("eicu", _sql_block("EICU_SQL")))
y_m = mimic.y.to_numpy().astype(int)
y = eicu.y.to_numpy().astype(int)
M1 = ["sodium_last"]
M2 = ["sodium_last", "sodium_max"]
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
M4 = M3 + ["age", "sex_male", "potassium_min", "potassium_max", "creatinine_max", "bun_max",
           "bicarbonate_min", "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max",
           "platelets_min", "urine_ml"]

print("fit", flush=True)
models, pred = {}, {}
for name, cols in (("M1", M1), ("M2", M2), ("M3", M3), ("M4", M4)):
    m = logit().fit(mimic[cols], y_m)
    models[name] = m
    pred[name] = m.predict_proba(eicu[cols])[:, 1]
    print(name, round(roc_auc_score(y, pred[name]), 4), flush=True)

coefs = {}
for name, cols in (("M1", M1), ("M2", M2), ("M3", M3), ("M4", M4)):
    b0, beta, med, rows = raw_equation(models[name], cols)
    X = eicu[cols].copy()
    for j, c in enumerate(cols):
        X[c] = X[c].fillna(med[j])
    lp = b0 + X.to_numpy(dtype=float) @ beta
    p_eq = 1 / (1 + np.exp(-lp))
    gap = np.max(np.abs(p_eq - pred[name]))
    med_x = pd.DataFrame([dict(zip(cols, med))], columns=cols)
    p_med_model = float(models[name].predict_proba(med_x)[0, 1])
    p_med_eq = float(1 / (1 + np.exp(-(b0 + float(np.dot(beta, med))))))
    coefs[name] = {
        "intercept": round(float(b0), 6),
        "terms": rows,
        "max_abs_probability_gap": float(gap),
        "median_model": round(p_med_model, 6),
        "median_equation": round(p_med_eq, 6),
    }
    print(name, "gap", gap, "median", p_med_model, p_med_eq, flush=True)
result["coefficients"] = coefs

rng = np.random.default_rng(42)

def boot_delta(a, b, yy, n=1000, weights=None):
    vals = []
    nobs = len(yy)
    point = roc_auc_score(yy, a, sample_weight=weights) - roc_auc_score(yy, b, sample_weight=weights)
    for _ in range(n):
        s = rng.choice(nobs, size=nobs, replace=True)
        if yy[s].min() == yy[s].max():
            continue
        w = None if weights is None else weights[s]
        vals.append(roc_auc_score(yy[s], a[s], sample_weight=w) - roc_auc_score(yy[s], b[s], sample_weight=w))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"point": round(float(point), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

print("metric intervals M1 M2", flush=True)
intervals = {}
for name in ("M1", "M2"):
    p = pred[name]
    samples = [rng.choice(len(y), size=len(y), replace=True) for _ in range(400)]
    def collect(fn):
        vals = [fn(y[s], p[s]) for s in samples if y[s].min() != y[s].max()]
        return [round(float(x), 4) for x in np.quantile(vals, [0.025, 0.975])]
    slopes, icepts = [], []
    for s in samples:
        if y[s].min() == y[s].max():
            continue
        ice, sl, _ = joint_calib(y[s], p[s])
        slopes.append(sl)
        icepts.append(ice)
    intervals[name] = {
        "auroc": collect(roc_auc_score),
        "ap": collect(average_precision_score),
        "brier": [round(float(x), 5) for x in np.quantile(
            [brier_score_loss(y[s], p[s]) for s in samples if y[s].min() != y[s].max()], [0.025, 0.975])],
        "slope": [round(float(x), 3) for x in np.quantile(slopes, [0.025, 0.975])],
        "intercept": [round(float(x), 3) for x in np.quantile(icepts, [0.025, 0.975])],
    }
    print(name, intervals[name], flush=True)
result["intervals_m1_m2"] = intervals

print("delay 30 CI and first retest", flush=True)
labels = read_sql("eicu", """
SELECT p.stay_id,
       max(c.val) FILTER (WHERE c.hr>=30 AND c.hr<72 AND c.hr < pt.unitdischargeoffset/60.0
            AND c.val BETWEEN 100 AND 180) AS na30,
       count(c.val) FILTER (WHERE c.hr>=30 AND c.hr<72 AND c.hr < pt.unitdischargeoffset/60.0
            AND c.val BETWEEN 100 AND 180) AS n30,
       max(c.val) FILTER (WHERE c.hr>=24 AND c.hr<30 AND c.hr < pt.unitdischargeoffset/60.0
            AND c.val>=150 AND c.val<=180) AS early30,
       (array_agg(c.val ORDER BY c.hr) FILTER (WHERE c.hr>=24 AND c.hr<72
            AND c.hr < pt.unitdischargeoffset/60.0 AND c.val BETWEEN 100 AND 180))[1] AS first_val,
       count(c.val) FILTER (WHERE c.hr>=24 AND c.hr<72 AND c.hr < pt.unitdischargeoffset/60.0
            AND c.val BETWEEN 100 AND 180) AS n_win
FROM screen.paper_eicu p
JOIN patient pt ON pt.patientunitstayid=p.stay_id
JOIN screen.lab_core c ON c.stay_id=p.stay_id AND c.analyte='sodium'
WHERE pt.unitdischargeoffset > 24*60
GROUP BY p.stay_id
""")
lab = eicu[["stay_id", "y"]].merge(labels, on="stay_id", how="left")
sub30 = ((lab.n30.fillna(0) >= 1) & lab.early30.isna()).to_numpy()
yy30 = (lab.na30 >= 150).fillna(False).to_numpy().astype(int)
d30 = boot_delta(pred["M4"][sub30], pred["M3"][sub30], yy30[sub30], 1000)
d30.update({
    "n": int(sub30.sum()),
    "events": int(yy30[sub30].sum()),
    "m3": round(float(roc_auc_score(yy30[sub30], pred["M3"][sub30])), 3),
    "m4": round(float(roc_auc_score(yy30[sub30], pred["M4"][sub30])), 3),
})
events = lab.y.to_numpy() == 1
first_is_event = (lab.first_val >= 150) & events
later = ~((lab.first_val >= 150).fillna(False).to_numpy())
later_y = np.where(later, lab.y.to_numpy(), 0)
# Stays whose first in-window sodium is already >=150 are removed.
keep = later & lab.first_val.notna().to_numpy()
first = {
    "events": int(events.sum()),
    "first_draw_already_150": int(first_is_event.sum()),
    "fraction_of_events": round(float(first_is_event.sum() / events.sum()), 3),
    "remaining_n": int(keep.sum()),
    "remaining_events": int(lab.y.to_numpy()[keep].sum()),
}
fd = boot_delta(pred["M4"][keep], pred["M3"][keep], lab.y.to_numpy()[keep], 1000)
first["delta"] = fd
first["m3"] = round(float(roc_auc_score(lab.y.to_numpy()[keep], pred["M3"][keep])), 3)
first["m4"] = round(float(roc_auc_score(lab.y.to_numpy()[keep], pred["M4"][keep])), 3)
print("delay30", d30, flush=True)
print("first", first, flush=True)
result["delay30"] = d30
result["first_retest"] = first

print("ipw", flush=True)
ipw_src = read_sql("eicu", """
SELECT a.stay_id, a.age, a.sex_male,
       count(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) AS na24,
       max(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) AS sodium_max,
       (SELECT l2.val FROM screen.lab_core l2 WHERE l2.stay_id=a.stay_id AND l2.analyte='sodium'
          AND l2.hr>=0 AND l2.hr<24 AND l2.val BETWEEN 100 AND 180 ORDER BY l2.hr DESC LIMIT 1) AS sodium_last,
       24 - (SELECT l2.hr FROM screen.lab_core l2 WHERE l2.stay_id=a.stay_id AND l2.analyte='sodium'
          AND l2.hr>=0 AND l2.hr<24 AND l2.val BETWEEN 100 AND 180 ORDER BY l2.hr DESC LIMIT 1) AS hours_since_last,
       max(l.val) FILTER (WHERE l.analyte='creatinine' AND l.hr>=0 AND l.hr<24) AS creatinine_max,
       max(l.val) FILTER (WHERE l.analyte='bun' AND l.hr>=0 AND l.hr<24) AS bun_max,
       count(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=24 AND l.hr<72 AND l.val BETWEEN 100 AND 180
            AND l.hr < a.los_icu_hr) > 0 AS retested
FROM screen.adult_first a
JOIN screen.lab_core l ON l.stay_id=a.stay_id
WHERE a.los_icu_hr > 24
GROUP BY a.stay_id, a.age, a.sex_male, a.los_icu_hr
HAVING min(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) >= 135
   AND max(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) <= 145
   AND count(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) >= 1
""")
cols = ["age", "sex_male", "sodium_last", "sodium_max", "na24", "hours_since_last", "creatinine_max", "bun_max"]
ipw_src = ipw_src.dropna(subset=["sodium_last", "sodium_max", "age"])
X = ipw_src[cols].copy()
for c in cols:
    X[c] = X[c].fillna(X[c].median())
clf = LogisticRegression(max_iter=500).fit(X, ipw_src.retested.astype(int))
ps_raw = clf.predict_proba(X)[:, 1]
ps = np.clip(ps_raw, 0.05, 0.95)
pbar = float(ipw_src.retested.mean())
retested = ipw_src.retested.to_numpy().astype(bool)
w_all = np.where(retested, pbar / ps, 0.0)
merged = eicu.merge(ipw_src.assign(w=w_all)[["stay_id", "w"]], on="stay_id", how="left")
wt = merged.w.fillna(1).to_numpy()
ipw_delta = boot_delta(pred["M4"], pred["M3"], y, 1000, weights=wt)

def smd(x_w, w, x_ref):
    x_w = np.asarray(x_w, dtype=float)
    x_ref = np.asarray(x_ref, dtype=float)
    x_ref = x_ref[~np.isnan(x_ref)]
    ok = ~np.isnan(x_w)
    x_w, w = x_w[ok], np.asarray(w, dtype=float)[ok]
    mw = np.average(x_w, weights=w)
    mr = x_ref.mean()
    sw = np.sqrt(np.average((x_w - mw) ** 2, weights=w))
    sr = x_ref.std(ddof=1)
    return float((mw - mr) / np.sqrt((sw ** 2 + sr ** 2) / 2))

smds = {}
full = X
ret = X.loc[retested]
ww = w_all[retested]
for c in cols:
    before = smd(ret[c], np.ones(len(ret)), full[c])
    after = smd(ret[c], ww, full[c])
    smds[c] = {"before": round(before, 3), "after": round(after, 3)}
result["ipw"] = {"delta": ipw_delta, "smd": smds,
                 "max_abs_smd_before": round(max(abs(v["before"]) for v in smds.values()), 3),
                 "max_abs_smd_after": round(max(abs(v["after"]) for v in smds.values()), 3)}
print("ipw", result["ipw"]["delta"], "smd", result["ipw"]["max_abs_smd_before"], result["ipw"]["max_abs_smd_after"], flush=True)

print("flow", flush=True)
flow_m = read_sql("mimiciv31", """
WITH base AS (
  SELECT a.stay_id,
         (i.outtime > i.intime + interval '24 hours') AS still24,
         EXTRACT(EPOCH FROM (i.outtime - i.intime))/3600.0 AS los
  FROM screen.adult_first a
  JOIN mimiciv_icu.icustays i ON i.stay_id = a.stay_id
), chem AS (
  SELECT stay_id,
         count(*) FILTER (WHERE hr>=0 AND hr<24 AND sodium BETWEEN 100 AND 180) AS n24,
         min(sodium) FILTER (WHERE hr>=0 AND hr<24 AND sodium BETWEEN 100 AND 180) AS mn,
         max(sodium) FILTER (WHERE hr>=0 AND hr<24 AND sodium BETWEEN 100 AND 180) AS mx
  FROM screen.chem GROUP BY stay_id
), outc AS (
  SELECT c.stay_id, count(*) AS n_out
  FROM screen.chem c
  JOIN base b ON b.stay_id = c.stay_id
  WHERE c.hr>=24 AND c.hr<72 AND c.hr < b.los AND c.sodium BETWEEN 100 AND 180
  GROUP BY c.stay_id
)
SELECT count(*) AS adult_first,
       count(*) FILTER (WHERE still24) AS still_24,
       count(*) FILTER (WHERE still24 AND COALESCE(n24,0) >= 1) AS has_sodium,
       count(*) FILTER (WHERE still24 AND n24 >= 1 AND mn >= 135 AND mx <= 145) AS normal_band,
       count(*) FILTER (WHERE still24 AND n24 >= 1 AND mn >= 135 AND mx <= 145 AND COALESCE(n_out,0) >= 1) AS analysis
FROM base
LEFT JOIN chem USING (stay_id)
LEFT JOIN outc USING (stay_id)
""")
flow_e = read_sql("eicu", """
WITH base AS (
  SELECT a.stay_id, (a.los_icu_hr > 24) AS still24, a.los_icu_hr AS los
  FROM screen.adult_first a
), lab AS (
  SELECT l.stay_id,
         count(*) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) AS n24,
         min(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) AS mn,
         max(l.val) FILTER (WHERE l.analyte='sodium' AND l.hr>=0 AND l.hr<24 AND l.val BETWEEN 100 AND 180) AS mx,
         count(*) FILTER (WHERE l.analyte='sodium' AND l.hr>=24 AND l.hr<72 AND l.hr < b.los
                          AND l.val BETWEEN 100 AND 180) AS n_out
  FROM screen.lab_core l
  JOIN base b ON b.stay_id = l.stay_id
  GROUP BY l.stay_id
)
SELECT count(*) AS adult_first,
       count(*) FILTER (WHERE still24) AS still_24,
       count(*) FILTER (WHERE still24 AND COALESCE(n24,0) >= 1) AS has_sodium,
       count(*) FILTER (WHERE still24 AND n24 >= 1 AND mn >= 135 AND mx <= 145) AS normal_band,
       count(*) FILTER (WHERE still24 AND n24 >= 1 AND mn >= 135 AND mx <= 145 AND COALESCE(n_out,0) >= 1) AS analysis
FROM base LEFT JOIN lab USING (stay_id)
""")
result["flow"] = {"mimic": {k: int(flow_m.iloc[0][k]) for k in flow_m.columns},
                  "eicu": {k: int(flow_e.iloc[0][k]) for k in flow_e.columns}}
print("flow", result["flow"], flush=True)

print("sicdb", flush=True)
H24, H72 = 24 * 3600, 72 * 3600
sic = pd.read_csv(OUT / "sicdb_cohort.csv")
sic = sic[(sic.icu_seconds > H24) & (sic.na_n >= 1) & (sic.sodium_min >= 135) & (sic.sodium_max <= 145)].copy()
stay = dict(zip(sic.stay_id.astype(int), sic.icu_seconds.to_numpy()))
pos = {int(s): i for i, s in enumerate(sic.stay_id.astype(int))}
n = len(sic)
na_max = np.full(n, -np.inf)
na_n = np.zeros(n, np.int32)
with gzip.open(r"F:\SICDB\laboratory.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
    f.readline()
    for line in f:
        parts = line.split(",", 5)
        if len(parts) < 5 or parts[2] != "469":
            continue
        case = int(parts[1])
        i = pos.get(case)
        if i is None:
            continue
        off = int(parts[3])
        val = float(parts[4])
        if not (100 <= val <= 180):
            continue
        if H24 <= off < H72 and off < stay[case]:
            na_n[i] += 1
            if val > na_max[i]:
                na_max[i] = val
sic = sic.loc[na_n >= 1].copy()
na_max = na_max[na_n >= 1]
sic["urine_ml"] = clean_urine(sic["urine_ml"])
sic["sodium_rise"] = sic.sodium_last - sic.sodium_min
ys = (na_max >= 150).astype(int)
print("sic", len(sic), int(ys.sum()), flush=True)
sic_pred = {}
for name, cols in (("M3", M3), ("M4", M4)):
    sic_pred[name] = models[name].predict_proba(sic[cols])[:, 1]
sic_delta = boot_delta(sic_pred["M4"], sic_pred["M3"], ys, 2000)
sic_delta["n"] = int(len(sic))
sic_delta["events"] = int(ys.sum())
sic_delta["m3"] = round(float(roc_auc_score(ys, sic_pred["M3"])), 4)
sic_delta["m4"] = round(float(roc_auc_score(ys, sic_pred["M4"])), 4)
miss_cols = M4
sic_miss = {c: round(float(sic[c].isna().mean()), 4) for c in miss_cols}
print("sic delta", sic_delta, flush=True)
result["sicdb"] = {"delta": sic_delta, "missing": sic_miss}

(OUT / "continue_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print("wrote", flush=True)
