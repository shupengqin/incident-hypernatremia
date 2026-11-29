"""Patient-grouped internal validation and patient-cluster external intervals."""
import json
import os
os.environ.setdefault("PGPASSWORD", "local")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from operating_point import clean_urine, read_sql, xgb
from sicdb_external import joint_calib

def prep(df):
    df = df.copy()
    df["urine_ml"] = clean_urine(df["urine_ml"])
    df["sodium_rise"] = df.sodium_last - df.sodium_min
    df["y"] = (df.na_max >= 150).astype(int)
    return df

text = Path(r"F:\MIMIC\direction_screen\hypernatremia\finish_submission.py").read_text(encoding="utf-8")
msql = text.split('MIMIC_SQL = """')[1].split('"""')[0].replace(
    "SELECT p.stay_id,", "SELECT p.stay_id, i.subject_id,", 1)
esql = text.split('EICU_SQL = """')[1].split('"""')[0].replace(
    "SELECT p.stay_id, pt.hospitalid,", "SELECT p.stay_id, pt.hospitalid, pt.uniquepid,", 1)
print("load", flush=True)
mimic, eicu = prep(read_sql("mimiciv31", msql)), prep(read_sql("eicu", esql))
y_m = mimic.y.to_numpy().astype(int)
y = eicu.y.to_numpy().astype(int)
M1, M2 = ["sodium_last"], ["sodium_last", "sodium_max"]
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
M4 = M3 + ["age", "sex_male", "potassium_min", "potassium_max", "creatinine_max", "bun_max",
           "bicarbonate_min", "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max",
           "platelets_min", "urine_ml"]

def logit():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000))])

print("group cv", flush=True)
gkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
internal = {}
for name, cols, maker in (("M1", M1, logit), ("M2", M2, logit), ("M3", M3, logit),
                           ("M4", M4, logit), ("M5", M4, xgb)):
    oof = np.zeros(len(mimic))
    for tr, te in gkf.split(mimic, y_m, groups=mimic.subject_id):
        model = maker().fit(mimic.iloc[tr][cols], y_m[tr])
        oof[te] = model.predict_proba(mimic.iloc[te][cols])[:, 1]
    internal[name] = round(float(roc_auc_score(y_m, oof)), 3)
    print(name, internal[name], flush=True)

print("fit locked", flush=True)
pred = {}
for name, cols, maker in (("M1", M1, logit), ("M2", M2, logit), ("M3", M3, logit),
                           ("M4", M4, logit), ("M5", M4, xgb)):
    pred[name] = maker().fit(mimic[cols], y_m).predict_proba(eicu[cols])[:, 1]

rng = np.random.default_rng(42)
patients = eicu.uniquepid.to_numpy()
uniq = pd.unique(patients)
groups = {u: np.flatnonzero(patients == u) for u in uniq}
samples = []
for _ in range(1000):
    draw = rng.choice(uniq, size=len(uniq), replace=True)
    samples.append(np.concatenate([groups[u] for u in draw]))

def ci(vals, nd=4):
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [round(float(lo), nd), round(float(hi), nd)]

out = {"internal_group": internal}
print("bootstrap metrics", flush=True)
for name in ("M1", "M2", "M3", "M4", "M5"):
    p = pred[name]
    aucs, aps, brs = [], [], []
    for s in samples:
        if y[s].min() == y[s].max():
            continue
        aucs.append(roc_auc_score(y[s], p[s]))
        aps.append(average_precision_score(y[s], p[s]))
        brs.append(brier_score_loss(y[s], p[s]))
    out[name] = {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auroc_ci": ci(aucs),
        "ap": round(float(average_precision_score(y, p)), 4),
        "ap_ci": ci(aps),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "brier_ci": ci(brs, 5),
    }
    print(name, out[name]["auroc_ci"], out[name]["ap_ci"], out[name]["brier_ci"], flush=True)

def delta(a, b, fn):
    point = fn(y, a) - fn(y, b)
    vals = []
    for s in samples:
        if y[s].min() == y[s].max():
            continue
        vals.append(fn(y[s], a[s]) - fn(y[s], b[s]))
    return {"point": round(float(point), 5), "ci": ci(vals, 5)}

out["d_auroc_M4_M3"] = delta(pred["M4"], pred["M3"], roc_auc_score)
out["d_auroc_M5_M4"] = delta(pred["M5"], pred["M4"], roc_auc_score)
out["d_ap_M4_M3"] = delta(pred["M4"], pred["M3"], average_precision_score)
out["d_ap_M5_M4"] = delta(pred["M5"], pred["M4"], average_precision_score)
out["d_brier_M4_M3"] = delta(pred["M4"], pred["M3"], brier_score_loss)
out["d_brier_M5_M4"] = delta(pred["M5"], pred["M4"], brier_score_loss)
print("deltas", {k: out[k] for k in out if k.startswith("d_")}, flush=True)

print("calibration", flush=True)
for name in ("M3", "M4", "M5"):
    p = pred[name]
    slopes, icepts = [], []
    for s in samples[:400]:
        if y[s].min() == y[s].max():
            continue
        ice, sl, _ = joint_calib(y[s], p[s])
        slopes.append(sl)
        icepts.append(ice)
    ice, sl, _ = joint_calib(y, p)
    out[name]["slope"] = round(float(sl), 3)
    out[name]["slope_ci"] = ci(slopes, 3)
    out[name]["intercept"] = round(float(ice), 3)
    out[name]["intercept_ci"] = ci(icepts, 3)
    print(name, out[name]["slope_ci"], out[name]["intercept_ci"], flush=True)

def nb(p, t, yy):
    pred_pos = p >= t
    tp = np.sum(pred_pos & (yy == 1))
    fp = np.sum(pred_pos & (yy == 0))
    return tp / len(yy) - fp / len(yy) * (t / (1 - t))

nb_out = {}
for t in (0.01, 0.02, 0.03, 0.05):
    point = nb(pred["M4"], t, y) - nb(pred["M3"], t, y)
    vals = [nb(pred["M4"][s], t, y[s]) - nb(pred["M3"][s], t, y[s]) for s in samples if len(s) > 50]
    nb_out[str(t)] = {"point": round(float(point), 4), "ci": ci(vals, 4)}
out["nb_delta"] = nb_out
print("nb", nb_out, flush=True)
Path(r"F:\MIMIC\direction_screen\hypernatremia\patient_group_result.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8")
print("wrote", flush=True)
