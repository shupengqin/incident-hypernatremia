"""Publication-sized figures: full-width flow, forests, calibration, and operating points."""
import os
os.environ.setdefault("PGPASSWORD", "local")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_linear_model import GLM
from operating_point import clean_urine, read_sql

OUT = Path(__file__).resolve().parent / "icu150_figures"
OUT.mkdir(exist_ok=True)
NAVY, AMBER, INK, GRID = "#1B4F72", "#B86E24", "#1A1A1A", "#D9D9D9"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def panel(ax, letter):
    ax.text(-0.08, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")

# ----- Figure 1: boxes fill the canvas -----
fig = plt.figure(figsize=(7.2, 6.15))
ax = fig.add_axes([0.012, 0.012, 0.976, 0.90])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
fig.text(0.26, 0.955, "MIMIC-IV", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY)
fig.text(0.74, 0.955, "eICU-CRD", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY)

def box(x, y, w, h, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.6",
                                facecolor=fc, edgecolor=NAVY, linewidth=0.9, mutation_aspect=0.6))
    ax.text(x + w / 2, y + h / 2, lines, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.28)

def down(x, y_top, y_bot):
    ax.annotate("", xy=(x, y_bot + 0.4), xytext=(x, y_top - 0.15),
                arrowprops=dict(arrowstyle="-|>", color="#5C6770", lw=0.9, mutation_scale=9))

steps = [
    (84.2, "First ICU stay of the admission\n85,242", "First ICU visit of the hospital stay\n157,883", "white"),
    (68.2, "Still in ICU at 24 h: 67,222\nLeft earlier: 18,020", "Still in ICU at 24 h: 110,161\nLeft earlier: 47,722", "#EAF2F8"),
    (52.2, "First-day sodium: 66,169\nNo sodium: 1,053", "First-day sodium: 101,084\nNo sodium: 9,077", "#EAF2F8"),
    (36.2, "Sodium 135–145: 46,473\nOutside band: 19,696", "Sodium 135–145: 72,188\nOutside band: 28,896", "#EAF2F8"),
    (20.2, "Retested at 24–72 h: 34,930\nNot retested: 11,543", "Retested at 24–72 h: 52,130\nNot retested: 20,058", "white"),
    (4.2, "≥150 mmol/L: 490 (1.4%)\nNo sodium ≥150 recorded: 34,440", "≥150 mmol/L: 807 (1.5%)\nNo sodium ≥150 recorded: 51,323", "white"),
]
for y, left, right, fc in steps:
    box(1.2, y, 46.6, 13.2, left, fc)
    box(52.2, y, 46.6, 13.2, right, fc)
for x in (24.5, 75.5):
    for y in (84.2, 68.2, 52.2, 36.2, 20.2):
        down(x, y, y - 2.8)
fig.savefig(OUT / "figure1_flow.png", dpi=320)
plt.close()

# ----- Figure 2: three horizontal forests, no empty lollipops -----
fig, axes = plt.subplots(1, 3, figsize=(7.8, 4.45), constrained_layout=True,
                       gridspec_kw={"width_ratios": [1.15, 0.95, 1.55]})

def forest(ax, labels, est, lo, hi, xlim, title, color, xlabel):
    y = np.arange(len(labels))[::-1]
    ax.errorbar(est, y, xerr=[np.array(est) - np.array(lo), np.array(hi) - np.array(est)],
                fmt="o", color=color, ecolor=color, elinewidth=1.1, capsize=2.5, ms=4.5, zorder=3)
    if xlim[0] < 0:
        ax.axvline(0, color="#666666", lw=0.7, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=4)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)

ax = axes[0]
forest(ax,
       ["M1  Last sodium", "M2  + maximum", "M3  + difference", "M4  + clinical", "M5  XGBoost"],
       [0.788, 0.792, 0.804, 0.828, 0.824],
       [0.773, 0.777, 0.789, 0.815, 0.810],
       [0.803, 0.806, 0.818, 0.841, 0.838],
       (0.76, 0.86), "A   External AUROC", NAVY, "AUROC")

ax = axes[1]
forest(ax,
       ["M2 − M1", "M3 − M2", "M4 − M3", "M5 − M4"],
       [0.004, 0.012, 0.025, -0.004],
       [0.001, 0.006, 0.016, -0.012],
       [0.007, 0.018, 0.034, 0.004],
       (-0.02, 0.045), "B   Nested increments", AMBER, "Difference")
ax.axvline(0, color="#666666", lw=0.7)

ax = axes[2]
forest(ax,
       ["Primary", "Quadratic term", "Count and time", "Full vs sodium XGBoost", "Retest weights",
        "No baseline therapy", "After hour 30", "After hour 36", "First sodium <150", "Urine retained", "SICdb"],
       [0.025, 0.025, 0.025, 0.028, 0.022, 0.029, 0.029, 0.029, 0.028, 0.025, 0.007],
       [0.016, 0.016, 0.016, 0.017, 0.013, 0.021, 0.019, 0.018, 0.017, 0.016, -0.021],
       [0.034, 0.034, 0.034, 0.042, 0.030, 0.038, 0.039, 0.039, 0.038, 0.033, 0.038],
       (-0.03, 0.050), "C   Sensitivity analyses", NAVY, "Difference in AUROC")
ax.axvline(0, color="#666666", lw=0.7)
fig.savefig(OUT / "figure2_increment.png", dpi=320)
plt.close()

# ----- data for calibration and decision curve -----
def prep(df):
    df = df.copy()
    df["urine_ml"] = clean_urine(df["urine_ml"])
    df["sodium_rise"] = df.sodium_last - df.sodium_min
    df["y"] = (df.na_max >= 150).astype(int)
    return df

root = Path(__file__).resolve().parent
text = (root / "finish_submission.py").read_text(encoding="utf-8")
print("load", flush=True)
mimic = prep(read_sql("mimiciv31", text.split('MIMIC_SQL = """')[1].split('"""')[0]))
eicu = prep(read_sql("eicu", text.split('EICU_SQL = """')[1].split('"""')[0]))
y_m = mimic.y.to_numpy().astype(int)
y = eicu.y.to_numpy().astype(int)
M3 = ["sodium_last", "sodium_max", "sodium_rise"]
M4 = M3 + ["age", "sex_male", "potassium_min", "potassium_max", "creatinine_max", "bun_max",
           "bicarbonate_min", "glucose_min", "glucose_max", "hemoglobin_min", "wbc_max",
           "platelets_min", "urine_ml"]

def fit(cols):
    model = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000))])
    return model.fit(mimic[cols], y_m).predict_proba(eicu[cols])[:, 1]

p3, p4 = fit(M3), fit(M4)

def smooth(p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6))
    model = GLM(y, sm.add_constant(np.column_stack([lp, lp ** 2])), family=Binomial()).fit()
    grid = np.linspace(0.002, 0.075, 60)
    lg = np.log(grid / (1 - grid))
    return grid, model.predict(sm.add_constant(np.column_stack([lg, lg ** 2])))

def groups(p, n=8):
    order = np.array_split(np.argsort(p), n)
    return np.array([p[b].mean() for b in order]), np.array([y[b].mean() for b in order])

def nb(p, t):
    pred = p >= t
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    return tp / len(y) - fp / len(y) * (t / (1 - t))

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85))
fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.20, wspace=0.38)
lim = 0.08
ax = axes[0]
rng = np.random.default_rng(11)
for p, color, name in ((p3, NAVY, "M3"), (p4, AMBER, "M4")):
    gx, gy = groups(p)
    g, s = smooth(p)
    if name == "M4":
        band = []
        for _ in range(150):
            idx = rng.choice(len(y), size=len(y), replace=True)
            bb = np.array_split(np.argsort(p[idx]), 8)
            band.append([y[idx][b].mean() if len(b) else np.nan for b in bb])
        band = np.array(band)
        ax.fill_between(gx, np.nanquantile(band, 0.025, 0), np.nanquantile(band, 0.975, 0),
                        color=AMBER, alpha=0.18, linewidth=0, zorder=1)
        rug = rng.choice(p, size=400, replace=False)
        ax.plot(rug, np.full(len(rug), -0.003), "|", color="#7F8C8D", ms=4, alpha=0.45)
    ax.plot(gx, gy, "o", color=color, ms=3.5, label=f"{name} grouped", zorder=3)
    ax.plot(g, s, color=color, lw=1.3, label=f"{name} smooth", zorder=2)
ax.plot([0, lim], [0, lim], color="#888888", ls="--", lw=0.7)
ax.set_xlim(0, lim)
ax.set_ylim(-0.006, lim)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Predicted probability")
ax.set_ylabel("Observed frequency")
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.set_title("A   Calibration", loc="left", fontsize=10, fontweight="bold", pad=4)

ax = axes[1]
phi = float(y.mean())
ts = np.linspace(0.005, 0.05, 40)
ax.plot(ts, [phi - (1 - phi) * (t / (1 - t)) for t in ts], color="#7F8C8D", lw=1.1, label="Alert all")
ax.axhline(0, color="#666666", lw=0.7, ls="--", label="Alert none")
ax.plot(ts, [nb(p3, t) for t in ts], color=NAVY, lw=1.4, label="M3")
ax.plot(ts, [nb(p4, t) for t in ts], color=AMBER, lw=1.4, label="M4")
ax.set_xlim(0.005, 0.05)
ax.set_ylim(-0.02, 0.014)
ax.set_xlabel("Risk threshold")
ax.set_ylabel("Net benefit")
ax.legend(frameon=False, fontsize=7)
ax.set_title("B   Decision curve", loc="left", fontsize=10, fontweight="bold", pad=4)

ax = axes[2]
thr = np.array([1, 2, 3, 5])
delta = np.array([0.4, 0.7, 0.8, 1.1])
lo = np.array([0.0, 0.2, 0.3, 0.6])
hi = np.array([0.7, 1.1, 1.2, 1.5])
ax.bar(thr, delta, width=0.7, color=AMBER, zorder=2)
ax.errorbar(thr, delta, yerr=[delta - lo, hi - delta], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5, zorder=3)
ax.set_xticks(thr)
ax.set_xlabel("Risk threshold (%)")
ax.set_ylabel("Incremental net benefit per 1,000 ICU stays")
ax.set_ylim(0, 1.8)
ax.set_title("C   M4 minus M3", loc="left", fontsize=10, fontweight="bold", pad=4)
fig.savefig(OUT / "figure3_calibration.png", dpi=320)
plt.close()

# ----- Figure 4: operating characteristics, three filled panels -----
thr = np.array([1, 2, 3, 5])
sens = np.array([85.0, 67.4, 51.4, 32.2])
spec = np.array([62.9, 82.7, 90.1, 95.8])
ppv = np.array([3.5, 5.8, 7.5, 10.8])
alerts = np.array([378, 181.2, 105.5, 46.3])
detected = np.array([13.2, 10.4, 8.0, 5.0])
missed = np.array([2.3, 5.0, 7.5, 10.5])
x = np.arange(len(thr))
w = 0.36

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85))
fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.20, wspace=0.38)

ax = axes[0]
ax.plot(thr, sens, "o-", color=NAVY, lw=1.5, ms=5.5, label="Sensitivity")
ax.plot(thr, spec, "s-", color=AMBER, lw=1.5, ms=5.5, label="Specificity")
ax.set_xticks(thr)
ax.set_ylim(0, 108)
ax.set_xlabel("Risk threshold (%)")
ax.set_ylabel("Percent")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("A   Classification", loc="left", fontsize=10, fontweight="bold", pad=4)

ax = axes[1]
bars = ax.bar(thr, alerts, width=0.65, color=NAVY)
for rect, val in zip(bars, alerts):
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 8, f"{val:.0f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(thr)
ax.set_ylim(0, 460)
ax.set_xlabel("Risk threshold (%)")
ax.set_ylabel("Alerts per 1,000 ICU stays")
ax.set_title("B   Alerts", loc="left", fontsize=10, fontweight="bold", pad=4)

ax = axes[2]
x = np.arange(len(thr))
w = 0.36
ax.bar(x - w / 2, detected, w, color=NAVY, label="Detected")
ax.bar(x + w / 2, missed, w, color="#E6D3BE", edgecolor=AMBER, linewidth=0.6, label="Missed")
ax.set_xticks(x)
ax.set_xticklabels([f"{t}%" for t in thr])
ax.set_ylabel("Events per 1,000 ICU stays")
ax.legend(frameon=False, fontsize=8)
ax.set_title("C   Detected or missed", loc="left", fontsize=10, fontweight="bold", pad=4)
for a in axes:
    a.set_axisbelow(True)
    a.grid(axis="y", color=GRID, lw=0.5)
fig.savefig(OUT / "figure4_dca.png", dpi=320)
plt.close()
print("saved")
