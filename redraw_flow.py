"""Flow diagram from the adult first-stay cohort through the analysis set."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(8.4, 6.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 108)
ax.axis("off")
NAVY, GREY, PALE = "#1f4e79", "#5c6770", "#e8f0f7"

def box(x, y, w, h, text, fc="white", ec=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                facecolor=fc, edgecolor=ec, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.4, color="#1a1a1a", linespacing=1.25)

def arrow(x, y1, y2):
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7))

ax.text(27, 101, "MIMIC-IV", ha="center", fontsize=10, fontweight="bold", color=NAVY)
ax.text(73, 101, "eICU-CRD", ha="center", fontsize=10, fontweight="bold", color=NAVY)

rows = [
    (84, "Adults, first ICU stay\nn = 85,242", "Adults, first ICU stay\nn = 157,883", "white"),
    (70, "Still in the ICU at 24 h\nn = 67,222\nLeft earlier: 18,020", "Still in the ICU at 24 h\nn = 110,161\nLeft earlier: 47,722", PALE),
    (56, "At least one first-day sodium\nn = 66,169\nNo sodium: 1,053", "At least one first-day sodium\nn = 101,084\nNo sodium: 9,077", PALE),
    (42, "Every first-day sodium 135–145\nn = 46,473\nOutside that band: 19,696", "Every first-day sodium 135–145\nn = 72,188\nOutside that band: 28,896", PALE),
    (28, "Sodium measured in the ICU\nat 24–72 h\nn = 34,930\nNot retested: 11,543", "Sodium measured in the ICU\nat 24–72 h\nn = 52,130\nNot retested: 20,058", "white"),
    (14, "Sodium ≥150 mmol/L\nn = 490 (1.4%)\nStayed <150: 34,440", "Sodium ≥150 mmol/L\nn = 807 (1.5%)\nStayed <150: 51,323", "white"),
]
for y, left, right, fc in rows:
    box(8, y, 38, 12, left, fc=fc)
    box(54, y, 38, 12, right, fc=fc)
for x in (27, 73):
    for bottom, top in ((84, 82), (70, 68), (56, 54), (42, 40), (28, 26)):
        arrow(x, bottom, top)

fig.tight_layout()
out = Path(__file__).resolve().parent / "icu150_figures" / "figure1_flow.png"
fig.savefig(out, dpi=200)
print(out)
