# -*- coding: utf-8 -*-
# --- repository paths (override with environment variables) ---
import os
ROOT = os.environ.get("PPI_MG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.environ.get("PPI_MG_RESULTS", os.path.join(ROOT, "results"))
FIGURES = os.environ.get("PPI_MG_FIGURES", os.path.join(ROOT, "figures"))
# ------------------------------------------------------------
"""125: Figure 7 - unit type and clinical subgroup forest plots (revision 2)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = RESULTS
OUTF = FIGURES
os.makedirs(OUTF, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.linewidth": 0.8})
RED, BLUE, GREY = "#C0392B", "#2860A8", "#8E8E8E"
with open(os.path.join(RES, "revise2_models.json"), encoding="utf-8") as fh:
    d = json.load(fh)

units = ["MICU", "MICU/SICU", "SICU", "Cardiac", "Neuro"]
ulab = {"MICU": "Medical ICU", "MICU/SICU": "Medical/surgical ICU", "SICU": "Surgical ICU",
        "Cardiac": "Cardiac ICU", "Neuro": "Neurological ICU"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 4.5), gridspec_kw={"width_ratios": [1.0, 1.0]})

# ---------------- panel a ----------------
ys = np.arange(len(units))[::-1]
for i, u in enumerate(units):
    a = d["mimic"]["unit_strata"][u]
    b = d["mimic"]["unit_strata_first"][u]
    y = ys[i]
    ax1.plot([a["CI"][0], a["CI"][1]], [y, y], color=RED, lw=1.2)
    ax1.plot(a["OR"], y, "o", ms=5.2, color=RED, zorder=3,
             label="Nadir (primary)" if i == 0 else None)
    ax1.plot([b["CI"][0], b["CI"][1]], [y - 0.22, y - 0.22], color=RED, lw=1.0, alpha=0.55)
    ax1.plot(b["OR"], y - 0.22, "o", ms=4.6, mfc="white", mec=RED, mew=1.1, zorder=3,
             label="First post-baseline" if i == 0 else None)
ax1.axvline(1.0, color="black", lw=0.8)
ax1.axvline(1.29, color=GREY, ls=":", lw=0.9)
ax1.set_xscale("log")
ax1.set_xlim(0.80, 2.50)
ax1.set_xticks([0.8, 1.0, 1.25, 1.5, 2.0, 2.4])
ax1.set_xticklabels(["0.8", "1.0", "1.25", "1.5", "2.0", "2.4"])
ax1.set_yticks(ys)
ax1.set_yticklabels([
    "%s\n%s (%d%% PPI)" % (
        ulab[u],
        format(d["mimic"]["unit_strata"][u]["n"], ","),
        round(100.0 * d["mimic"]["unit_strata"][u]["ppi"] / d["mimic"]["unit_strata"][u]["n"]),
    )
    for u in units], fontsize=7.2)
ax1.set_ylim(-0.68, len(units) - 0.15)
ax1.set_xlabel("Odds ratio (PPI vs H2RA)", fontsize=8.0)
ax1.set_title("a  ICU unit type (MIMIC-IV)", fontsize=9.0, loc="left", fontweight="bold")
ax1.legend(loc="upper right", bbox_to_anchor=(1.03, 1.01), frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.92, fontsize=6.5, handletextpad=0.3, borderaxespad=0.15)
ax1.text(1.36, -0.52, "P interaction <0.001", fontsize=6.8, color="0.3")
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# ---------------- panel b (data-driven from revise2_models.json) ----------------
ps = d["mimic"]["pop_strata"]
row_specs = [
    ("Intestinal resection/ostomy", ps["intestinal_surgery"]["1"]),
    ("IBD", ps["ibd"]["1"]),
    ("IBD, no malnutrition", ps["ibd_without_malnutrition"]["1"]),
    ("No NG decompression", ps["ng_decompression"]["none"]),
    ("NG output <500 mL", ps["ng_decompression"]["low"]),
    ("NG output \u2265500 mL", ps["ng_decompression"]["high"]),
    ("Order before ICU", ps["first_order_before_icu"]["1"]),
    ("Order in ICU", ps["first_order_before_icu"]["0"]),
]
rows = [(f"{lbl} (n={rec['n']:,})", rec["OR"], rec["CI"][0], rec["CI"][1]) for lbl, rec in row_specs]
ys2 = np.arange(len(rows))[::-1]
for i, (lab, o, lo, hi) in enumerate(rows):
    y = ys2[i]
    ax2.plot([lo, hi], [y, y], color=BLUE, lw=1.2)
    ax2.plot(o, y, "s", ms=4.6, color=BLUE, zorder=3)
ax2.axvline(1.0, color="black", lw=0.8)
ax2.axvline(1.29, color=GREY, ls=":", lw=0.9)
ax2.set_xscale("log")
ax2.set_xlim(0.70, 2.15)
ax2.set_xticks([0.8, 1.0, 1.25, 1.5, 2.0])
ax2.set_xticklabels(["0.8", "1.0", "1.25", "1.5", "2.0"])
ax2.set_yticks(ys2)
ax2.set_yticklabels([r[0] for r in rows], fontsize=7.2)
ax2.set_ylim(-0.6, len(rows) - 0.4)
ax2.set_xlabel("Odds ratio (PPI vs H2RA)", fontsize=8.0)
ax2.set_title("b  Clinical subgroups", fontsize=9.0, loc="left", fontweight="bold")
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(OUTF, "F7_subgroups.png"), dpi=300)
plt.close(fig)
print("F7 saved")
