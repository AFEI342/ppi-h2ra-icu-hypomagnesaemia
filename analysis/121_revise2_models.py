# -*- coding: utf-8 -*-
# --- repository paths (override with environment variables) ---
import os
ROOT = os.environ.get("PPI_MG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("PPI_MG_DATA", os.path.join(ROOT, "data"))
RESULTS = os.environ.get("PPI_MG_RESULTS", os.path.join(ROOT, "results"))
# ------------------------------------------------------------
"""121 (REVISION 2): unit-level and population-level analyses for reviewer comment R2.3,
plus the quantitative bridge between the small mean magnesium difference and
the larger difference in threshold-defined hypomagnesaemia.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = DATA
RES = RESULTS

COMEDS = ["furo", "thiazide", "mra", "aminoglycoside", "amphotericin", "cnimod", "digoxin"]
COMORB = ["ckd", "esrd_dialysis", "diabetes", "hf", "htn", "cirrhosis", "gi_ulcer_bleed", "cancer",
          "sepsis", "diarrhea", "malnutrition", "af_arrhythmia", "copd", "alcohol"]
COV_TZ = (["age", "female", "emergency", "mg_base", "logcre"] + COMORB +
          ["pre0_" + k for k in COMEDS] + ["adm_year"])


def orci(m, term="treat"):
    o = float(np.exp(m.params[term]))
    ci = np.exp(m.conf_int().loc[term])
    return round(o, 2), [round(float(ci[0]), 2), round(float(ci[1]), 2)], float(m.pvalues[term])


def wfit(d, cols, y="hypo", wcol="w_tr"):
    return sm.GLM(d[y], sm.add_constant(d[cols].astype(float)), family=sm.families.Binomial(),
                  freq_weights=d[wcol]).fit(cov_type="HC0")


def iptw_frame(d, cov):
    d = d.copy()
    keep = []
    for c in cov:
        v = d[c]
        if v.nunique() < 2:
            continue
        if v.dtype.kind in "if" and v.dropna().isin([0, 1]).all() and min(v.sum(), (1 - v).sum()) < 10:
            continue
        keep.append(c)
    X = sm.add_constant(d[keep].astype(float))
    ps = sm.Logit(d["treat"], X).fit(disp=0).predict(X)
    d["ps"] = ps
    p_tr = d["treat"].mean()
    w = np.where(d["treat"] == 1, p_tr / ps, (1 - p_tr) / (1 - ps))
    d["w_tr"] = np.clip(w, *np.quantile(w, [0.01, 0.99]))
    return d


# ================= MIMIC =================
def wted_or_sub(sub, label="", y="hypo"):
    """PS re-estimated within the stratum (as in the revision-1 gradient analyses)."""
    d = sub.copy()
    if len(d) < 200 or d["treat"].nunique() < 2 or d[y].sum() < 10:
        return None
    d = iptw_frame(d, COV_TZ)
    o, ci, p = orci(wfit(d, ["treat"], y=y))
    return {"n": int(len(d)), "ppi": int(d.treat.sum()), "events": int(d[y].sum()),
            "OR": o, "CI": ci, "p": round(p, 4)}


q = pd.read_parquet(os.path.join(OUT, "revise2_mimic.parquet"))
q = q[q["hypo"].notna()].copy()
q["logcre"] = np.log(q["cre_base_rev"].clip(0.2, 20))
q = q.dropna(subset=["hypo"] + COV_TZ).copy()
q = iptw_frame(q, COV_TZ)
print("MIMIC n=%d, treated=%d, events=%d" % (len(q), q.treat.sum(), q.hypo.sum()))

out = {"mimic": {}}
out["mimic"]["primary"] = dict(zip(["OR", "CI", "p"], orci(wfit(q, ["treat"]))))


# weighted absolute risk and crude risk
def wprev(d, g):
    return float(np.average(d.loc[d.treat == g, "hypo"], weights=d.loc[d.treat == g, "w_tr"]))


out["mimic"]["absolute"] = {
    "crude_ppi": round(float(q.loc[q.treat == 1, "hypo"].mean()), 4),
    "crude_h2ra": round(float(q.loc[q.treat == 0, "hypo"].mean()), 4),
    "weighted_ppi": round(wprev(q, 1), 4),
    "weighted_h2ra": round(wprev(q, 0), 4),
}
out["mimic"]["absolute"]["risk_difference_weighted"] = round(
    out["mimic"]["absolute"]["weighted_ppi"] - out["mimic"]["absolute"]["weighted_h2ra"], 4)

# unit added to the propensity score
du = pd.get_dummies(q["unit"], prefix="unit", drop_first=True).astype(float)
qu = pd.concat([q, du], axis=1)
COV_U = COV_TZ + list(du.columns)
qu = iptw_frame(qu, COV_U)
out["mimic"]["unit_adjusted"] = dict(zip(["OR", "CI", "p"], orci(wfit(qu, ["treat"]))))

# unit strata, PS re-estimated within each main unit; record unit-level measurement counts & LOS
units = [u for u in ["MICU", "MICU/SICU", "SICU", "Cardiac", "Neuro"] if u in set(q.unit)]
out["mimic"]["unit_other_n"] = int((q["unit"] == "Other").sum())
strat = {}
for u in units:
    d = q[q.unit == u]
    r = wted_or_sub(d, u)
    if r is None:
        continue
    r["crude_ppi"] = round(float(d.loc[d.treat == 1, "hypo"].mean()), 3)
    r["crude_h2ra"] = round(float(d.loc[d.treat == 0, "hypo"].mean()), 3)
    r["n_mg_ppi"] = round(float(d.loc[d.treat == 1, "n_mg_post"].mean()), 2)
    r["n_mg_h2ra"] = round(float(d.loc[d.treat == 0, "n_mg_post"].mean()), 2)
    r["los_ppi"] = round(float(d.loc[d.treat == 1, "los_d"].mean()), 2)
    r["los_h2ra"] = round(float(d.loc[d.treat == 0, "los_d"].mean()), 2)
    strat[u] = r
out["mimic"]["unit_strata"] = strat

# same units with the first post-baseline value as outcome
q["hypo_first"] = (q["mg_first"] <= 1.7).astype(float)
qf = q[q["mg_first"].notna()].copy()
strat_f = {}
for u in units:
    d = qf[qf.unit == u]
    r = wted_or_sub(d, u, y="hypo_first")
    if r is None:
        continue
    strat_f[u] = r
out["mimic"]["unit_strata_first"] = strat_f

# interaction test in a weighted model (explicit R-matrix Wald test on treat x unit terms)
ints = []
for c in du.columns:
    qu["treat_x_" + c] = qu["treat"] * qu[c]
    ints.append("treat_x_" + c)
mi = wfit(qu, ["treat"] + list(du.columns) + ints)
try:
    pnames = list(mi.params.index)
    R = np.zeros((len(ints), len(pnames)))
    for i, nm in enumerate(ints):
        R[i, pnames.index(nm)] = 1.0
    wt = mi.wald_test(R, scalar=True)
    out["mimic"]["unit_interaction_p"] = round(float(wt.pvalue), 4)
except Exception as e:
    out["mimic"]["unit_interaction_p"] = None
    print("unit interaction failed:", e)


# population strata (binary / categorical)
def strat_bin(flag, label):
    d = q.copy()
    res = {}
    for v in [0, 1]:
        s = d[d[flag] == v]
        r = wted_or_sub(s, flag)
        if r is None:
            continue
        res[int(v)] = r
    d["x"] = d["treat"] * d[flag]
    m = wfit(d, ["treat", flag, "x"])
    res["interaction_p"] = round(float(m.pvalues["x"]), 4)
    out["mimic"]["pop_strata"][label] = res


out["mimic"]["pop_strata"] = {}
strat_bin("int_surg", "intestinal_surgery")
strat_bin("ibd", "ibd")
strat_bin("ibd_nomalf", "ibd_without_malnutrition")
strat_bin("pre_icu_start", "first_order_before_icu")

# NG decompression: 3 levels
q["ng_cat"] = np.where(q.ng_high == 1, "high", np.where(q.ng_any == 1, "low", "none"))
ngres = {}
for lv in ["none", "low", "high"]:
    s = q[q.ng_cat == lv]
    r = wted_or_sub(s, lv)
    if r is None:
        continue
    ngres[lv] = r
dn = pd.get_dummies(q["ng_cat"], prefix="ng", drop_first=True).astype(float)
qn = pd.concat([q, dn], axis=1)
for c in dn.columns:
    qn["treat_x_" + c] = qn["treat"] * qn[c]
ng_ints = ["treat_x_" + c for c in dn.columns]
mn = wfit(qn, ["treat"] + list(dn.columns) + ng_ints)
try:
    pnames_n = list(mn.params.index)
    Rn = np.zeros((len(ng_ints), len(pnames_n)))
    for i, nm in enumerate(ng_ints):
        Rn[i, pnames_n.index(nm)] = 1.0
    wt = mn.wald_test(Rn, scalar=True)
    ngres["interaction_p"] = round(float(wt.pvalue), 4)
except Exception:
    ngres["interaction_p"] = None
out["mimic"]["pop_strata"]["ng_decompression"] = ngres

# ---------- boundary / distribution bridge (crude and IPTW-weighted, analysed cohort n=39,594) ----------
q["mg_min_r"] = (q["mg_min"] * 10).round() / 10
vals = [1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
tab = {}
wtab = {}
for g, name in [(1, "ppi"), (0, "h2ra")]:
    d = q[q.treat == g]
    tab[name] = {str(v): round(float((d.mg_min_r == v).mean()), 4) for v in vals}
    tab[name]["le_1.5"] = round(float((d.mg_min <= 1.5).mean()), 4)
    tab[name]["le_1.6"] = round(float((d.mg_min <= 1.6).mean()), 4)
    tab[name]["le_1.7"] = round(float((d.mg_min <= 1.7).mean()), 4)
    tab[name]["mean"] = round(float(d.mg_min.mean()), 3)
    tab[name]["sd"] = round(float(d.mg_min.std()), 3)
    tab[name]["median"] = round(float(d.mg_min.median()), 2)
    tab[name]["n"] = int(len(d))
    wtab[name] = {str(v): round(float(np.average(d.mg_min_r == v, weights=d.w_tr)), 4) for v in vals}
    wtab[name]["le_1.5"] = round(float(np.average(d.mg_min <= 1.5, weights=d.w_tr)), 4)
    wtab[name]["le_1.6"] = round(float(np.average(d.mg_min <= 1.6, weights=d.w_tr)), 4)
    wtab[name]["le_1.7"] = round(float(np.average(d.mg_min <= 1.7, weights=d.w_tr)), 4)
out["mimic"]["boundary"] = tab
out["mimic"]["boundary_weighted"] = wtab
out["mimic"]["threshold_percentile_h2ra"] = round(float((q.loc[q.treat == 0, "mg_min"] <= 1.7).mean() * 100), 1)
out["mimic"]["threshold_percentile_h2ra_weighted"] = round(float(wtab["h2ra"]["le_1.7"] * 100), 1)
for g, name in [(1, "ppi"), (0, "h2ra")]:
    d = q[q.treat == g]
    out["mimic"].setdefault("weighted_nadir", {})[name] = round(
        float(np.average(d.mg_min, weights=d.w_tr)), 3)

# ================= eICU =================
e = pd.read_parquet(os.path.join(OUT, "revise2_eicu.parquet"))
print("eICU n=%d" % len(e))
DXFLAG = ["ckd", "esrd", "diabetes", "hf", "cirrhosis", "cancer", "sepsis", "copd", "gi_bleed", "alcohol"]
COV_E = ["age_n", "female", "mg_base_tz", "cre_base", "pre0_furo"] + DXFLAG


def efit(d, cols, wcol=None):
    if wcol is None:
        return sm.GLM(d["hypo"], sm.add_constant(d[cols].astype(float)), family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d["hospitalid"]})
    return sm.GLM(d["hypo"], sm.add_constant(d[cols].astype(float)), family=sm.families.Binomial(),
                  freq_weights=d[wcol]).fit(cov_type="cluster", cov_kwds={"groups": d["hospitalid"]})


out["eicu"] = {}
out["eicu"]["primary"] = dict(zip(["OR", "CI", "p"], orci(efit(e, ["treat"], "w_tr"))))
de = pd.get_dummies(e["unit"], prefix="unit", drop_first=True).astype(float)
ee = pd.concat([e, de], axis=1)
X = sm.add_constant(ee[COV_E + list(de.columns)].astype(float))
ps = sm.Logit(ee["treat"], X).fit(disp=0).predict(X)
p_tr = ee["treat"].mean()
w = np.where(ee["treat"] == 1, p_tr / ps, (1 - p_tr) / (1 - ps))
ee["w_tr2"] = np.clip(w, *np.quantile(w, [0.01, 0.99]))
out["eicu"]["unit_adjusted"] = dict(zip(["OR", "CI", "p"], orci(efit(ee, ["treat"], "w_tr2"))))
est = {}
for u in ["MICU", "Med-Surg ICU", "SICU", "Cardiac", "Neuro"]:
    d = ee[ee.unit == u]
    if len(d) < 200 or d.treat.nunique() < 2 or d.hypo.sum() < 10:
        continue
    Xs = sm.add_constant(d[COV_E].astype(float))
    try:
        ps2 = sm.Logit(d["treat"], Xs).fit(disp=0).predict(Xs)
    except Exception:
        ps2 = d["ps"]
    p2 = d["treat"].mean()
    w2 = np.where(d["treat"] == 1, p2 / ps2, (1 - p2) / (1 - ps2))
    d = d.copy()
    d["w_sub"] = np.clip(w2, *np.quantile(w2, [0.01, 0.99]))
    o, ci, p = orci(efit(d, ["treat"], "w_sub"))
    est[u] = {"n": int(len(d)), "ppi": int(d.treat.sum()), "events": int(d.hypo.sum()),
              "OR": o, "CI": ci, "p": round(p, 4)}
out["eicu"]["unit_strata"] = est

os.makedirs(RES, exist_ok=True)
with open(os.path.join(RES, "revise2_models.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
