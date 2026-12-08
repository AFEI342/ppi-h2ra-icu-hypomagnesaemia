# -*- coding: utf-8 -*-
# --- repository paths (override with environment variables) ---
import os, zipfile
ROOT = os.environ.get("PPI_MG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("PPI_MG_DATA", os.path.join(ROOT, "data"))
RESULTS = os.environ.get("PPI_MG_RESULTS", os.path.join(ROOT, "results"))
MIMIC_ZIP = os.environ.get("MIMIC_IV_ZIP", os.path.join(DATA, "mimic-iv-3.1.zip"))
MIMIC_DIR = os.environ.get("MIMIC_IV_DIR", os.path.join(DATA, "mimic-iv-3.1"))
EICU_DIR = os.environ.get("EICU_CRD_DIR", os.path.join(DATA, "eicu-crd-2.0"))
# ------------------------------------------------------------
"""120 (REVISION 2): add unit-level and population strata for reviewer comment R2.3.

Builds data/revise2_mimic.parquet and data/revise2_eicu.parquet with:
  - ICU unit group (MICU / MICU-SICU / SICU / Cardiac / Neuro / Other)
  - NG decompression volume in the first 24 h (MIMIC outputevents)
  - intestinal resection/ostomy (MIMIC procedures_icd titles)
  - IBD, and IBD without a recorded malnutrition diagnosis
  - first acid-suppressant order written before ICU admission
No modelling here; see analysis/121_revise2_models.py.
"""
import json
import numpy as np
import pandas as pd

OUT = DATA
RES = RESULTS


def read_mimic_csv(rel_path, **kwargs):
    """Read a MIMIC-IV csv.gz from an extracted directory or the official zip archive."""
    disk_path = os.path.join(MIMIC_DIR, rel_path)
    if os.path.exists(disk_path):
        return pd.read_csv(disk_path, **kwargs)
    with zipfile.ZipFile(MIMIC_ZIP) as zf:
        member = "mimic-iv-3.1/" + rel_path.replace("\\", "/")
        with zf.open(member) as fh:
            return pd.read_csv(fh, compression="gzip", **kwargs)


def read_eicu_csv(filename, **kwargs):
    """Read an eICU-CRD csv.gz or csv file from EICU_CRD_DIR."""
    for cand in (filename, filename.replace(".gz", "")):
        p = os.path.join(EICU_DIR, cand)
        if os.path.exists(p):
            return pd.read_csv(p, **kwargs)
    raise FileNotFoundError(f"Could not find {filename} in {EICU_DIR}")


# ---------------- MIMIC unit groups ----------------
icu = read_mimic_csv("icu/icustays.csv.gz", usecols=["stay_id", "first_careunit", "intime"])
map_unit = {
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)": "MICU/SICU",
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Trauma SICU (TSICU)": "SICU",
    "Surgery/Trauma": "SICU",
    "Surgery/Vascular/Intermediate": "SICU",
    "Coronary Care Unit (CCU)": "Cardiac",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "Cardiac",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)": "Neuro",
    "Neuro Intermediate": "Neuro",
    "Neuro Stepdown": "Neuro",
    "Neurology": "Neuro",
    "PACU": "Other",
    "Intensive Care Unit (ICU)": "Other",
    "Medicine": "Other",
    "Medicine/Cardiology Intermediate": "Other",
    "Med/Surg": "Other",
}
icu["unit"] = icu["first_careunit"].map(map_unit).fillna("Other")

# ---------------- NG decompression volume (first 24 h) ----------------
NG_ITEMS = [226569, 226573, 226575, 226576, 226630]
oe = read_mimic_csv("icu/outputevents.csv.gz", usecols=["stay_id", "charttime", "itemid", "value"])
oe = oe[oe.itemid.isin(NG_ITEMS)].copy()
oe["charttime"] = pd.to_datetime(oe["charttime"])
oe = oe.merge(icu[["stay_id", "intime"]], on="stay_id", how="inner")
oe["intime"] = pd.to_datetime(oe["intime"])
oe = oe[(oe.charttime >= oe.intime) & (oe.charttime <= oe.intime + pd.Timedelta(hours=24))]
oe["value"] = pd.to_numeric(oe["value"], errors="coerce")
oe = oe[(oe.value >= 0) & (oe.value <= 5000)]  # drop impossible machine artefacts
ng = oe.groupby("stay_id")["value"].agg(ng_vol="sum", ng_rows="size").reset_index()
ng["ng_any"] = 1
ng["ng_high"] = (ng["ng_vol"] >= 500).astype(int)

# ---------------- intestinal resection / ostomy ----------------
proc = read_mimic_csv("hosp/procedures_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"])
dt = read_mimic_csv("hosp/d_icd_procedures.csv.gz")
proc = proc.merge(dt, on=["icd_code", "icd_version"], how="left")
pat = (r"(?i)(resection of .*(small intestine|large intestine|colon|ileum|jejunum|duodenum|rectum)"
       r"|colectomy|enterectomy|colostomy|ileostomy|exteriorization of (small|large) intestine)")
proc["int_surg"] = proc["long_title"].fillna("").str.contains(pat, regex=True).astype(int)
int_surg = proc.groupby("hadm_id")["int_surg"].max().rename("int_surg").reset_index()

# ---------------- IBD ----------------
dx = read_mimic_csv("hosp/diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"])
ibd_mask = (((dx.icd_version == 10) & dx.icd_code.str.startswith(("K50", "K51"))) |
            ((dx.icd_version == 9) & dx.icd_code.str.startswith(("555", "556"))))
ibd = dx[ibd_mask].groupby("hadm_id").size().rename("ibd_rows").reset_index()
ibd["ibd"] = 1

# ---------------- merge ----------------
q = pd.read_parquet(os.path.join(OUT, "revise_mimic.parquet"))
q = q.merge(icu[["stay_id", "unit"]], on="stay_id", how="left")
q = q.merge(ng, on="stay_id", how="left")
q = q.merge(int_surg, on="hadm_id", how="left")
q = q.merge(ibd, on="hadm_id", how="left")
for c in ["ng_any", "ng_high", "int_surg", "ibd"]:
    q[c] = q[c].fillna(0).astype(int)
q["ng_vol"] = q["ng_vol"].fillna(0.0)
q["ibd_nomalf"] = ((q["ibd"] == 1) & (q["malnutrition"] == 0)).astype(int)
q["index_time"] = pd.to_datetime(q["index_time"])
q["icu_intime"] = pd.to_datetime(q["icu_intime"])
q["pre_icu_start"] = (q["index_time"] < q["icu_intime"]).astype(int)
q.to_parquet(os.path.join(OUT, "revise2_mimic.parquet"), index=False)

# ---------------- eICU unit groups ----------------
pe = read_eicu_csv("patient.csv.gz", usecols=["patientunitstayid", "unittype"])
map_e = {
    "MICU": "MICU", "SICU": "SICU", "Med-Surg ICU": "Med-Surg ICU",
    "CCU-CTICU": "Cardiac", "Cardiac ICU": "Cardiac", "CSICU": "Cardiac", "CTICU": "Cardiac",
    "Neuro ICU": "Neuro",
}
pe["unit"] = pe["unittype"].map(map_e).fillna("Other")
e = pd.read_parquet(os.path.join(OUT, "revise_eicu.parquet"))
e = e.merge(pe, on="patientunitstayid", how="left")
e["unit"] = e["unit"].fillna("Other")
e["pre_icu_start"] = (e["first_ppi"].fillna(e["first_h2b"]) < 0).astype(int)
e.to_parquet(os.path.join(OUT, "revise2_eicu.parquet"), index=False)

# ---------------- descriptives ----------------
desc = {}
for name, d in [("mimic", q), ("eicu", e)]:
    dd = d[d["hypo"].notna()] if name == "mimic" else d
    desc[name] = {
        "n": int(len(dd)),
        "unit_n": {k: int(v) for k, v in dd["unit"].value_counts().items()},
        "ppi_share_by_unit": {k: [int(len(g)), round(float(g["treat"].mean()), 3)]
                              for k, g in dd.groupby("unit")},
    }
desc["mimic"].update({
    "ng_any": int(q["ng_any"].sum()),
    "ng_high": int(q["ng_high"].sum()),
    "ng_vol_among_any": [round(float(x), 1) for x in q.loc[q.ng_any == 1, "ng_vol"].describe(
        percentiles=[.25, .5, .75, .9]).loc[["25%", "50%", "75%", "90%"]].tolist()],
    "int_surg": int(q["int_surg"].sum()),
    "ibd": int(q["ibd"].sum()),
    "ibd_nomalf": int(q["ibd_nomalf"].sum()),
    "pre_icu_start": int(q["pre_icu_start"].sum()),
    "pre_icu_share_by_class": {int(k): [int(g["size"]), round(float(g["mean"]), 3)]
                               for k, g in q.groupby("treat")["pre_icu_start"].agg(["size", "mean"]).iterrows()},
})
os.makedirs(RES, exist_ok=True)
with open(os.path.join(RES, "revise2_strata_desc.json"), "w", encoding="utf-8") as f:
    json.dump(desc, f, ensure_ascii=False, indent=2)
print(json.dumps(desc, ensure_ascii=False, indent=2))
