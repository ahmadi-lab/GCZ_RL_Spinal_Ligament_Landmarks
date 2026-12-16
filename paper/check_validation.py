"""Independent check of every number of the validation analyses in the manuscript (run after the manuscript build).

Every value is recomputed here from the lowest-level files, not from the summaries of paper/validation_sensitivity.py:
the saved predictions and the expert annotations (Hungarian matching implemented here), the case-level file of the primary
evaluation (part2_patient_loso_14/outputs/per_vertebra_per_ligament_metrics.csv), and the case-level CSV of every sensitivity
run. Each claim is then looked up, formatted as in the manuscript, in the main text, the supplement, or the table rows.
Further checks: the generated passages appear verbatim; the reference annotations of both datasets are unchanged (SHA-256);
no unresolved supplementary reference; no new method name; no claim of statistical significance in the new passages.

Usage:  python paper/check_validation.py      (GCZRL_MS_DIR: folder of main.tex; GCZRL_MS_TOOLS: manuscript build scripts)
Output: paper/outputs/validation/claim_check.csv (Claim_ID, Manuscript_Section, Claim_Text, Dataset, Source_File, Calculation,
        Expected, Verification_Status)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
V = REPO / "paper" / "outputs" / "validation"
P2 = REPO / "part2_patient_loso_14" / "outputs"
MS = Path(os.environ.get("GCZRL_MS_DIR", REPO / "manuscript"))
TOOLS = Path(os.environ.get("GCZRL_MS_TOOLS", REPO.parent / "ms_tools"))
sys.path.insert(0, str(REPO / "code" / "ligament"))
from data_io import RAW_ROOT, SUBJECT_CODE, load_landmarks  # noqa: E402

L = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
SUBJ = ["S01", "S02", "S03"]
rows = []


def n(x, d=3):
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$")


def strip_rev(s):
    sys.path.insert(0, str(TOOLS))
    from final_revision import strip_rev as f
    return f(s)


MAIN = (MS / "main.tex").read_text(encoding="utf-8")
SUPP = (MS / "supplementary.tex").read_text(encoding="utf-8")
TAB = {p.stem: p.read_text(encoding="utf-8") for p in (MS / "tables").glob("tab_*val*.tex")}


def claim(cid, section, text, dataset, source, calc, expected, where):
    hay = {"main": MAIN, "supp": SUPP}.get(where, TAB.get(where, ""))
    ok = all(e in hay for e in ([expected] if isinstance(expected, str) else expected))
    rows.append({"Claim_ID": cid, "Manuscript_Section": section, "Claim_Text": text, "Dataset": dataset, "Source_File": source,
                 "Calculation": calc, "Expected": expected if isinstance(expected, str) else " | ".join(expected),
                 "Verification_Status": "verified" if ok else "NOT FOUND"})


def macro(df):
    return float(df.groupby("ligament").mae_mm.mean().reindex(L).mean())


# ---------------------------------------------------------------------------------------- recomputation
EA = "Expert-Annotated Dataset (primary LOSO)"
P = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
P = P[~P.missing_prediction]
per = P.groupby(["method", "subject", "ligament"]).mae_mm.mean()
p5 = P.groupby(["method", "subject", "ligament"]).pass5.mean()

# subject x class (Table val_subject_class): MAE, Pass@5, difference
cells = []
for lig in L:
    for s in SUBJ:
        cells += [n(per[(m, s, lig)]) for m in ("GCZ", "GCZ-RL", "SLD")] + [n(per[("GCZ-RL", s, lig)] - per[("GCZ", s, lig)])]
        cells += [f"{p5[(m, s, lig)]:.1f}" for m in ("GCZ", "GCZ-RL", "SLD")]
claim("V-T1", "Results 4.4 (Table val_subject_class)", "MAE, Pass@5 and GCZ-RL minus GCZ for every held-out subject and class",
      EA, "per_vertebra_per_ligament_metrics.csv", "mean over the subject's vertebrae", cells, "tab_val_subject_class")

# class consistency and sign-flip p
d = {lig: np.array([per[("GCZ-RL", s, lig)] - per[("GCZ", s, lig)] for s in SUBJ]) for lig in L}
dsld = {lig: np.array([per[("GCZ-RL", s, lig)] - per[("SLD", s, lig)] for s in SUBJ]) for lig in L}
all3 = [l for l in L if (d[l] < -1e-9).all()]
higher = {l: int((d[l] > 1e-9).sum()) for l in L}
claim("V-C1", "Results 4.4", "GCZ-RL lower than GCZ in all three subjects for SSL and ITL; ISL higher in S01 only",
      EA, "per_vertebra_per_ligament_metrics.csv", "sign of three subject differences per class",
      ["GCZ-RL had a lower class MAE than GCZ in all three subjects for SSL and ITL", f"while S01 was {n(d['ISL'][0])}~mm higher"]
      if all3 == ["SSL", "ITL"] and max(higher.values()) == 1 and higher["ISL"] == 1 and d["ISL"][0] > 0 else "MISMATCH", "main")


def sign_flip(x):
    obs = abs(x.mean())
    return float(np.mean([abs((x * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=3)]))


pmin = [l for l in L if np.std(d[l]) > 0 and sign_flip(d[l]) == 0.25]
claim("V-C2", "Results 4.4", "sign-flip p = 0.25 (smallest attainable) only for SSL and ITL", EA, "per_vertebra_per_ligament_metrics.csv",
      "exact two-sided sign-flip test over three subjects", "reached its smallest attainable value, $p=0.25$, only for SSL and ITL"
      if pmin == ["SSL", "ITL"] else "MISMATCH", "main")
from scipy import stats as st  # noqa: E402
tcover = all(d[l].mean() + st.t.ppf(0.975, 2) * d[l].std(ddof=1) / np.sqrt(3) >= 0 for l in L)
claim("V-C3", "Results 4.4", "t intervals (2 df) of all seven classes include zero", EA, "per_vertebra_per_ligament_metrics.csv",
      "mean +- t(0.975, 2) SD / sqrt(3)", "the $t$ intervals of all seven classes include zero" if tcover else "MISMATCH", "main")
sl3 = [l for l in L if (dsld[l] < 0).all()]
sh3 = [l for l in L if (dsld[l] > 0).all()]
claim("V-C4", "Results 4.4", "vs SLD: lower in all subjects for LF, higher for SSL, ITL and CL", EA, "per_vertebra_per_ligament_metrics.csv",
      "sign of three subject differences", "GCZ-RL was lower in all three subjects for LF and higher in all three for SSL, ITL, and CL"
      if sl3 == ["LF"] and sh3 == ["SSL", "ITL", "CL"] else "MISMATCH", "main")

# case outcomes
cw = P.pivot_table(index=["case", "ligament"], columns="method", values="mae_mm").reset_index()
dd = cw["GCZ-RL"] - cw["GCZ"]
imp, unc, det = int((dd < -1e-9).sum()), int((dd.abs() <= 1e-9).sum()), int((dd > 1e-9).sum())
dc = cw[dd > 1e-9].ligament.value_counts()
claim("V-C5", "Results 4.4", "45 lower, 38 unchanged, 15 higher; by class; largest increase; increases over 0.5 mm", EA,
      "per_vertebra_per_ligament_metrics.csv", "GCZ-RL minus GCZ per vertebra-class case",
      f"GCZ-RL lowered the error in {imp}, left {unc} unchanged, and raised it in {det} (SSL {dc['SSL']}, ISL {dc['ISL']}, CL {dc['CL']}, "
      f"LF {dc['LF']}, ITL {dc['ITL']}); the largest increase was {n(dd.max())}~mm (S03 L1, SSL), and {int((dd > 0.5).sum())} increases "
      "exceeded 0.5~mm", "main")

# point level (Hungarian implemented here) from the saved predictions and the annotations
def points(path):
    df = pd.read_csv(path)
    if "pred_pts_json" in df:
        out = {}
        for _, r in df.iterrows():
            pts = np.asarray(json.loads(r.pred_pts_json), float).reshape(-1, 3) if isinstance(r.pred_pts_json, str) and r.pred_pts_json.strip() else None
            out[(str(r.patient), str(r.level), str(r.ligament))] = pts
        return out
    return {(str(p), str(lv), str(lig)): g.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
            for (p, lv, lig), g in df.groupby(["patient", "level", "ligament"])}


errs = {}
for m, f in (("GCZ", "predictions_gcz.csv"), ("GCZ-RL", "predictions_gczrl.csv"), ("SLD", "predictions_sld.csv")):
    pts = points(P2 / f)
    e = {l: [] for l in L}
    for (pat, lv, lig), pr in pts.items():
        gt = (load_landmarks(pat, lv) or {}).get(lig)
        if pr is None or gt is None or len(gt) == 0:
            continue
        dm = np.linalg.norm(pr[:, None] - np.atleast_2d(gt)[None], axis=2)
        i, j = linear_sum_assignment(dm)
        e[lig] += list(dm[i, j])
    errs[m] = {l: np.array(v) for l, v in e.items()}
cells = []
for lig in L:
    for m in ("GCZ", "GCZ-RL", "SLD"):
        x = errs[m][lig]
        cells.append(f"{n(np.median(x))}")
        cells.append(f"({np.percentile(x, 25):.2f}--{np.percentile(x, 75):.2f})")
cells += [f"& {len(errs['GCZ-RL'][l])} & {len(errs['SLD'][l])} &" for l in L]
claim("V-T2", "Results 4.4 (Table val_class_points)", "median and quartiles of matched-pair errors, pair counts", EA,
      "predictions_*.csv + expert annotations (raw data)", "Hungarian matching per vertebra and class, pooled per class", cells, "tab_val_class_points")
claim("V-C6", "Results 4.4", "median ITL, SSL, ALL; ISL median up but 90th percentile down; SLD PLL", EA, "predictions + annotations",
      "pooled matched-pair errors",
      [f"({n(np.median(errs['GCZ']['ITL']))} to {n(np.median(errs['GCZ-RL']['ITL']))}~mm)",
       f"SSL ({n(np.median(errs['GCZ']['SSL']))} to {n(np.median(errs['GCZ-RL']['SSL']))}~mm)",
       f"ALL ({n(np.median(errs['GCZ']['ALL']))} to {n(np.median(errs['GCZ-RL']['ALL']))}~mm)",
       f"({n(np.median(errs['GCZ']['ISL']))} to {n(np.median(errs['GCZ-RL']['ISL']))}~mm)",
       f"{n(np.percentile(errs['GCZ']['ISL'], 90))} to {n(np.percentile(errs['GCZ-RL']['ISL'], 90))}~mm",
       f"lowest ({n(np.median(errs['SLD']['PLL']))}~mm)", f"{n(errs['SLD']['PLL'].max(), 1)}~mm"], "main")

# fold audit and SLD recomputation
au = pd.read_csv(V / "fold_audit.csv")
claim("V-A1", "Results 4.4; Supp. S28", "all fold-isolation checks passed", EA, "fold_audit.csv", "count of passed checks",
      f"All {len(au)} checks of the fold isolation passed" if au.passed.all() else "MISMATCH", "main")
# SLD of the primary evaluation (3D Slicer + SlicerVMTK): the checkpoint equals the Slicer landmark files, and a repeated Slicer
# run reproduced them byte for byte; the standalone run with the VMTK substitute, recomputed, equals its archived output
EXT_OUT = Path(os.environ.get("GCZRL_EXT_OUT", REPO / "external" / "outputs"))
files = [f"{s}_released_landmarks.csv" for s in ("Verse005", "Verse561", "Verse581")]
rep_same = all((EXT_OUT / "c19_sld_slicer" / f).read_bytes() == (EXT_OUT / "c19_sld_slicer_repeat" / f).read_bytes() for f in files)
SLDM = float(pd.read_csv(P2 / "table_P2_2_overall.csv").set_index("method").loc["SLD", "MAE_mm"])
sld_cases = P[P.method == "SLD"]
sld_macro = macro(sld_cases)
claim("V-A2", "Results 4.4; Supp. S28", "SLD (3D Slicer + SlicerVMTK) reproduced exactly in a repeated run; its macro MAE", EA,
      "c19_sld_slicer vs c19_sld_slicer_repeat; per_vertebra_per_ligament_metrics.csv", "byte comparison; macro MAE",
      f"reproduced every landmark of the three subjects exactly ({n(sld_macro)}~mm)" if rep_same and abs(sld_macro - SLDM) < 5e-4 else "MISMATCH", "main")
sp = points(V / "sld_recomputed_predictions.csv")
ss = points(REPO / "part2_patient_loso_14" / "outputs" / "sld_substitute_archive" / "predictions_sld.csv")
dev = 0.0
for k in set(sp) | set(ss):
    a, b = sp.get(k), ss.get(k)
    if a is None or b is None:
        dev = np.inf if (a is None) != (b is None) else dev
        continue
    dm = np.linalg.norm(a[:, None] - b[None], axis=2)
    i, j = linear_sum_assignment(dm)
    dev = max(dev, float(dm[i, j].max()))
rows.append({"Claim_ID": "V-A3", "Manuscript_Section": "Supp. S28/S29", "Claim_Text": "standalone SLD (VMTK substitute) recomputed equals its archived output",
             "Dataset": EA, "Source_File": "sld_recomputed_predictions.csv vs sld_substitute_archive/predictions_sld.csv", "Calculation": "largest matched deviation",
             "Expected": "< 1e-9 mm", "Verification_Status": "verified" if dev < 1e-9 else "FAILED"})

# ------------------------------------------------------------------------------------------- sensitivity
def run_macros(pattern, method=None):
    out = {}
    for p in sorted(V.glob(pattern)):
        k = int(re.search(r"_(\d+)_case_class", p.name).group(1))
        df = pd.read_csv(p)
        out[k] = df if method is None else df[df.method == method]
    return out


et = run_macros("et_seed_*_case_class.csv")
etm = np.array([macro(et[k]) for k in sorted(et)])
ets = {k: [macro(et[k][et[k].subject == s]) for s in SUBJ] for k in et}
gref = {s: macro(P[(P.method == "GCZ") & (P.subject == s)]) for s in SUBJ}
assert len(etm) == 10
claim("V-S1", "Results 4.4 (Table val_sensitivity)", "Extra Trees seeds: GCZ-RL range, mean, SD; all runs and subject-runs below GCZ", EA,
      "et_seed_<k>_case_class.csv", "macro MAE per run",
      [f"{n(etm.min())}--{n(etm.max())}~mm (mean {n(etm.mean())}, SD {n(etm.std(ddof=1))}~mm over ten runs)",
       "(30 of 30 subject--runs)" if all(ets[k][i] < gref[s] for k in ets for i, s in enumerate(SUBJ)) else "MISMATCH",
       ("below SLD in all ten runs" if (etm < SLDM).all() else "below SLD in none of the ten runs" if not (etm < SLDM).any() else f"below SLD in {int((etm < SLDM).sum())} of the ten runs")], "main")
fxg, fxr = run_macros("icp_seed_fixed_atlas_*_case_class.csv", "GCZ"), run_macros("icp_seed_fixed_atlas_*_case_class.csv", "GCZ-RL")
g = np.array([macro(fxg[k]) for k in sorted(fxg)])
r = np.array([macro(fxr[k]) for k in sorted(fxr)])
base = pd.concat([fxg[0], fxr[0]])
chg = []
for k in sorted(fxg):
    if k == 0:
        continue
    m = pd.concat([fxg[k], fxr[k]]).merge(base, on=["method", "case", "ligament"], suffixes=("", "_0"))
    x = (m.mae_mm - m.mae_mm_0).abs()
    chg.append((int((x > 1e-9).sum()), float(x.max())))
claim("V-S2", "Results 4.4", "fixed-atlas full-ICP seeds: changed case errors, largest change, macro ranges", EA,
      "icp_seed_fixed_atlas_<k>_case_class.csv", "vertebra-class errors vs offset 0; macro MAE per run",
      f"changed {min(c[0] for c in chg)}--{max(c[0] for c in chg)} of the 196 vertebra--class errors of the two methods, each by at most "
      f"{n(max(c[1] for c in chg), 2)}~mm, and the macro-averaged MAE only within {n(g.min())}--{n(g.max())}~mm for GCZ and "
      f"{n(r.min())}--{n(r.max())}~mm for GCZ-RL", "main")
ic = [json.loads(p.read_text()) for p in (REPO / "paper" / "outputs" / "icp_seed_sensitivity").glob("offset_*.json")]
icr = np.array([x["GCZ-RL"]["macro_mae_mm"] for x in ic])
claim("V-S3", "Results 4.4", "complete recomputations: GCZ-RL range (reused)", EA, "icp_seed_sensitivity/offset_<k>.json",
      "macro MAE per run", f"({n(icr.min())}--{n(icr.max())}~mm for GCZ-RL", "main")

a = pd.read_csv(V / "atlas_sweep_case_class.csv")
vt = a.groupby(["case", "atlas", "method"]).mae_mm.mean().unstack("method").reset_index()
meta = a.drop_duplicates(["case", "atlas"]).set_index(["case", "atlas"])[["same_level", "quick_rank", "archived_atlas"]]
vt = vt.join(meta, on=["case", "atlas"])
diff = vt["GCZ-RL"] - vt["GCZ"]
eg, er = vt.groupby("case").GCZ.mean().mean(), vt.groupby("case")["GCZ-RL"].mean().mean()
claim("V-S4", "Results 4.4", "atlas sweep: within-vertebra SD, expected errors, archived, quick-ICP here, same level, pairs lower, largest increase",
      EA, "atlas_sweep_case_class.csv", "macro over classes per target-atlas pair; means over atlases and vertebrae",
      [f"{n(vt.groupby('case').GCZ.std().mean(), 2)}~mm for GCZ and {n(vt.groupby('case')['GCZ-RL'].std().mean(), 2)}~mm for GCZ-RL",
       f"the expected error was {n(eg)}~mm for GCZ and {n(er)}~mm for GCZ-RL",
       f"against {n(vt[vt.archived_atlas].GCZ.mean())} and {n(vt[vt.archived_atlas]['GCZ-RL'].mean())}~mm with the archived atlases",
       f"{n(vt[vt.quick_rank == 1].GCZ.mean())} and {n(vt[vt.quick_rank == 1]['GCZ-RL'].mean())}~mm with the atlases that the same quick-ICP rule",
       f"({n(vt[vt.same_level].groupby('case').GCZ.mean().mean())} and {n(vt[vt.same_level].groupby('case')['GCZ-RL'].mean().mean())}~mm)",
       f"error for {int((diff < -1e-9).sum())} of the 130 target--atlas pairs", f"the largest increase for a pair was {n(diff.max())}~mm"], "main")
# random draws recomputed with the same seed and order as the analysis
rng = np.random.default_rng(0)
cs = sorted(vt.case.unique())
G = [vt[vt.case == c].sort_values("atlas")["GCZ"].to_numpy() for c in cs]
R = [vt[vt.case == c].sort_values("atlas")["GCZ-RL"].to_numpy() for c in cs]
dg, dr = [], []
for _ in range(10000):
    idx = [rng.integers(len(x)) for x in G]
    dg.append(np.mean([G[i][j] for i, j in enumerate(idx)]))
    dr.append(np.mean([R[i][j] for i, j in enumerate(idx)]))
dg, dr = np.array(dg), np.array(dr)
below_sld = f"{int((dr < SLDM).sum()):,}".replace(",", "\\,")
claim("V-S5", "Results 4.4", "random atlas draws: 95% range, GCZ-RL below GCZ in every draw, draws below SLD", EA, "atlas_sweep_case_class.csv",
      "10 000 draws (seed 0), one atlas per held-out vertebra, replayed here",
      [f"(95\\% of the draws: {n(np.percentile(dr, 2.5))}--{n(np.percentile(dr, 97.5))}~mm)",
       "GCZ-RL was below GCZ in all 10\\,000 random draws" if (dr < dg).all() else "MISMATCH",
       # SLD of the paper (3D Slicer + SlicerVMTK) is lower than GCZ-RL in every draw
       "(GCZ-RL below SLD in none of the 10\\,000 draws)" if (dr < SLDM).sum() == 0 else f"(GCZ-RL below SLD in {below_sld} of the 10\\,000 draws)"], "main")

# mesh perturbations and zone counts
me = pd.read_csv(V / "mesh_sensitivity_case_class.csv")
mr = {}
for rule in ("archived atlas", "atlas selected again"):
    x = me[me.atlas_rule == rule]
    runs = [(macro(g[g.method == "GCZ"]), macro(g[g.method == "GCZ-RL"]),
             [(macro(g[(g.method == "GCZ") & (g.subject == s)]), macro(g[(g.method == "GCZ-RL") & (g.subject == s)])) for s in SUBJ],
             int(g[g.method == "GCZ"].drop_duplicates("case").atlas_changed.sum()))
            for _, g in x.groupby(["configuration", "repetition"])]
    mr[rule] = runs
ra_, rs_ = mr["archived atlas"], mr["atlas selected again"]
assert len(ra_) == 15 and len(rs_) == 15
stl = me[(me.configuration == "STL surface file") & (me.atlas_rule == "archived atlas")]
zc = pd.read_csv(V / "zone_counts.csv")
zi = zc[(zc.surface_file == "vtk") & (zc.ligament == "ITL")]
chg_mean = me[me.atlas_rule == "atlas selected again"].drop_duplicates(["configuration", "repetition", "case"]).groupby(["configuration", "repetition"]).atlas_changed.sum().groupby("configuration").mean()
claim("V-S6", "Results 4.4", "mesh perturbations: ranges, runs and subject-runs below GCZ, STL effect, zone counts, reselected atlas", EA,
      "mesh_sensitivity_case_class.csv; zone_counts.csv", "macro MAE per run; zone sizes on the VTK files",
      [f"Over the 15 runs with the archived atlas, GCZ ranged {n(min(r[0] for r in ra_))}--{n(max(r[0] for r in ra_))}~mm and GCZ-RL "
       f"{n(min(r[1] for r in ra_))}--{n(max(r[1] for r in ra_))}~mm",
       "GCZ-RL was below GCZ in all 30 runs and for every held-out subject in each of them"
       if all(r[1] < r[0] and all(b < a for a, b in r[2]) for r in ra_ + rs_) else "MISMATCH",
       f"GCZ fell from 2.879 to {n(macro(stl[stl.method == 'GCZ']))}~mm and GCZ-RL from 2.150 to {n(macro(stl[stl.method == 'GCZ-RL']))}~mm",
       f"(GCZ {n(stl[(stl.method == 'GCZ') & (stl.ligament == 'ITL')].mae_mm.mean())}~mm instead of 6.262~mm)",
       f"contains only {int(zi.zone_distinct_vertices.min())}--{int(zi.zone_distinct_vertices.max())} distinct vertices of the VTK file",
       f"the atlas changed for {n(chg_mean.min(), 1)}--{n(chg_mean.max(), 1)} of the 14 vertebrae on average and GCZ-RL ranged "
       f"{n(min(r[1] for r in rs_))}--{n(max(r[1] for r in rs_))}~mm"], "main")
po = pd.read_csv(V / "mesh_registration_pose.csv")
chp = po.mean_atlas_displacement_mm > 2.0
vv = me[me.atlas_rule == "archived atlas"].groupby(["configuration", "repetition", "case", "method"]).mae_mm.mean().unstack("method").reset_index()
pm = po.merge(vv, on=["configuration", "repetition", "case"])
cm = pm.mean_atlas_displacement_mm > 2.0
grp = lambda pre: (int(chp[po.configuration.str.startswith(pre)].sum()), int(po.configuration.str.startswith(pre).sum()))  # noqa: E731
claim("V-S7", "Results 4.4", "registration changes on perturbed meshes: counts, displacement gap, rotation, residuals, errors", EA,
      "mesh_registration_pose.csv; mesh_sensitivity_case_class.csv", "pose of the full ICP vs the unperturbed mesh (no annotation)",
      [f"changed in {int(chp.sum())} of the {len(po)} perturbed vertebra--runs ({grp('Gaussian')[0]} of {grp('Gaussian')[1]} with vertex noise, "
       f"{grp('Vertex')[0]} of {grp('Vertex')[1]} with vertex removal, {grp('Taubin')[0]} of {grp('Taubin')[1]} with smoothing, and {grp('STL')[0]} with the STL file)",
       f"moved by at least {n(po[chp].mean_atlas_displacement_mm.min(), 1)}~mm on average, against at most {n(po[~chp].mean_atlas_displacement_mm.max(), 1)}~mm",
       f"(median {po[chp].rotation_change_deg.median():.0f}$^\\circ$)",
       f"({n(po[chp].residual_to_original_surface_mm.min(), 2)}--{n(po[chp].residual_to_original_surface_mm.max(), 2)} against "
       f"{n(po[~chp].residual_to_original_surface_mm.min(), 2)}--{n(po[~chp].residual_to_original_surface_mm.max(), 2)}~mm)",
       f"{n(pm[cm].GCZ.mean(), 2)}~mm for GCZ and {n(pm[cm]['GCZ-RL'].mean(), 2)}~mm for GCZ-RL, against {n(pm[~cm].GCZ.mean(), 2)} and {n(pm[~cm]['GCZ-RL'].mean(), 2)}~mm"],
      "main")
claim("V-L1", "Limitations", "registration changed in 45 of 210 vertebra-runs", EA, "mesh_registration_pose.csv", "count",
      f"pose in {int(chp.sum())} of {len(po)} vertebra--runs", "main")
claim("V-D1", "Discussion", "robustness paragraph: atlas pairs, mesh runs, expected random-atlas error", EA,
      "atlas_sweep_case_class.csv; mesh_sensitivity_case_class.csv", "as in V-S4 to V-S6",
      [f"({int((diff < -1e-9).sum())} of 130 target--atlas pairs and every random draw)",
       f"and in {sum(r[1] < r[0] for r in ra_) + sum(r[1] < r[0] for r in rs_)} of the 30 mesh-perturbation runs",
       f"GCZ-RL would reach about {n(er, 2)}~mm instead of 2.150~mm"], "main")

icg = np.array([x["GCZ"]["macro_mae_mm"] for x in ic])
cells = [f"{n(etm.mean())} $\\pm$ {n(etm.std(ddof=1))} & {n(etm.min())}--{n(etm.max())}",
         f"{n(g.mean())} $\\pm$ {n(g.std(ddof=1))} & {n(g.min())}--{n(g.max())} & {n(r.mean())} $\\pm$ {n(r.std(ddof=1))} & {n(r.min())}--{n(r.max())}",
         f"{n(icg.mean())} $\\pm$ {n(icg.std(ddof=1))} & {n(icg.min())}--{n(icg.max())} & {n(icr.mean())} $\\pm$ {n(icr.std(ddof=1))} & {n(icr.min())}--{n(icr.max())}",
         f"{n(dg.mean())} $\\pm$ {n(dg.std(ddof=1))} & {n(np.percentile(dg, 2.5))}--{n(np.percentile(dg, 97.5))} & {n(dr.mean())} $\\pm$ {n(dr.std(ddof=1))} & {n(np.percentile(dr, 2.5))}--{n(np.percentile(dr, 97.5))}"]
for rule, runs in mr.items():
    gg, rr = np.array([x[0] for x in runs]), np.array([x[1] for x in runs])
    cells.append(f"{n(gg.mean())} $\\pm$ {n(gg.std(ddof=1))} & {n(gg.min())}--{n(gg.max())} & {n(rr.mean())} $\\pm$ {n(rr.std(ddof=1))} & {n(rr.min())}--{n(rr.max())}")
claim("V-T3", "Results 4.4 (Table val_sensitivity)", "mean, SD and range of GCZ and GCZ-RL for every sensitivity family", EA,
      "case-level CSV of every run; icp_seed_sensitivity/offset_<k>.json", "macro MAE per run; random draws replayed", cells, "tab_val_sensitivity")
claim("V-AB", "Abstract", "GCZ-RL lower than GCZ for 117 of 130 atlas choices", EA, "atlas_sweep_case_class.csv", "as V-S4",
      f"recomputations and for {int((diff < -1e-9).sum())} of 130 atlas choices", "main")

# reference integrity
man = pd.read_csv(REPO / "dataset" / "raw_file_sha256.csv")
mk = man[man.relative_path.str.endswith(".mrk.json") & man.relative_path.str.match(r"Verse(005|561|581)")]
bad = [p for p, h in zip(mk.relative_path, mk.sha256) if not (RAW_ROOT / p).exists() or hashlib.sha256((RAW_ROOT / p).read_bytes()).hexdigest() != h]
rows.append({"Claim_ID": "V-R1", "Manuscript_Section": "all", "Claim_Text": "expert annotations of the 14 vertebrae unchanged",
             "Dataset": EA, "Source_File": "dataset/raw_file_sha256.csv", "Calculation": f"SHA-256 of {len(mk)} annotation files",
             "Expected": "0 mismatches", "Verification_Status": "verified" if not bad and len(mk) > 0 else f"FAILED ({len(bad)})"})
v1 = EXT_OUT / "c15_candidate_v2" / "Experimental_Reference_v1_frozen_20261124.csv"
if v1.exists():
    h = hashlib.sha256(v1.read_bytes()).hexdigest()
    rows.append({"Claim_ID": "V-R2", "Manuscript_Section": "all", "Claim_Text": "frozen Experimental reference (version 1) unchanged",
                 "Dataset": "Experimental Dataset", "Source_File": v1.name, "Calculation": "SHA-256", "Expected": "7d982d1ff160a47d...",
                 "Verification_Status": "verified" if h.startswith("7d982d1ff160a47d") else "FAILED"})

# verbatim passages and clean checks; the passages are generated by the manuscript build scripts (GCZRL_MS_TOOLS), which are
# not part of the repository: without them these checks are reported as skipped, never as verified
HAVE_TOOLS = (TOOLS / "validation_revision.py").exists() and (TOOLS / "final_revision.py").exists()
passages = {}
if HAVE_TOOLS:
    sys.path.insert(0, str(TOOLS))
    import validation_revision as vr  # noqa: E402
    import supp_validation as sv  # noqa: E402
    D = vr.load()
    passages = {"methods": vr.methods_text(D), "audit": vr.audit_text(D), "classes": vr.classes_text(D), "sensitivity": vr.sensitivity_text(D),
                "discussion": vr.discussion_text(D)}
else:
    print(f"skipped: verbatim-passage checks (manuscript build scripts not found in {TOOLS}; set GCZRL_MS_TOOLS)")
for k, t in passages.items():
    rows.append({"Claim_ID": f"V-P-{k}", "Manuscript_Section": k, "Claim_Text": "generated passage present verbatim", "Dataset": EA,
                 "Source_File": "ms_tools/validation_revision.py", "Calculation": "string inclusion", "Expected": t[:60],
                 "Verification_Status": "verified" if strip_rev(t).strip() in MAIN else "NOT FOUND"})
if HAVE_TOOLS:
    rows.append({"Claim_ID": "V-P-supp", "Manuscript_Section": "Supp. S28", "Claim_Text": "generated passage present verbatim", "Dataset": EA,
                 "Source_File": "ms_tools/supp_validation.py", "Calculation": "string inclusion", "Expected": "S28",
                 "Verification_Status": "verified" if strip_rev(sv.section_text()).strip() in SUPP else "NOT FOUND"})
new = " ".join(passages.values())
clean = {"no unresolved supplementary number (S??)": "S??" not in MAIN and "S??" not in SUPP,
         "no new method name": not re.search(r"GCZ-RL(2|\+| ?v2)", MAIN),
         "no revision markup left in main.tex": "\\rev{" not in MAIN}
if HAVE_TOOLS:
    clean["no claim of statistical significance in the new passages"] = "significan" not in new.lower()
for k, ok in clean.items():
    rows.append({"Claim_ID": "V-X", "Manuscript_Section": "all", "Claim_Text": k, "Dataset": "--", "Source_File": "main.tex",
                 "Calculation": "text search", "Expected": "--", "Verification_Status": "verified" if ok else "FAILED"})

out = pd.DataFrame(rows)
out.to_csv(V / "claim_check.csv", index=False)
bad = out[out.Verification_Status != "verified"]
print(f"{len(out) - len(bad)}/{len(out)} validation claims verified" + ("" if HAVE_TOOLS else " (verbatim-passage checks skipped: no manuscript build scripts)"))
if len(bad):
    print(bad[["Claim_ID", "Claim_Text", "Verification_Status"]].to_string())
    sys.exit(1)
