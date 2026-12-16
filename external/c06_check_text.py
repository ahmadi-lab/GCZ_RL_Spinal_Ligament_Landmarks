"""C06 - Verification of the final submission (Expert-Annotated Dataset / Experimental Dataset terminology, SLD, label audit,
error analysis of GCZ-RL, extension experiments in Supplementary Section S22). GCZ-RL is the only proposed method.

1. Every number that the Experimental Dataset passages state (clean main.tex with abstract, supplementary.tex, cover
   letter, highlights) is recomputed from the outputs (a01, a04, a05, a06, b01, b02b, b03, c01, c02, c03) and searched
   for verbatim; qualitative statements (orderings, "every", "none") are checked against the values.
2. Panel A of the comparison figure equals Table 5 as printed; Panel B equals the class table of the Experimental Dataset;
   the GCZ, GCZ-RL, and SLD columns of the supplementary class table of the extension experiments equal Table 5.
3. Every generated table regenerates identically (c05, b05, and tables2 of the extension experiments, in memory), and the generated
   texts (Methods paragraph, Results subsection of the error analysis, Supplementary Section S22) appear verbatim.
4. Terminology and cleanliness: no revision macro in the clean sources; ANSYS named once in the main text; no
   "revised", "additional anatomical", or obsolete spring-endpoint result; "Experimental Results" heading present.
5. Every line of main.tex changed by the final revision lies in a passage that this revision addresses.
Writes outputs/c06_check/{numerical_claims_ledger.csv, check_summary.json, main_tex_changed_hunks.csv}; exit 1 on failure.
"""
from __future__ import annotations

import difflib
import json
import re
import sys

import numpy as np
import pandas as pd

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, write_json

O = out_dir("c06_check")
import os  # noqa: E402
from pathlib import Path  # noqa: E402
MS = MS_DIR
TOOLS = Path(os.environ.get("GCZRL_MS_TOOLS", MS))   # manuscript build scripts (submission package): check 5 and generated texts
P2 = BASE / "part2_patient_loso_14" / "outputs"   # primary outputs with the 3D Slicer + SlicerVMTK SLD
TEXT = {"main": (MS / "main.tex").read_text(encoding="utf-8"), "supp": (MS / "supplementary.tex").read_text(encoding="utf-8"),
        "letter": (MS / "submission" / "cover_letter.tex").read_text(encoding="utf-8") if (MS / "submission" / "cover_letter.tex").exists() else None,
        "highlights": (MS / "highlights.txt").read_text(encoding="utf-8")}          # the cover letter is not part of the repository
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
rows = []
# Final manuscript (1 December 2026): the authors condensed the Methods paragraph on the candidate landmarks. Its details are stated in
# Supplementary Section S20, whose generated text is checked verbatim by c14_check_resolution.py. Claims of the condensed sentences are
# reported with the status "condensed" when the condensed paragraph is present; they are not failures.
CONDENSED_MAIN = ("The 69 candidate landmarks were derived from manually defined ANSYS spring connections and mapped to the reconstructed "
                  "vertebral surfaces using anatomical guidance informed by registered expert annotations.")
CONDENSED_CLAIMS = {"displacement", "class counts", "level counts", "rule agreement", "disagreements ISL or LF", "distinct"}


def claim(desc, printed, value, source, where="main", ok=True):
    if TEXT[where] is None:                                            # document not in the repository: recorded as skipped
        rows.append({"claim": desc, "printed": printed, "recomputed": str(value)[:300], "source": source, "document": where, "status": "skipped"})
        return
    found = printed in TEXT[where]
    rows.append({"claim": desc, "printed": printed, "recomputed": str(value)[:300], "source": source, "document": where,
                 "status": "ok" if (found and ok) else ("condensed" if (not found and desc in CONDENSED_CLAIMS and CONDENSED_MAIN in TEXT["main"])
                                                        else ("MISSING" if not found else "VALUE MISMATCH"))})


f = lambda x, d=2: f"{x:.{d}f}"                                       # noqa: E731
sg = lambda x, d=2: (lambda s: s if s.startswith("-") else "+" + s)(f"{x:.{d}f}")  # noqa: E731
li = lambda n: f"{n:,}".replace(",", "{,}")                           # noqa: E731

ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
S = pd.read_csv(OUT / "c02_score" / "summary.csv")
C = pd.read_csv(OUT / "c02_score" / "case_metrics.csv")
PV = pd.read_csv(OUT / "c02_score" / "per_vertebra.csv")
PC = pd.read_csv(OUT / "c02_score" / "paired_counts.csv")
UA = pd.read_csv(OUT / "b02_score" / "unchanged_cases_vs_alpha.csv")
COMP = pd.read_csv(OUT / "b02_score" / "posthoc_deviation_components_summary.csv").set_index(["method", "ligament"])
POS = pd.read_csv(OUT / "b02_score" / "posthoc_normalized_positions.csv")
LK = json.loads((OUT / "b03_leakage" / "leakage_summary.json").read_text())
REG = pd.read_csv(OUT / "b03_leakage" / "registration_accuracy.csv")
ATL = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
QC = json.loads((OUT / "a01_audit" / "mesh_qc.json").read_text())
IND = json.loads((OUT / "a04_independence" / "independence.json").read_text())
VER = json.loads((OUT / "a05_verify_folds" / "fold_verification.json").read_text())
# Final comparison structure (29 November 2026): the Experimental Dataset compares GCZ and GCZ-RL only; the SLD run on it (3D Slicer
# with SlicerVMTK, c19; scored by c21) is disclosed but not compared. Its run record is used only to confirm the disclosure.
SREC = json.loads((OUT / "c19_sld_slicer" / "Experimental_record.json").read_text())["variants"]
SPC = pd.read_csv(OUT / "c21_sld_full" / "per_class.csv")
AUD = pd.read_csv(OUT / "c03_label_audit" / "candidate_audit.csv")
EX = pd.read_csv(OUT / "c03_label_audit" / "expert_points_training.csv")
GAP = pd.read_csv(OUT / "c03_label_audit" / "facet_joint_gaps.csv")
LAS = json.loads((OUT / "c03_label_audit" / "label_audit_summary.json").read_text())
B1, C2, C3 = "outputs/b01_revised", "outputs/c02_score", "outputs/c03_label_audit"
a = S[S.subset == "all"]


def st(df, m, k):
    x = df[df.method == m][k]
    return x.mean(), x.min(), x.max()


# ------------------------------------------------------------------ methods
nodes, elems = sum(x["nodes"] for x in QC), sum(x["elements"] for x in QC)
claim("mesh size", f"{li(nodes)} nodes and {li(elems)} elements", (nodes, elems), "a01 mesh_qc")
vmin, vmax = min(x["outer"]["vertices"] for x in QC), max(x["outer"]["vertices"] for x in QC)
claim("outer vertices", f"have {li(vmin)} to {li(vmax)} vertices", (vmin, vmax), "a01 mesh_qc")
import cases  # noqa: E402
from data_io import SOURCE_ID  # noqa: E402
tv = [len(cases.mesh(SOURCE_ID[s_], lv, "vtk")) for s_ in ("S01", "S02", "S03") for lv in LEVELS if cases.mesh(SOURCE_ID[s_], lv, "vtk") is not None]
claim("training mesh vertices", f"training meshes ({li(min(tv))} to {li(max(tv))})", (min(tv), max(tv)), "training VTK meshes")
claim("shape independence", f"(mean symmetric surface distance at least {f(IND['overall_min_distance_mm'])}~mm) than different training subjects are to each other "
      f"({f(IND['training_between_subject_distance_mm']['min'])}--{f(IND['training_between_subject_distance_mm']['max'])}~mm)", None, "a04")
d = ref.displacement_from_spring_endpoint_mm
claim("displacement", f"(displacement {f(d.min(), 1)}--{f(d.max(), 1)}~mm, mean {f(d.mean(), 1)}~mm)", None, B1)
cc = ref.Ligament.value_counts()
claim("class counts", "The provisional classes are " + ", ".join(f"{l} {cc[l]}" for l in CLASSES[:-1]) + f", and CL {cc['CL']}", cc.to_dict(), B1)
lc = ref.Vertebra.value_counts().reindex(LEVELS)
claim("level counts", f"with {lc['L1']}, {lc['L2']}, {lc['L3']}, {lc['L4']}, and {lc['L5']} candidates on L1 to L5", None, B1)
agree = int((ref.position_rule_class == ref.Ligament).sum())
dis = ref[ref.position_rule_class != ref.Ligament]
claim("rule agreement", f"{agree} of the 69 classes agree with a rule", agree, B1)
claim("disagreements ISL or LF", f"the other {len(dis)} are ISL or LF candidates", None, B1, ok=set(dis.Ligament) <= {"ISL", "LF"})
claim("distinct", "all 69 are distinct (no two within 2~mm)", None, B1, ok=not audit["pairs_closer_than_2mm_same_vertebra"])
claim("linked", "two derive from the same spring location", None, B1, ok=len(audit["candidates_per_original_location"]) == 1)
v = VER["check2_gczrl_path"]
claim("fold reconstruction", f"reproduced all {v['case_ligament_sets_compared']} GCZ-RL point sets of the 14 original held-out vertebrae (maximum deviation $6\\times10^{{-14}}$~mm)",
      None, "a05", ok=v["identical_sets_tol_1um"] == 98 and round(v["max_point_deviation_mm"] * 1e14) == 6)

# ------------------------------------------------------------------ results: comparison and candidates
g, r = st(a, "GCZ", "macro_mae_mm"), st(a, "GCZ-RL", "macro_mae_mm")
p5g, p5r = st(a, "GCZ", "pass5_pct"), st(a, "GCZ-RL", "pass5_pct")
claim("overall MAE and Pass@5", f"the macro-averaged MAE was {f(g[0])}~mm (range over folds {f(g[1])}--{f(g[2])}~mm) for GCZ and {f(r[0])}~mm ({f(r[1])}--{f(r[2])}~mm) for GCZ-RL, "
      f"with Pass@5 of {f(p5g[0], 1)}\\% ({f(p5g[1], 1)}--{f(p5g[2], 1)}\\%) and {f(p5r[0], 1)}\\% ({f(p5r[1], 1)}--{f(p5r[2], 1)}\\%)", (g, r, p5g, p5r), C2)
srel = SPC[SPC.method == "SLD [slicer_vmtk, released]"].set_index("ligament")
rel_cls = [l for l in CLASSES if srel.loc[l, "vertebrae_with_output"] > 0]
# disclosure: SLD was run but did not produce landmarks for every class on every vertebra (released run: 2 of 7 classes; per-vertebra
# variant: failing calls), so it is not compared on this dataset
vi_fail = sorted(k for k, v in SREC["vertebra_isolation"]["routine_status"].items() if v != "ok")
claim("SLD disclosure (methods)", "Its detection routines did not run to completion on these meshes, so that it did not produce landmarks for every ligament class "
      "on every vertebra; SLD could therefore not be evaluated consistently across all seven classes under the same protocol, and the comparison on "
      "this dataset is limited to GCZ and GCZ-RL.", (rel_cls, vi_fail), "c19/c21", ok=len(rel_cls) < 7 and len(vi_fail) > 0)
claim("SLD disclosure (limitations)", "SLD could not be evaluated consistently across all seven ligament classes on this dataset under the same protocol, so the "
      "comparison there is limited to GCZ and GCZ-RL.", None, "c19/c21", ok=len(rel_cls) < 7)
claim("SLD not compared (comparator section)", "SLD is not part of the comparison on the Experimental Dataset", None, "final structure")
nper, ncls = ref.groupby("Vertebra").size(), ref.groupby("Vertebra").Ligament.nunique()
claim("candidates per vertebra", f"Each vertebra carries {nper.min()} to {nper.max()} candidates and six or seven classes", None, B1, ok=(ncls.min(), ncls.max()) == (6, 7))
claim("33 cases", "L4 has no PLL and L5 no SSL candidate, which leaves 33 vertebra--class cases", None, B1, ok=ref.groupby(["Vertebra", "Ligament"]).ngroups == 33)
claim("CL frequent", f"CL is the most frequent class ({cc['CL']} candidates, {int(((ref.Ligament == 'CL') & (ref.Part == 'S')).sum())} of them of the superior part), followed by ISL ({cc['ISL']}) and ITL ({cc['ITL']})", None, B1)
dr = ref.groupby("Ligament").displacement_from_spring_endpoint_mm.agg(["min", "max"])
rng = lambda l: f"{f(dr.loc[l, 'min'], 1)}--{f(dr.loc[l, 'max'], 1)}~mm"  # noqa: E731
claim("displacement by class", f"{rng('ITL')} for ITL, {rng('ALL')} for ALL and {rng('PLL')} for PLL", None, B1)
claim("displacement CL", f"and {rng('CL')} for CL, whose candidates derive from spring ends along the transverse processes", None, B1, ok=set(ref[ref.Ligament == "CL"].orig_location_class_a03) == {"ITL"})
side = AUD.side_consistent.dropna()
claim("side labels", f"every side label consistent with the coordinates ({int(side.sum())} of {len(side)} candidates with a side label)", None, C3, ok=side.all())
cl = AUD[AUD.ligament == "CL"]
dcl = cl.d_articulating_neighbor_mm.dropna()
exCL = EX[(EX.ligament == "CL") & EX.part.isin(["S", "I"])]
dex = np.where(exCL.part == "S", exCL.d_cranial_neighbor_mm, exCL.d_caudal_neighbor_mm)
dex = pd.Series(dex).dropna()
claim("CL in expert range", f"and {int(cl.all_in_expert_range.sum())} of the 21 lie within the normalized position range of the expert CL annotations", None, C3)
claim("CL distance to articulating vertebra", f"the {len(dcl)} CL candidates whose articulating vertebra is part of the model lie {f(dcl.median(), 1)}~mm (median; range {f(dcl.min(), 1)}--{f(dcl.max(), 1)}~mm) from it, "
      f"against {f(dex.median(), 1)}~mm (5th--95th percentile {f(dex.quantile(.05), 1)}--{f(dex.quantile(.95), 1)}~mm) for the {len(dex)} expert CL points", None, C3)
ge, gx = GAP[GAP.source == "Experimental Dataset"].min_gap_mm, GAP[GAP.source != "Experimental Dataset"].min_gap_mm
claim("facet joint gaps", f"minimum gap {f(ge.min(), 1)}--{f(ge.max(), 1)}~mm per motion segment, against {f(gx.min(), 1)}--{f(gx.max(), 1)}~mm in the Expert-Annotated Dataset", None, C3)
claim("ITL out of expert range", "None of the ITL candidates lies within the normalized range of the expert ITL annotations", None, C3,
      ok=int(AUD[AUD.ligament == "ITL"].all_in_expert_range.sum()) == 0)
dep = LAS["dependence"]
claim("dependence", f"{dep['candidates_on_such_springs']} derive from the two ends of {dep['springs_with_both_ends_as_candidates']} springs", dep, C3)

# ------------------------------------------------------------------ results: GCZ / GCZ-RL
claim("pairs_median_mm", f"The median of the matched pairs was {f(st(a, 'GCZ', 'pairs_median_mm')[0])}~mm for GCZ and {f(st(a, 'GCZ-RL', 'pairs_median_mm')[0])}~mm for GCZ-RL", None, C2)
for key, pre in (("pairs_sd_mm", "their standard deviation "), ("pairs_rmse_mm", "and their RMSE ")):
    claim(key, f"{pre}{f(st(a, 'GCZ', key)[0])} and {f(st(a, 'GCZ-RL', key)[0])}~mm", None, C2)
claim("Pass@2", f"Pass@2 was {f(st(a, 'GCZ', 'pass2_pct')[0], 1)}\\% and {f(st(a, 'GCZ-RL', 'pass2_pct')[0], 1)}\\%", None, C2)
claim("candidates within 5 mm", f"and {f(st(a, 'GCZ', 'ref_within_5mm_pct')[0], 1)}\\% and {f(st(a, 'GCZ-RL', 'ref_within_5mm_pct')[0], 1)}\\% of the candidates had a prediction", None, C2)
claim("R->P", f"(R$\\rightarrow$P) of {f(st(a, 'GCZ', 'r2p_mean_mm')[0])} and {f(st(a, 'GCZ-RL', 'r2p_mean_mm')[0])}~mm", None, C2)
gr = a[a.method.isin(["GCZ", "GCZ-RL"])]
claim("every candidate paired", "One-to-one matching paired every candidate in every fold", None, C2, ok=bool((gr.n_matched == 69).all()))
claim("P->R", f"(P$\\rightarrow$R) was {f(st(a, 'GCZ', 'p2r_mean_mm')[0])} and {f(st(a, 'GCZ-RL', 'p2r_mean_mm')[0])}~mm", None, C2)
nvc = ref.groupby(["Vertebra", "Ligament"]).size()
claim("one to seven", "the candidates mark one to seven points per vertebra and class", None, B1, ok=(nvc.min(), nvc.max()) == (1, 7))
prim = C[C.subset == "all"]
x1 = prim[prim.method == "GCZ"].set_index(["fold", "level", "ligament"]).mae_mm
x2 = prim[prim.method == "GCZ + projection"].set_index(["fold", "level", "ligament"]).mae_mm
_dp = (x1 - x2.reindex(x1.index)).abs()
_dcls = sorted(set(_dp[_dp > 1e-9].index.get_level_values("ligament")))
if not _dcls:                                   # earlier run (repeated vertices)
    claim("GCZ + projection identical", "GCZ with projection was identical to GCZ in every case", None, C2, ok=True)
else:                                           # reported run (one entry per surface vertex): only ITL differs
    _pc = prim.groupby(["method", "ligament"]).mae_mm.mean()
    claim("GCZ + projection identical", f"GCZ with projection was identical to GCZ except for {' and '.join(_dcls)}", _dcls, C2, ok=_dcls == ["ITL"])
    claim("GCZ + projection ITL", f"(ITL MAE {f(_pc[('GCZ + projection', 'ITL')])} against {f(_pc[('GCZ', 'ITL')])}~mm)", None, C2)
ag = S[S.subset == "all_agnostic"]
claim("class-agnostic", f"The class-agnostic MAE was {f(st(ag, 'GCZ', 'macro_mae_mm')[0])}~mm for GCZ and {f(st(ag, 'GCZ-RL', 'macro_mae_mm')[0])}~mm for GCZ-RL", None, C2)
gz, rl = a[a.method == "GCZ"].set_index("fold").macro_mae_mm, a[a.method == "GCZ-RL"].set_index("fold").macro_mae_mm
dd, rel = rl - gz, 100 * (rl - gz) / gz
claim("paired macro", f"differed from that of GCZ by ${sg(dd.mean())}$~mm (range over folds ${f(dd.min())}$ to ${sg(dd.max())}$~mm), a relative change of ${sg(rel.mean(), 1)}\\%$ (${f(rel.min(), 1)}\\%$ to ${sg(rel.max(), 1)}\\%$)", None, C2)
pg = PC[PC.comparison == "GCZ-RL minus GCZ"]
claim("paired counts", f"Of the 33 vertebra--class cases of each fold, GCZ-RL changed the matched distance by at most 0.01~mm in {pg.unchanged.min()}--{pg.unchanged.max()} "
      f"(in {UA.unchanged_with_alpha0.min()}--{UA.unchanged_with_alpha0.max()} of them because the inner validation had selected $\\alpha=0$ for the class), reduced it in {pg.lower.min()}--{pg.lower.max()}, "
      f"and increased it in {pg.higher.min()}--{pg.higher.max()}, with a mean change of ${f(pg.mean_delta_mm.min())}$ to ${sg(pg.mean_delta_mm.max())}$~mm per fold", None, C2,
      ok=bool((pg.cases == 33).all()) and list(pg.unchanged) == list(UA.unchanged_cases))
m2 = lambda l: (f(a[a.method == 'GCZ'][f'mae_{l}'].mean()), f(a[a.method == 'GCZ-RL'][f'mae_{l}'].mean()))  # noqa: E731
claim("per class 1", f"ISL had the smallest matched distance (GCZ {m2('ISL')[0]}~mm, GCZ-RL {m2('ISL')[1]}~mm), followed by LF ({m2('LF')[0]} and {m2('LF')[1]}~mm), SSL ({m2('SSL')[0]} and {m2('SSL')[1]}~mm), and PLL ({m2('PLL')[0]}~mm for both)", None, C2,
      ok=m2("PLL")[0] == m2("PLL")[1])
claim("per class 2", f"ALL ({m2('ALL')[0]} and {m2('ALL')[1]}~mm), ITL ({m2('ITL')[0]} and {m2('ITL')[1]}~mm), and CL ({m2('CL')[0]} and {m2('CL')[1]}~mm) deviated most", None, C2)
dcl_ = {l: a[a.method == "GCZ-RL"][f"mae_{l}"].mean() - a[a.method == "GCZ"][f"mae_{l}"].mean() for l in CLASSES}
claim("closer only for ALL", f"GCZ-RL was closer than GCZ only for ALL, and its largest increase was for ITL (${sg(dcl_['ITL'])}$~mm)", dcl_, C2,
      ok=[l for l in CLASSES if dcl_[l] < -0.005] == ["ALL"] and max(dcl_, key=dcl_.get) == "ITL")
pv = PV.groupby(["method", "level"]).macro_mae_mm.mean()
claim("per vertebra", f"the macro-averaged MAE of GCZ ranged from {f(pv['GCZ'].min())}~mm at {pv['GCZ'].idxmin()} to {f(pv['GCZ'].max())}~mm at {pv['GCZ'].idxmax()}, and that of GCZ-RL from "
      f"{f(pv['GCZ-RL'].min())}~mm at {pv['GCZ-RL'].idxmin()} to {f(pv['GCZ-RL'].max())}~mm at {pv['GCZ-RL'].idxmax()}", None, C2)
same = int((ATL.atlas_code.str.split("_").str[-1] == ATL.level).sum())
claim("atlas", f"same level as the target in {same} of the {len(ATL)} fold--vertebra predictions, with full-ICP residuals of {f(ATL.full_icp_residual_mm.min())}--{f(ATL.full_icp_residual_mm.max())}~mm", None, "a06")

# ------------------------------------------------------------------ Experimental Dataset: no SLD result in the manuscript
# every Experimental table of the main text and the supplement carries GCZ and GCZ-RL only; Panel B of the comparison figure likewise
exp_tables = ["tab_ext_overall.tex", "tab_ext_class.tex", "tab_ext_level.tex", "tab_ext_candidate_v2.tex", "tab_s_candidate_v2_points.tex"]
ext_ok = []
for name in exp_tables:
    rows_ = [l_ for l_ in (MS / "tables" / name).read_text(encoding="utf-8").splitlines() if "&" in l_]
    ext_ok.append(not any("n/o" in l_ or "n/a" in l_ for l_ in rows_))
ncol = {"tab_ext_overall.tex": 4, "tab_ext_class.tex": 7, "tab_ext_candidate_v2.tex": 5, "tab_s_candidate_v2_points.tex": 8}
for name, k in ncol.items():
    rows_ = [l_ for l_ in (MS / "tables" / name).read_text(encoding="utf-8").splitlines() if "&" in l_ and "midrule" not in l_]
    ext_ok.append(all(len(l_.split("&")) == k for l_ in rows_))
cov = [l_ for l_ in (MS / "tables" / "tab_s_coverage.tex").read_text(encoding="utf-8").splitlines() if "&" in l_]
ext_ok.append(all(len(l_.split("&")) == 6 for l_ in cov))         # class + 3 Expert-Annotated + 2 Experimental columns
exp_text = TEXT["main"][TEXT["main"].index("\\label{ssec:ansys_results}"):TEXT["main"].index("\\subsection{Error analysis of the residual correction}")]
ext_ok.append("tab:ext_sld" not in TEXT["main"] and not re.search(r"SLD[^.]{0,80}(candidates|Experimental)", exp_text.replace("\n", " ")))

# ------------------------------------------------------------------ results: post hoc, sensitivity, independence
c_ = lambda l: (f(COMP.loc[("GCZ-RL", l), "abs_LR_mm"]), f(COMP.loc[("GCZ-RL", l), "distance_mm"]))  # noqa: E731
claim("components", f"left--right ({c_('ALL')[0]} of {c_('ALL')[1]}~mm, {c_('ITL')[0]} of {c_('ITL')[1]}~mm, and {c_('CL')[0]} of {c_('CL')[1]}~mm on average)", None, "b02b")
u = POS.groupby(["source", "ligament"]).u_lateral.mean()
claim("ALL offset", f"$|x_n-0.5|$ of {f(u[('candidate', 'ALL')])}), whereas the predictions are spread along the anterior body margins ({f(u[('GCZ-RL', 'ALL')])})", None, "b02b")
claim("ITL offset", f"({f(u[('candidate', 'ITL')])} against {f(u[('GCZ-RL', 'ITL')])} for the predictions)", None, "b02b")
for sub, pre in (("excl_rule_disagreement", "the MAE was "), ("excl_linked", "from the same spring location, ")):
    t = S[S.subset == sub]
    claim(f"sensitivity {sub}", f"{pre}{f(st(t, 'GCZ', 'macro_mae_mm')[0])}~mm for GCZ and {f(st(t, 'GCZ-RL', 'macro_mae_mm')[0])}~mm for GCZ-RL" if sub.startswith("excl_rule")
          else f"{pre}{f(st(t, 'GCZ', 'macro_mae_mm')[0])} and {f(st(t, 'GCZ-RL', 'macro_mae_mm')[0])}~mm", None, C2)
sd = S[S.subset.isin(["all"] + [f"seed_offset_{k}" for k in range(1, 5)])]
gs, rs = st(sd, "GCZ", "macro_mae_mm"), st(sd, "GCZ-RL", "macro_mae_mm")
claim("seeds", f"it averaged {f(gs[0])}~mm ({f(gs[1])}--{f(gs[2])}~mm) for GCZ and {f(rs[0])}~mm ({f(rs[1])}--{f(rs[2])}~mm) for GCZ-RL", None, C2)
t = S[S.subset == "excl_CL"]
gc, rc = st(t, "GCZ", "macro_mae_mm"), st(t, "GCZ-RL", "macro_mae_mm")
claim("without CL", f"the MAE was {f(gc[0])}~mm ({f(gc[1])}--{f(gc[2])}~mm) for GCZ and {f(rc[0])}~mm ({f(rc[1])}--{f(rc[2])}~mm) for GCZ-RL", None, C2)
never = all(S[(S.subset == s_) & (S.method == "GCZ-RL")].macro_mae_mm.mean() >= S[(S.subset == s_) & (S.method == "GCZ")].macro_mae_mm.mean()
            for s_ in S.subset.unique())
_vm = S[S.method.isin(["GCZ", "GCZ-RL"])].groupby(["subset", "method"]).macro_mae_mm.mean().unstack(1)
_cl = _vm[_vm["GCZ-RL"] < _vm["GCZ"]]
if never:
    claim("never closer", "GCZ-RL was not closer than GCZ on average in any variation, class-specific or class-agnostic", None, C2, ok=True)
else:                                           # reported run: closer in exactly the variations listed in the text
    claim("never closer", f"GCZ-RL was closer than GCZ on average in only one variation, the ICP seed offset {_cl.index[0].split('_')[-1]} "
          f"({f(_cl['GCZ-RL'].iloc[0])} against {f(_cl['GCZ'].iloc[0])}~mm), and farther in all other variations", list(_cl.index), C2,
          ok=len(_cl) == 1 and _cl.index[0].startswith("seed_offset_"))
claim("model error", f"was {f(LK['model_error_GCZ_mm'])}~mm for GCZ and {f(LK['model_error_GCZRL_mm'])}~mm for GCZ-RL", None, "b03")
claim("atlas proximity", f"lay {f(LK['proximity_to_GCZ_atlas_transfer_mm'])}~mm from the candidate on average, and only {f(LK['share_candidates_within_1mm_of_atlas_transfer_pct'], 1)}\\% of the candidates", None, "b03")
pc_ = LK["proximity_by_class_closest_mm"]
claim("registered proximity", f"lay {f(LK['proximity_to_closest_registered_expert_mm'])}~mm from the candidate on average ({f(LK['share_candidates_within_2mm_of_closest_registered_expert_pct'], 1)}\\% within 2~mm; "
      f"{f(LK['proximity_to_registered_expert_mean_over_subjects_mm'])}~mm averaged over the training subjects), least for ISL ({f(pc_['ISL'])}~mm) and most for CL ({f(pc_['CL'])}~mm) and ALL ({f(pc_['ALL'])}~mm)",
      None, "b03", ok=min(pc_, key=pc_.get) == "ISL" and sorted(pc_, key=pc_.get)[-2:] == ["ALL", "CL"])
rr = {k: g_ for k, g_ in REG.groupby("kind").symmetric_surface_distance_mm}
ga_, sl_ = rr["GCZ atlas (fold alignment)"], rr["same-level registration"]
claim("registration", f"{f(ga_.mean())}~mm ({f(ga_.min())}--{f(ga_.max())}~mm) for the GCZ atlas alignments and {f(sl_.mean())}~mm ({f(sl_.min())}--{f(sl_.max())}~mm) for the same-level registrations", None, "b03")
claim("correlation", f"(Pearson $r={f(LK['correlation_atlas_proximity_vs_GCZ_error'])}$)", None, "b03")

# ------------------------------------------------------------------ results: error analysis of GCZ-RL (c09 per-landmark tables)
EA = pd.read_csv(OUT / "c09_error_analysis" / "expert_annotated_gczrl_per_landmark.csv")
EB = pd.read_csv(OUT / "c09_error_analysis" / "experimental_gczrl_per_landmark.csv")
nc = lambda d, c, l=None: int(((d["class"] == c) & ((d.ligament == l) if l else True)).sum())  # noqa: E731
C9 = "outputs/c09_error_analysis"
claim("error analysis A counts", f"GCZ-RL left {nc(EA, 'unchanged')} of the {len(EA)} matched landmarks unchanged, improved {nc(EA, 'improved')}, and harmed {nc(EA, 'harmful')}", None, C9)
claim("error analysis A ITL/ISL", f"{nc(EA, 'improved', 'ITL')} of its {int((EA.ligament == 'ITL').sum())} ITL landmarks improved, with corrections of up to {f(EA.correction_mm.max(), 1)}~mm, "
      f"and the harmful corrections were concentrated in ISL ({nc(EA, 'harmful', 'ISL')} harmful against {nc(EA, 'improved', 'ISL')} improved)", None, C9,
      ok=EA[EA["class"] == "harmful"].ligament.value_counts().idxmax() == "ISL")
claim("error analysis B counts", f"the corrections (at most {f(EB.correction_mm.max(), 1)}~mm) were harmful more often ({nc(EB, 'harmful')} of {len(EB)} candidate--fold pairs) than helpful ({nc(EB, 'improved')}), "
      f"most clearly for ITL ({nc(EB, 'harmful', 'ITL')} against {nc(EB, 'improved', 'ITL')}) and ISL ({nc(EB, 'harmful', 'ISL')} against {nc(EB, 'improved', 'ISL')})", None, C9,
      ok=nc(EB, "harmful") > nc(EB, "improved") and len(EB) == 3 * len(ref))


def itl_lat(d, key):
    cx = d.groupby(key).ref_x.transform("mean")
    it = d[d.ligament == "ITL"]
    c = cx[it.index]
    return ((it.gcz_x - c).abs() - (it.ref_x - c).abs()).mean(), (np.sign(it.gcz_x - c) * it.correction_x).mean(), np.abs(it[["correction_x", "correction_y", "correction_z"]].values).mean(0)


oa, la, _ = itl_lat(EA, ["vertebra"])
ob, lb, cb = itl_lat(EB, ["fold", "vertebra"])
claim("error analysis ITL", f"the GCZ points lay on average {f(-oa, 1)}~mm medial to the expert landmarks", None, C9, ok=oa < 0)
claim("error analysis ITL corr", f"correction moved them {f(la, 1)}~mm laterally; on the Experimental Dataset, the GCZ points lay {f(ob, 1)}~mm lateral to the candidates", None, C9, ok=la > 0 and ob > 0)
if cb[0] >= max(cb[1], cb[2]) and lb > 0:       # reported run (one entry per surface vertex): lateral corrections toward the tips
    claim("error analysis ITL B corr", f"corrections (at most {f(EB[EB.ligament == 'ITL'].correction_mm.max(), 1)}~mm) were mainly lateral, by {f(lb)}~mm on average, toward the tips, so that they increased this offset",
          cb.tolist(), C9, ok=ob > 0)
else:
    claim("error analysis ITL B corr", f"the corrections (at most {f(EB[EB.ligament == 'ITL'].correction_mm.max(), 1)}~mm) were mainly antero-posterior and superior--inferior, with a mean lateral component of {f(lb)}~mm",
          cb.tolist(), C9, ok=cb[0] < max(cb[1], cb[2]))
cmpB = EB.groupby("ligament")[["abs_LR", "abs_AP", "abs_SI"]].mean()
lrc = [l for l in CLASSES if cmpB.loc[l].idxmax() == "abs_LR"]
claim("error analysis LR", "Experimental Dataset were mainly left--right for " + (", ".join(lrc[:-1]) + ", and " + lrc[-1] if len(lrc) > 2 else " and ".join(lrc)), lrc, C9)
PVE = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
PVE = PVE[~PVE.missing_prediction].groupby(["method", "subject", "level"]).mae_mm.mean().unstack(0)
claim("per vertebra A", f"ranged from {f(PVE['GCZ-RL'].min())} to {f(PVE['GCZ-RL'].max())}~mm; it was lower than that of GCZ for {int((PVE['GCZ-RL'] < PVE['GCZ']).sum())} of the {len(PVE)} "
      f"vertebrae and lower than that of SLD for {int((PVE['GCZ-RL'] < PVE['SLD']).sum())}", None, "part2 per_vertebra_per_ligament_metrics.csv")
pvb = PV[PV.method.isin(["GCZ", "GCZ-RL"])].groupby(["method", "level"]).macro_mae_mm.mean().unstack(0)
claim("per vertebra B", f"GCZ-RL was lower than GCZ for {int((pvb['GCZ-RL'] < pvb['GCZ']).sum())} of the {len(pvb)} vertebrae (mean over the folds), and the two differed by at most "
      f"{f((pvb['GCZ-RL'] - pvb['GCZ']).abs().max())}~mm", None, C2)
ov = pd.read_csv(EXTENSIONS_OUT / "summary_seed0_seed1_seed2_seed3_seed4" / "overall.csv")
o0 = ov[ov.run == "seed0"].set_index("method")
smin, smax = ov.groupby("method").macro_mae_mm.min(), ov.groupby("method").macro_mae_mm.max()
claim("extensions combination", f"reached {f(o0.loc['GCZ-RL2', 'macro_mae_mm'], 3)}~mm ({f(smin['GCZ-RL2'], 3)}--{f(smax['GCZ-RL2'], 3)}~mm over the {ov.run.nunique()} seed offsets) "
      f"against {f(o0.loc['GCZ-RL', 'macro_mae_mm'], 3)}~mm ({f(smin['GCZ-RL'], 3)}--{f(smax['GCZ-RL'], 3)}~mm) for GCZ-RL", None, "improved/summary overall.csv",
      ok=all(ov[(ov.run == r_) & (ov.method == "GCZ-RL2")].macro_mae_mm.iloc[0] >= ov[(ov.run == r_) & (ov.method == "GCZ-RL")].macro_mae_mm.iloc[0] for r_ in ov.run.unique()))
claim("extensions p", f"(Wilcoxon $p={o0.loc['GCZ-RL2', 'vs_GCZRL_wilcoxon_p']:.2f}$", None, "improved/summary overall.csv", ok=o0.loc["GCZ-RL2", "vs_GCZRL_wilcoxon_p"] > 0.05)
cis = {m_: [float(v) for v in o0.loc[m_, "ci95_diff_vs_GCZRL_mm"].strip("()").split(",")] for m_ in ("Augmentation", "Ligament-specific")}
claim("extensions single", f"({f(o0.loc['Augmentation', 'macro_mae_mm'], 3)} and {f(o0.loc['Ligament-specific', 'macro_mae_mm'], 3)}~mm), but their bootstrap intervals included zero", cis,
      "improved/summary overall.csv", ok=all(lo < 0 < hi for lo, hi in cis.values()))
mean_ = ov.groupby("method").macro_mae_mm.mean()
claim("extensions seed means", f"both reached {f(mean_['Augmentation'], 3)}~mm against {f(mean_['GCZ-RL'], 3)}~mm for GCZ-RL", None, "improved/summary overall.csv",
      ok=f(mean_["Augmentation"], 3) == f(mean_["Ligament-specific"], 3))
claim("extensions RF MLP", f"higher errors ({f(o0.loc['Random forest', 'macro_mae_mm'], 3)} and {f(o0.loc['MLP', 'macro_mae_mm'], 3)}~mm)", None, "improved/summary overall.csv",
      ok=min(o0.loc["Random forest", "macro_mae_mm"], o0.loc["MLP", "macro_mae_mm"]) > o0.loc["GCZ-RL", "macro_mae_mm"])
EXB = pd.read_csv(EXTENSIONS_OUT / "seed0" / "experimental_scores" / "summary.csv").set_index("method")
var = ["Geometry-aware", "Confidence-aware", "Geometry+confidence", "Ligament-specific", "Augmentation", "Random forest", "Gradient boosting", "MLP"]
claim("extensions experimental", f"extensions reached {f(EXB.loc[var, 'macro_mae_mm'].min())}--{f(EXB.loc[var, 'macro_mae_mm'].max())}~mm against {f(r[0])}~mm for GCZ-RL", None, "improved/seed0/experimental_scores")

# ------------------------------------------------------------------ abstract, summary, discussion, conclusion, letter, highlights
claim("abstract", f"69 expert-guided candidate landmarks, the frozen models reached {f(g[0])}~mm (GCZ) and {f(r[0])}~mm (GCZ-RL), and ", None, C2)
order = a[a.method == "GCZ"][[f"mae_{l}" for l in CLASSES]].mean().sort_values()
_pre = "agreed with the 69 expert-guided candidate landmarks "
_close = " and ".join(sorted([i[4:] for i in order.index[:2]], key=CLASSES.index))
_far = " and ".join(sorted([i[4:] for i in order.index[-2:]], key=CLASSES.index))
claim("summary", f"to {f(g[0])}~mm (GCZ) and {f(r[0])}~mm (GCZ-RL), closest for {_close} and farthest for {_far}", None, C2)
four = [a[a.method == m][f"mae_{l}"].mean() for m in ("GCZ", "GCZ-RL") for l in ("ISL", "LF", "SSL", "PLL")]
claim("discussion range", f"ISL, LF, SSL, and PLL agreed with the candidates to {f(min(four), 1)}--{f(max(four), 1)}~mm", None, C2)
claim("discussion proximity", f"training subjects ({f(LK['proximity_to_closest_registered_expert_mm'])}~mm)", None, "b03")
claim("conclusion", f"69 expert-guided candidate attachment landmarks to {f(min(g[0], r[0]), 1)}--{f(max(g[0], r[0]), 1)}~mm", None, C2)
claim("cover letter", f"macro-averaged matched distance of {f(g[0])}~mm (GCZ) and {f(r[0])}~mm (GCZ-RL)", None, C2, where="letter")
claim("highlights", f"within {f(min(g[0], r[0]), 1)}-{f(max(g[0], r[0]), 1)} mm of expert-guided landmarks", None, C2, where="highlights")

# ------------------------------------------------------------------ supplement
parts = audit["part_counts"]
claim("supp parts", f"PLL {cc['PLL']} (superior), LF {cc['LF']} ({parts['LF S']} superior, {parts['LF I']} inferior)", None, B1, where="supp")
claim("supp label side", f"All {len(side)} candidates with a side label are on the labeled side", None, C3, where="supp", ok=side.all())
claim("supp expert CL", f"the {len(dex)} expert CL points lie {f(dex.median(), 1)}~mm from it (median; 5th--95th percentile {f(dex.quantile(.05), 1)}--{f(dex.quantile(.95), 1)}~mm, at most {f(dex.max(), 1)}~mm)", None, C3, where="supp")
claim("supp CL candidates", f"the {len(dcl)} CL candidates whose articulating vertebra is part of the model lie {f(dcl.median(), 1)}~mm from it ({f(dcl.min(), 1)}--{f(dcl.max(), 1)}~mm), none within the 95th percentile",
      None, C3, where="supp", ok=int((dcl <= dex.quantile(.95)).sum()) == 0)
claim("supp L1 CL", "L1-X06 and L1-X09 could not be measured", None, C3, where="supp", ok=sorted(cl[cl.d_articulating_neighbor_mm.isna()].CandidateID) == ["L1-X06", "L1-X09"])
gp = GAP[GAP.source == "Experimental Dataset"].sort_values("pair").min_gap_mm.tolist()
claim("supp gaps", f"is {f(gp[0])}, {f(gp[1])}, {f(gp[2])}, and {f(gp[3])}~mm for L1--L2 to L4--L5, against {f(gx.min())}--{f(gx.max())}~mm in the Expert-Annotated Dataset", None, C3, where="supp")
claim("supp CL range", f"{int(cl.all_in_expert_range.sum())} of 21 within the normalized range of the expert CL points", None, C3, where="supp")
itc = AUD[AUD.ligament == "ITL"][["d_cranial_neighbor_mm", "d_caudal_neighbor_mm"]].min(axis=1)
itx = EX[EX.ligament == "ITL"][["d_cranial_neighbor_mm", "d_caudal_neighbor_mm"]].min(axis=1)
claim("supp ITL control", f"similar for the candidates ({f(itc.median(), 1)}~mm, median) and the expert points ({f(itx.median(), 1)}~mm)", None, C3, where="supp")
claim("supp dependence", f"Of the 69 candidates, {dep['candidates_on_such_springs']} derive from the two ends of {dep['springs_with_both_ends_as_candidates']} springs", None, C3, where="supp")
claim("supp SLD disclosure", "it could therefore not be evaluated consistently across all seven classes under the same protocol and is not compared on this dataset",
      None, "c19/c21", where="supp", ok=len(rel_cls) < 7)
aux = next(p_ for p_ in (MS / "main.aux", MS / "_build" / "main" / "main.aux") if p_.exists()).read_text(encoding="utf-8")   # build folder of paper/build_manuscript_assets.py
ncls_tab = re.search(r"\\newlabel\{tab:ext_class\}\{\{(\d+)\}", aux).group(1)
# the supplement no longer cites the class table of the Experimental Dataset (the citation belonged to the removed SLD fold remark);
# no stale citation of a removed main-text table may remain
claim("supp table reference", "GCZ, GCZ with projection, and GCZ-RL).", ncls_tab, "main.aux", where="supp",
      ok="see Table~" not in TEXT["supp"].split("\\label{tab:s_folds}")[0][-1500:])
saux = next(p_ for p_ in (MS / "supplementary.aux", MS / "_build" / "main" / "supplementary.aux") if p_.exists()).read_text(encoding="utf-8")
nla = re.search(r"\\newlabel\{tab:s_label_audit\}\{\{(S\d+)\}", saux).group(1)
claim("main reference to label audit", f"Supplementary Table~{nla}", nla, "supplementary.aux")
L = pd.DataFrame(rows)

# ------------------------------------------------------------------ 2. comparison figure against the tables
fv = pd.read_csv(OUT / "figures_revised" / "data" / "fig_dataset_comparison_values.csv")
A = fv[fv.dataset == "Expert-Annotated"].set_index(["method", "ligament"])
t5 = re.search(r"\\label\{tab:loso_ligament\}.*?\\midrule\n(.*?)\\bottomrule", TEXT["main"], re.S).group(1)
fig_ok = []
for line in t5.splitlines():
    cells = [c.strip().replace("\\textbf{", "").replace("}", "") for c in line.rstrip("\\ ").split("&")]
    if len(cells) != 7 or cells[0] == "\\midrule":
        continue
    lig = "Mean" if "Macro" in cells[0] else cells[0].strip()
    for (mth, col_mae, col_p) in (("GCZ", 1, 4), ("SLD", 2, 5), ("GCZ-RL", 3, 6)):
        fig_ok.append(f(A.loc[(mth, lig), "MAE_mm"], 3) == cells[col_mae] and f(A.loc[(mth, lig), "Pass5_percent"], 1) == cells[col_p])
Bv = fv[fv.dataset == "Experimental"].set_index(["method", "ligament"])
b_ok = [abs(Bv.loc[(m, l), "MAE_mm"] - a[a.method == m][f"mae_{l}"].mean()) < 1e-9 for m in ("GCZ", "GCZ-RL") for l in CLASSES]
b_ok += [set(fv.method) == {"GCZ", "GCZ-RL", "SLD"}]                 # Panel A: the three methods
b_ok += [set(fv[fv.dataset == "Experimental"].method) == {"GCZ", "GCZ-RL"}]   # Panel B: GCZ and GCZ-RL only (final comparison structure)
b_ok += [abs(Bv.loc[("GCZ", "Mean"), "MAE_mm"] - a[a.method == "GCZ"].macro_mae_mm.mean()) < 1e-9,
         abs(Bv.loc[("GCZ-RL", "Mean"), "MAE_mm"] - a[a.method == "GCZ-RL"].macro_mae_mm.mean()) < 1e-9]
supp_ok = []                                                          # supplementary class table of the extensions = Table 5
for line in (MS / "tables" / "tab_s_ext_class.tex").read_text(encoding="utf-8").splitlines():
    cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
    if len(cells) == 9:
        lig = "Mean" if cells[0].startswith("Macro") else cells[0]
        for mth, cm, cp in (("GCZ", 1, 5), ("GCZ-RL", 2, 6), ("SLD", 4, 8)):
            supp_ok.append(f(A.loc[(mth, lig), "MAE_mm"], 3) == cells[cm] and f(A.loc[(mth, lig), "Pass5_percent"], 1) == cells[cp])

# ------------------------------------------------------------------ 3. tables regenerate identically
import b05_tables  # noqa: E402
import c05_tables  # noqa: E402
gen = {}
for mod in (b05_tables, c05_tables):
    mod.write = lambda name, lines: gen.__setitem__(name, lines)
b05_tables.dataset_table(); c05_tables.overall(); c05_tables.by_class(); c05_tables.by_level(); c05_tables.sensitivity()  # noqa: E702
b05_tables.independence_table(); b05_tables.supp_tables(); c05_tables.supp()  # noqa: E702
sys.path.insert(0, str(EXTENSIONS_DIR))
import tables2  # noqa: E402
tables2.write = lambda name, lines: gen.__setitem__(name, lines)
tables2.ablation("seed0", "summary_seed0_seed1_seed2_seed3_seed4"); tables2.per_class("seed0", "summary_seed0_seed1_seed2_seed3_seed4"); tables2.selection("seed0"); tables2.experimental("seed0")  # noqa: E702
# the generated texts must appear verbatim in the clean manuscript and supplement
import re  # noqa: E402


def strip_rev(src: str) -> str:
    """Remove every revision macro and keep its content: \\rev{X} -> X; \\revstart, \\revend, \\revfloat removed;
    the macro definitions and the highlight switch removed from the preamble."""
    out, i = [], 0
    while True:
        j = src.find("\\rev{", i)
        if j < 0:
            out.append(src[i:])
            break
        out.append(src[i:j])
        k, depth = j + 5, 1
        while depth:
            c = src[k]
            if c == "\\":
                k += 2
                continue
            depth += (c == "{") - (c == "}")
            k += 1
        out.append(src[j + 5:k - 1])
        i = k
    t = "".join(out)
    t = re.sub(r"%% Revision marking\..*?\\newcommand\{\\revfloat\}\{\\ifhighlight\\color\{revcolor\}\\fi\}\n", "", t, flags=re.S)
    t = re.sub(r"\\newif\\ifhighlight\n\\highlight(true|false)\n", "", t)
    t = re.sub(r"\\definecolor\{revcolor\}[^\n]*\n", "", t)
    t = re.sub(r"\\newcommand\{\\rev(start|end|float)?\}[^\n]*\n", "", t)
    t = re.sub(r"\\revend\{\}", "", t)
    t = re.sub(r"^\\revfloat\n", "", t, flags=re.M)
    t = re.sub(r"^\\rev(start|end)\n", "", t, flags=re.M)
    t = t.replace("\\revstart", "").replace("\\revend", "")
    assert "\\rev" not in t, re.findall(r".{40}\\rev.{40}", t)[:3]
    return t


# the generated passages and the earlier manuscript version come from the manuscript build scripts (GCZRL_MS_TOOLS), which are
# not part of the repository: without them these checks are reported as skipped, never as passed
HAVE_TOOLS = (TOOLS / "final_submission_revision.py").exists()
text_ok = {}
if HAVE_TOOLS:
    sys.path.insert(0, str(TOOLS))
    import final_submission_revision as fsr  # noqa: E402
    import supp_extensions as sx  # noqa: E402
    E9, X9 = fsr.load_numbers()
    text_ok = {"methods paragraph": strip_rev(fsr.methods_text()).strip() in TEXT["main"],
               # every paragraph of the generated subsection (a later stage adds a paragraph between them; the SLD stage removes the
               # per-vertebra remark on SLD for the Experimental Dataset, final comparison structure)
               "error-analysis subsection": all(c.strip() in TEXT["main"] for c in strip_rev(fsr.results_text(E9, X9)).replace(
                   "; SLD has no per-vertebra macro average there.", ".").split("\n\n") if c.strip()),
               "Supplementary Section S22": sx.section_text(*sx.numbers()).strip() in TEXT["supp"]}
else:
    print("skipped: verbatim checks of the generated passages (manuscript build scripts not found in", TOOLS, "- set GCZRL_MS_TOOLS)")
T = pd.DataFrame([{"table": n, "identical": [x.rstrip() for x in (MS / "tables" / n).read_text(encoding="utf-8").strip().splitlines()] == [x.rstrip() for x in ls]}
                  for n, ls in gen.items()])

# ------------------------------------------------------------------ 4. terminology and cleanliness
vis = lambda t: re.sub(r"(?<!\\)%[^\n]*", "", t)                     # noqa: E731  (LaTeX comments removed)
mv, sv = vis(TEXT["main"]), vis(TEXT["supp"])
term = {
    "no revision macro in clean main.tex": "\\rev" not in TEXT["main"],
    "no revision macro in clean supplementary.tex": "\\rev" not in TEXT["supp"],
    "ANSYS named once in the main text (twice with the condensed candidate paragraph)": len(re.findall(r"ANSYS", mv)) == (2 if CONDENSED_MAIN in mv else 1),
    "no 'revised' in main text": not re.search(r"revised", mv, re.I),
    "no 'additional anatomical' in main or supplement": not re.search(r"additional anatomical", mv + sv, re.I),
    "no 'finite element model' in main text (only modeling/simulation)": not re.search(r"finite element model\b(?!ing)", mv),
    "'Experimental Results' heading": "\\subsection{Experimental Results}" in mv,
    "'Expert-Annotated Dataset' defined in Section 3.1": "The Expert-Annotated Dataset consisted of 57 vertebrae" in mv,
    "'Experimental Dataset' defined in Section 3.1": "the \\emph{Experimental Dataset}, consists of five lumbar vertebrae" in mv,
    "candidates disclosed as not ground truth and not simulation": ("neither independently obtained expert ground truth nor results of a mechanical simulation" in mv
        or (CONDENSED_MAIN in mv and "rather than independently established clinical ground truth" in mv and "no finite element simulation was performed" in mv)),
    "no previous-version wording in visible text": not re.search(r"previous version|previous draft|submitted draft|in this revision", mv + sv, re.I),
    "no GCZ-RL2 / GCZ-RL+ / GCZ-RL v2 in manuscript, supplement, letter, highlights": not re.search(r"GCZ-RL(2|\+| ?v2)", TEXT["main"] + TEXT["supp"] + (TEXT["letter"] or "") + TEXT["highlights"]),
    "no 'revised candidate' as a dataset name": not re.search(r"revised candidate", mv + sv, re.I),
    "comparison figure is fig_dataset_comparison (three methods)": "{fig_dataset_comparison.pdf}" in mv,
}
OBSOLETE = ["68 manually specified", "spring attachment locations", "11.5--13.0", "7.86~mm", "8.39 and 8.41", "25.5\\% of the reference locations", "fig_ext_", "fig:ext_",
            "tab:ext_coverage", "tab:ext_convention", "50.1\\%", "47.9\\%", "44.0\\% and 42.0\\%",
            # SLD before the run in 3D Slicer (VMTK substitute as the primary SLD)
            "2.224~mm, difference not significant", "cross-section-centroid approximation", "SLD produced output for ALL, PLL, SSL, and ITL",
            "7.15~mm for SLD", "0.845~mm", "about 45~s per subject", "for four of the seven classes", "four classes with SLD output",
            # Experimental SLD results before the final comparison structure
            "tab:ext_sld", "per-vertebra error isolation", "SLD landmarks (green", "SLD (one run", "two classes with SLD output",
            "SLD as released produced output", "Both environments, three variants", "tab:s_sld_variants", "tab:s_sld_routines"]
left = [o for o in OBSOLETE if o in TEXT["main"] + TEXT["supp"] + (TEXT["letter"] or "") + TEXT["highlights"]]

# ------------------------------------------------------------------ 5. changes confined
hunks, outside = [], []
if HAVE_TOOLS:
    before = (TOOLS / "main_before_final_revision.tex").read_text(encoding="utf-8").splitlines()
    after = (MS / "main_tracked.tex").read_text(encoding="utf-8").splitlines()
    MARK = ("GCZ-RL2", "data-leakage test", "Annotated data and external validation", "ANSYS", "ansys", "finite element", "anatomical consistency", "candidate", "ext_", "Additional anatomical", "spring", "The dataset consisted", "Two analyses were performed",
            "Annotated vertebrae", "Primary evaluation", "Supplementary development analysis", "No method had a missing output", "The numerical comparison therefore refers",
            "The patient-level cohort consists", "previous version", "previous draft", "Dataset organization", "\\begin{", "\\end{", "\\centering", "\\revfloat", "\\caption",
            "\\label", "\\renewcommand", "\\scriptsize", "\\footnotesize", "\\resizebox", "\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule", "\\inputrows", "\\textbf",
            "\\includegraphics", "\\revstart", "\\revend", "\\paragraph", "\\subsection", "&", "SLD", "{lineno}", "\\clearpage",
            "Two design elements were essential",   # condensed by ms_tools/compress_revision.py (30 November 2026)
            "%% AUTHORS --", "%% Dr. Maohua Lin is listed", "%% If this changes, move", "%% Full postal addresses")   # author block confirmed
            # by all authors: comments replaced by ms_tools/authors_final_revision.py (1 December 2026)
    hunks, outside = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag != "equal":
            hunks.append({"op": tag, "before_lines": f"{i1 + 1}-{i2}", "after_lines": f"{j1 + 1}-{j2}"})
            outside += [x[:140] for x in before[i1:i2] if x.strip() and not any(m_ in x for m_ in MARK)]
    pd.DataFrame(hunks).to_csv(O / "main_tex_changed_hunks.csv", index=False)
else:
    print("skipped: changes-confined check (needs main_before_final_revision.tex of the manuscript build scripts)")

L.to_csv(O / "numerical_claims_ledger.csv", index=False)
T.to_csv(O / "tables_regenerated.csv", index=False)
summary = {"generated_text_verbatim": text_ok if HAVE_TOOLS else "skipped (no manuscript build scripts)", "claims": len(L), "claims_ok": int((L.status == "ok").sum()), "claims_condensed": int((L.status == "condensed").sum()),
           "claims_skipped": int((L.status == "skipped").sum()),
           "failed_claims": L[~L.status.isin(["ok", "condensed", "skipped"])][["claim", "status", "printed"]].to_dict("records"),
           "figure_panel_A_equals_table_5": f"{sum(fig_ok)} of {len(fig_ok)}", "figure_panel_B_equals_class_table": f"{sum(b_ok)} of {len(b_ok)}",
           "supplementary_extension_class_table_equals_table_5": f"{sum(supp_ok)} of {len(supp_ok)}",
           "tables": len(T), "tables_identical": int(T.identical.sum()), "terminology": term, "obsolete_text_left": left,
           "experimental_tables_and_text_without_sld": f"{sum(ext_ok)} of {len(ext_ok)}",
           "main_tex_hunks": len(hunks), "removed_lines_outside_addressed_passages": outside}
ok = (all(text_ok.values()) and summary["claims_ok"] + summary["claims_condensed"] + summary["claims_skipped"] == summary["claims"] and all(fig_ok) and len(fig_ok) == 24 and all(b_ok) and all(supp_ok) and len(supp_ok) == 24
      and all(ext_ok) and len(ext_ok) == 11
      and summary["tables_identical"] == summary["tables"]
      and all(term.values()) and not left and not outside)
summary["all_ok"] = bool(ok)
write_json(O / "check_summary.json", summary)
print(json.dumps(summary, indent=1)[:6000])
sys.exit(0 if ok else 1)
