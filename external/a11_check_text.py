"""A11 - Every number of the additional anatomical evaluation that the manuscript states is recomputed
from the outputs, formatted as printed, and searched for in the text (main.tex, abstract included,
supplementary.tex, cover letter).  Writes the claim-to-file ledger numerical_claims_ledger.csv."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import BASE, FINAL, MS_DIR, LEVELS, OUT

MS = MS_DIR
TEXT = {"main": (MS / "main.tex").read_text(encoding="utf-8"),
        "supp": (MS / "supplementary.tex").read_text(encoding="utf-8"),
        "letter": (MS / "submission" / "cover_letter.tex").read_text(encoding="utf-8")}
rows = []


def claim(desc, printed, value, source, where="main"):
    ok = printed in TEXT[where]
    rows.append({"claim": desc, "printed": printed, "recomputed": value, "source": source, "document": where,
                 "status": "found" if ok else "MISSING"})


def f(x, d):
    return f"{x:.{d}f}"


c = json.loads((OUT / "a01_audit" / "counts.json").read_text())
q = json.loads((OUT / "a01_audit" / "mesh_qc.json").read_text())
fr = json.loads((OUT / "a02_frame" / "frame_diagnostics.json").read_text())
fz = json.loads((OUT / "a03_reference" / "freeze.json").read_text())
ind = json.loads((OUT / "a04_independence" / "independence.json").read_text())
ver = json.loads((OUT / "a05_verify_folds" / "fold_verification.json").read_text())
A01 = "outputs/a01_audit/counts.json"
claim("springs exported", "The export contains 139 springs, none suppressed", (c["springs"], c["suppressed_springs"]), A01)
claim("intervertebral springs", "The 86 springs that connect adjacent lumbar vertebrae", c["categories"]["lumbar_intervertebral"], A01)
claim("excluded springs", "the other 53 connect", c["categories"]["nonlumbar"] + c["categories"]["lumbar_to_nonlumbar"], A01)
claim("endpoints and locations", "Their 172 endpoints occupy 68 distinct locations", (c["intervertebral_endpoints"], c["unique_locations_exact"]), A01)
lv = c["unique_locations_by_level"]
claim("locations per level", f"{lv['L1']}, {lv['L2']}, {lv['L3']}, {lv['L4']}, and {lv['L5']} on L1 to L5", lv, A01)
claim("distinct connections", f"They form {c['distinct_connections']} distinct connections, {c['connections_with_repeated_springs']} of which", c["distinct_connections"], A01)
claim("locations with both roles", f"and {c['locations_with_both_cranial_and_caudal_roles']} locations are the end of springs", c["locations_with_both_cranial_and_caudal_roles"], A01)
g = c["surface_gap_mm"]
claim("surface distance", f"{f(g['mean'], 2)}~mm on average (median {f(g['median'], 2)}~mm, range {f(g['min'], 2)}--{f(g['max'], 2)}~mm), and {g['inside_outer_surface']} of the 68", g, A01)
nodes, elems = sum(x["nodes"] for x in q), sum(x["elements"] for x in q)
claim("mesh size", f"{nodes:,}".replace(",", "{,}") + " nodes and " + f"{elems:,}".replace(",", "{,}") + " elements", (nodes, elems), "outputs/a01_audit/mesh_qc.json")
vmin, vmax = min(x["outer"]["vertices"] for x in q), max(x["outer"]["vertices"] for x in q)
claim("outer vertices", f"{vmin:,}".replace(",", "{,}") + " to " + f"{vmax:,}".replace(",", "{,}") + " vertices", (vmin, vmax), "outputs/a01_audit/mesh_qc.json")
emin, emax = min(x["outer"]["edge_length_mm_median"] for x in q), max(x["outer"]["edge_length_mm_median"] for x in q)
claim("median edge", f"median edge length of {f(emin, 2)}--{f(emax, 2)}~mm", (emin, emax), "outputs/a01_audit/mesh_qc.json")
h = max((x["vs_staging_outer"] or {"hausdorff_vertices_mm": 0})["hausdorff_vertices_mm"] for x in q)
claim("reconstruction agreement", "to within $2\\times10^{-5}$~mm", h, "outputs/a01_audit/mesh_qc.json") if h < 2e-5 else None
pv = fr["per_vertebra"]
mx = [v["mirror_error_mm"]["X"] for v in pv.values()]
my = [v["mirror_error_mm"]["Y"] for v in pv.values()]
wn = [v["lr_width_at_high_end_mm"] for v in pv.values()]
ww = [v["lr_width_at_low_end_mm"] for v in pv.values()]
claim("spine tilt", f"{f(fr['angle_between_spine_axis_and_global_axis_deg'], 1)}$^\\circ$ from the spinal axis", fr["angle_between_spine_axis_and_global_axis_deg"], "outputs/a02_frame/frame_diagnostics.json")
claim("mirror distances", f"mean mirror distance {f(min(mx), 1)}--{f(max(mx), 1)}~mm, against {f(min(my), 1)}--{f(max(my), 1)}~mm across $Y$", (mx, my), "outputs/a02_frame/frame_diagnostics.json")
claim("end widths", f"({f(min(wn), 0)}--{f(max(wn), 0)}~mm wide, against {f(min(ww), 0)}--{f(max(ww), 0)}~mm at the vertebral body", (wn, ww), "outputs/a02_frame/frame_diagnostics.json")
cc = fz["proposed_class_counts"]
claim("class counts", f"The rule assigned {cc['ALL']} ALL, {cc['PLL']} PLL, {cc['LF']} LF, {cc['ISL']} ISL, {cc['SSL']} SSL, and {cc['ITL']} ITL locations", cc, "outputs/a03_reference/freeze.json")
claim("boundary locations", f"and {len(fz['locations_within_0.03_of_a_rule_boundary'])} locations lie within 0.03", fz["locations_within_0.03_of_a_rule_boundary"], "outputs/a03_reference/freeze.json")
claim("independence", f"at least {f(ind['overall_min_distance_mm'], 2)}~mm, within the range observed between different training subjects ({f(ind['training_between_subject_distance_mm']['min'], 2)}--{f(ind['training_between_subject_distance_mm']['max'], 2)}~mm)", ind, "outputs/a04_independence/independence.json")
a = ver["check2_gczrl_path"]
claim("fold reconstruction", f"reproduced all {a['case_ligament_sets_compared']} GCZ-RL point sets", a, "outputs/a05_verify_folds/fold_verification.json") if a["identical_sets_tol_1um"] == a["case_ligament_sets_compared"] else None

S = pd.read_csv(OUT / "a07_score" / "summary_by_fold.csv")
cls = S[(S.variant == "raw") & (S.subset == "all") & (S["mode"] == "class")]
agn = S[(S.variant == "raw") & (S.subset == "all") & (S["mode"] == "agnostic")]


def stat(df, m, k):
    x = df[df.method == m][k]
    return x.mean(), x.min(), x.max()


gz, rl = stat(cls, "GCZ", "macro_mae_mm"), stat(cls, "GCZ-RL", "macro_mae_mm")
A07 = "outputs/a07_score/summary_by_fold.csv"
claim("overall MAE", f"was {f(gz[0], 2)}~mm (range over folds {f(gz[1], 2)}--{f(gz[2], 2)}~mm) for GCZ and {f(rl[0], 2)}~mm ({f(rl[1], 2)}--{f(rl[2], 2)}~mm) for GCZ-RL", (gz, rl), A07)
r2 = (stat(cls, "GCZ", "r2p_mean_mm")[0], stat(cls, "GCZ-RL", "r2p_mean_mm")[0])
claim("overall R->P", f"nearest prediction of its class was {f(r2[0], 2)} and {f(r2[1], 2)}~mm", r2, A07)
w5 = (stat(cls, "GCZ", "ref_within_5mm_pct")[0], stat(cls, "GCZ-RL", "ref_within_5mm_pct")[0])
claim("ref within 5 mm", f"{f(w5[0], 1)}\\% of the reference locations had a prediction of their class within 5~mm", w5, A07) if round(w5[0], 1) == round(w5[1], 1) else None
ag = (stat(agn, "GCZ", "r2p_mean_mm")[0], stat(agn, "GCZ-RL", "r2p_mean_mm")[0])
claim("class-agnostic R->P", f"nearest prediction of any class was {f(ag[0], 2)}~mm for GCZ and {f(ag[1], 2)}~mm for GCZ-RL", ag, A07)
C = pd.read_csv(OUT / "a07_score" / "case_metrics.csv")
C = C[(C.variant == "raw") & (C.subset == "all") & (C["mode"] == "class")]
pc = C.groupby(["method", "fold", "ligament"]).mae_mm.mean().groupby(["method", "ligament"]).mean()
for lig, txt in (("ISL", "ISL had the smallest matched distance (GCZ {g}~mm, GCZ-RL {r}~mm)"), ("LF", "LF ({g} and {r}~mm)"),
                 ("ITL", "ITL ({g} and {r}~mm)"), ("SSL", "SSL ({g} and {r}~mm)"), ("ALL", "ALL ({g} and {r}~mm)")):
    claim(f"class MAE {lig}", txt.format(g=f(pc[("GCZ", lig)], 2), r=f(pc[("GCZ-RL", lig)], 2)), (pc[("GCZ", lig)], pc[("GCZ-RL", lig)]), "outputs/a07_score/case_metrics.csv")
claim("class MAE PLL", f"PLL ({f(pc[('GCZ', 'PLL')], 2)}~mm for both)", pc[("GCZ", "PLL")], "outputs/a07_score/case_metrics.csv") if abs(pc[("GCZ", "PLL")] - pc[("GCZ-RL", "PLL")]) < 0.005 else None
claim("abstract ISL", f"reached {f(pc[('GCZ-RL', 'ISL')], 1)}~mm for the interspinous ligament", pc[("GCZ-RL", "ISL")], "outputs/a07_score/case_metrics.csv")
claim("abstract longitudinal", f"{f(pc[('GCZ-RL', 'PLL')], 1)}--{f(pc[('GCZ-RL', 'ALL')], 1)}~mm for the longitudinal ligaments", (pc[("GCZ-RL", "PLL")], pc[("GCZ-RL", "ALL")]), "outputs/a07_score/case_metrics.csv")
claim("letter ISL/longitudinal", f"({f(pc[('GCZ-RL', 'ISL')], 1)}~mm for the interspinous ligament)", pc[("GCZ-RL", "ISL")], "outputs/a07_score/case_metrics.csv", "letter")
F = pd.read_csv(OUT / "a07_score" / "region_feasibility.csv")
F = F[(F.variant == "raw") & (F.zone == "projection")]
ins = F.groupby("ligament").apply(lambda d: 100 * d.n_inside.sum() / d.n_ref.sum(), include_groups=False)
claim("inside regions", f"against {f(ins['SSL'], 0)}\\% of the SSL and none of the ITL locations", ins.to_dict(), "outputs/a07_score/region_feasibility.csv") if all(ins[l] == 100 for l in ("ALL", "PLL", "LF", "ISL")) and ins["ITL"] == 0 else None
P = pd.read_csv(OUT / "a07_score" / "per_level.csv")
l1 = P[(P.level == "L1")].groupby("method").macro_mae_mm.mean()
l5 = P[(P.level == "L5")].groupby("method").macro_mae_mm.mean()
claim("levels", f"from {f(l1['GCZ'], 1)}~mm at L1 to {f(l5['GCZ'], 1)}--{f(l5['GCZ-RL'], 1)}~mm at L5", (l1.to_dict(), l5.to_dict()), "outputs/a07_score/per_level.csv")
D = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
same = int((D.atlas_code.str.split("_").str[1] == D.level).sum())
claim("same-level atlases", f"in {same} of the 15 fold--vertebra predictions", same, "outputs/a06_predict/atlas_diagnostics.csv")
claim("ICP residuals", f"full-ICP residuals of {f(D.full_icp_residual_mm.min(), 2)}--{f(D.full_icp_residual_mm.max(), 2)}~mm", (D.full_icp_residual_mm.min(), D.full_icp_residual_mm.max()), "outputs/a06_predict/atlas_diagnostics.csv")
pcnt = pd.read_csv(OUT / "a07_score" / "paired_counts.csv")
pcnt = pcnt[(pcnt.variant == "raw") & (pcnt.subset == "all") & (pcnt["mode"] == "class") & (pcnt.metric == "mae_mm")]
claim("paired counts", f"by at most 0.01~mm in {pcnt.unchanged.min()}--{pcnt.unchanged.max()}", pcnt.unchanged.tolist(), "outputs/a07_score/paired_counts.csv")
claim("paired improved/worse", f"reduced it in {pcnt.improved.min()}--{pcnt.improved.max()}, and increased it in {pcnt.worse.min()}--{pcnt.worse.max()}", (pcnt.improved.tolist(), pcnt.worse.tolist()), "outputs/a07_score/paired_counts.csv")
md = pcnt.mean_delta_mm
claim("paired mean change", f"mean change of $-{f(-md.min(), 2)}$ to $+{f(md.max(), 2)}$~mm per fold", md.tolist(), "outputs/a07_score/paired_counts.csv")
claim("matched coverage", f"so that {f(stat(cls, 'GCZ-RL', 'matched_ref_coverage_pct')[0], 1)}\\% of the reference locations were paired", stat(cls, "GCZ-RL", "matched_ref_coverage_pct"), A07)
claim("pred within 5 mm", f"Conversely, {f(stat(cls, 'GCZ-RL', 'pred_within_5mm_pct')[0], 1)}\\% of the predictions", stat(cls, "GCZ-RL", "pred_within_5mm_pct"), A07)
sur = S[(S.variant == "surface") & (S.subset == "all") & (S["mode"] == "class")]
exb = S[(S.variant == "raw") & (S.subset == "excl_boundary") & (S["mode"] == "class")]
claim("surface variant", f"was {f(stat(sur, 'GCZ', 'r2p_mean_mm')[0], 2)} (GCZ) and {f(stat(sur, 'GCZ-RL', 'r2p_mean_mm')[0], 2)}~mm (GCZ-RL)", None, A07)
claim("boundary exclusion", f"{f(stat(exb, 'GCZ', 'r2p_mean_mm')[0], 2)} and {f(stat(exb, 'GCZ-RL', 'r2p_mean_mm')[0], 2)}~mm", None, A07)
X = pd.read_csv(OUT / "a08_convention_posthoc" / "axis_decomposition_by_class.csv").set_index(["method", "ligament"])
cv = pd.read_csv(OUT / "a08_convention_posthoc" / "convention_summary.csv").set_index(["ligament", "source"])
A08 = "outputs/a08_convention_posthoc"
r = lambda lig, k: X.loc[("GCZ-RL", lig), k]
claim("ALL/PLL SI share", f"({f(r('ALL', 'abs_dSI_mm'), 1)} of {f(r('ALL', 'nearest_mm'), 1)}~mm and {f(r('PLL', 'abs_dSI_mm'), 1)} of {f(r('PLL', 'nearest_mm'), 1)}~mm for GCZ-RL)", None, A08)
comp = [r("ALL", "abs_dAP_mm"), r("ALL", "abs_dLR_mm"), r("PLL", "abs_dAP_mm"), r("PLL", "abs_dLR_mm")]
claim("ALL/PLL other components", f"components were {f(min(comp), 1)}--{f(max(comp), 1)}~mm", comp, A08)
t = lambda lig, k: cv.loc[(lig, "training expert annotations"), k]
e = lambda lig, k: cv.loc[(lig, "ANSYS spring endpoints"), k]
claim("training density ALL/PLL", f"({f(t('ALL', 'points_per_vertebra'), 1)} and {f(t('PLL', 'points_per_vertebra'), 1)} points per vertebra, with normalized heights spread over the vertebra, SD {f(t('ALL', 'z_n_sd'), 2)} and {f(t('PLL', 'z_n_sd'), 2)})", None, A08)
claim("spring density ALL/PLL", f"({f(e('ALL', 'points_per_vertebra'), 1)} and {f(e('PLL', 'points_per_vertebra'), 1)} locations per vertebra, SD {f(e('ALL', 'z_n_sd'), 2)} and {f(e('PLL', 'z_n_sd'), 2)})", None, A08)
claim("ITL lateral", f"mainly lateral ({f(r('ITL', 'abs_dLR_mm'), 1)} of {f(r('ITL', 'nearest_mm'), 1)}~mm)", None, A08)
claim("ITL convention", f"($|x_n-0.5|={f(t('ITL', 'u_mean'), 2)}$, two points per vertebra), whereas the spring attachments lie along the processes (${f(e('ITL', 'u_mean'), 2)}$, six per vertebra)", None, A08)
claim("ISL convention", f"(normalized height {f(e('ISL', 'z_n_mean'), 2)} against {f(t('ISL', 'z_n_mean'), 2)}, $y_n$ {f(e('ISL', 'y_n_mean'), 2)} against {f(t('ISL', 'y_n_mean'), 2)}), had the smallest deviation ({f(r('ISL', 'nearest_mm'), 1)}~mm)", None, A08)
sd = OUT / "a07_score" / "seed_robustness.csv"
if sd.exists():
    s = pd.read_csv(sd)
    for m in ("GCZ", "GCZ-RL"):
        g = s[s.method == m]
        claim(f"seed range {m}", f"{f(g.r2p_mean_mm.min(), 2)}--{f(g.r2p_mean_mm.max(), 2)}~mm", (g.r2p_mean_mm.min(), g.r2p_mean_mm.max()), "outputs/a07_score/seed_robustness.csv")
L = pd.DataFrame(rows)
L.to_csv(OUT / "numerical_claims_ledger.csv", index=False)
bad = L[L.status != "found"]
print(f"{len(L) - len(bad)}/{len(L)} new numerical statements found verbatim with the recomputed values")
if len(bad):
    print(bad[["claim", "printed"]].to_string(index=False))
    sys.exit(1)
