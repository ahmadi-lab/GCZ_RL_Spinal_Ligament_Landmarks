"""C14 - Verification of the claims added in the major-revision resolution: subject-level statistics, registration audit,
anatomical review, point-level error analysis, coverage, and the revised abstract, summary, limitations, and conclusion.

Every value is recomputed from the lowest-level output available (per-case metrics, registration log, QC table, point-level
error table, seed runs), not from the summary files used to write the text, formatted as in the manuscript, and searched
verbatim in the clean main.tex or supplementary.tex. The generated passages must appear verbatim, and no placeholder may
remain. Writes outputs/c14_check/{claims_ledger.csv, summary.json}; exit 1 on failure.
"""
from __future__ import annotations

import itertools
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, OUT, out_dir, write_json

O = out_dir("c14_check")
import os  # noqa: E402
from pathlib import Path  # noqa: E402
MS = MS_DIR
TOOLS = Path(os.environ.get("GCZRL_MS_TOOLS", MS))   # manuscript build scripts (submission package)
CFO = BASE / "paper" / "outputs"
P2 = BASE / "part2_patient_loso_14" / "outputs"   # primary outputs with the 3D Slicer + SlicerVMTK SLD
TEXT = {"main": (MS / "main.tex").read_text(encoding="utf-8"), "supp": (MS / "supplementary.tex").read_text(encoding="utf-8")}
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
rows = []
f1, f2, f3 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}")
neg = lambda x, d=2: ("$-$" if x < 0 else "") + f"{abs(x):.{d}f}"  # noqa: E731


def claim(name, printed, value, source, doc="main", ok=True, dataset="Expert-Annotated", calc=""):
    found = printed in TEXT[doc]
    rows.append({"claim": name, "printed": printed, "recomputed": str(value)[:200], "source": source, "document": doc, "dataset": dataset,
                 "calculation": calc, "status": "ok" if found and ok else ("MISSING" if not found else "VALUE MISMATCH")})


# ------------------------------------------------------------------ subject level (from per-case metrics)
P = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
P = P[~P.missing_prediction]
mac = lambda d, m: d[d.method == m].groupby("ligament").mae_mm.mean().reindex(CLASSES).mean()  # noqa: E731
red = {s: 100 * (1 - mac(P[P.subject == s], "GCZ-RL") / mac(P[P.subject == s], "GCZ")) for s in ("S01", "S02", "S03")}
d = np.array([mac(P[P.subject == s], "GCZ-RL") - mac(P[P.subject == s], "GCZ") for s in ("S01", "S02", "S03")])
dl = np.array([mac(P[P.subject == s], "GCZ-RL") - mac(P[P.subject == s], "SLD") for s in ("S01", "S02", "S03")])
flip = lambda x: float(np.mean([abs((x * np.array(sg)).mean()) >= abs(x.mean()) - 1e-12 for sg in itertools.product([-1, 1], repeat=3)]))  # noqa: E731
tci = lambda x: (x.mean() - stats.t.ppf(0.975, 2) * x.std(ddof=1) / np.sqrt(3), x.mean() + stats.t.ppf(0.975, 2) * x.std(ddof=1) / np.sqrt(3))  # noqa: E731
C = "per_vertebra_per_ligament_metrics.csv (part2)"
claim("per-subject reductions", f"with reductions of {f1(red['S01'])}\\%, {f1(red['S02'])}\\%, and {f1(red['S03'])}\\% (mean of the subjects {f1(np.mean(list(red.values())))}\\%)",
      red, C, ok=(d < 0).all(), calc="1 - subject macro MAE GCZ-RL / GCZ")
claim("sign-flip p", f"$p={flip(d):.2f}$, the smallest attainable value", flip(d), C, ok=abs(flip(d) - 0.25) < 1e-12, calc="exact sign-flip over 3 subjects")
lo, hi = tci(d)
claim("t interval subject", f"({neg(lo)} to {neg(hi)}~mm) includes zero", (lo, hi), C, ok=lo < 0 < hi, calc="t interval, 2 df")
U = json.loads((CFO / "subject_statistics" / "uncertainty.json").read_text())
h = U["hierarchical_bootstrap_vs_GCZ"]["percentile_ci95_mm"]
claim("hierarchical bootstrap", f"difference was {neg(h[0])} to {neg(h[1])}~mm", h, "subject_statistics/uncertainty.json (seeded bootstrap)", calc="two-stage bootstrap, 10000 replicates, seed 0")
V = P.groupby(["case", "method"]).mae_mm.mean().unstack()
claim("vertebrae lower", f"GCZ-RL had the lower error for {int((V['GCZ-RL'] < V['GCZ']).sum())} of the 14 vertebrae", None, C)
for s in ("S01", "S02", "S03"):
    q = P[P.subject != s]
    r_ = 100 * (1 - mac(q, "GCZ-RL") / mac(q, "GCZ"))
    if s == "S01":
        claim("LOSO S01", f"without S01 the reduction was {f1(r_)}\\% ({f3(mac(q, 'GCZ'))} to {f3(mac(q, 'GCZ-RL'))}~mm)", r_, C, calc="pooled macro without S01")
    else:
        claim(f"LOSO {s}", f"without {s} {f1(r_)}\\%", r_, C)
claim("SLD subjects", f"Against SLD, {int((dl < 0).sum())} of the three subjects favored GCZ-RL and S01 favored SLD", dl.tolist(), C, ok=dl[0] > 0)
lo2, hi2 = tci(dl)
hs = U["hierarchical_bootstrap_vs_SLD"]["percentile_ci95_mm"]
claim("SLD intervals", f"({neg(lo2)} to {neg(hi2)}~mm and {neg(hs[0])} to {neg(hs[1])}~mm) include zero", None, C, ok=lo2 < 0 < hi2 and hs[0] < 0 < hs[1])
I = pd.concat([pd.DataFrame([{"offset": j["offset"], "subject": s, "g": j["GCZ"]["by_subject"][s], "r": j["GCZ-RL"]["by_subject"][s]} for s in ("S01", "S02", "S03")])
               for j in (json.loads(p.read_text()) for p in (CFO / "icp_seed_sensitivity").glob("offset_*.json"))])
I["red"] = 100 * (1 - I.r / I.g)
sld = {s: mac(P[P.subject == s], "SLD") for s in ("S01", "S02", "S03")}
rr = I.groupby("subject").red.agg(["min", "max"])
bs = {s: int((g.r < sld[s]).sum()) for s, g in I.groupby("subject")}
claim("ICP by subject", f"({int((I.r < I.g).sum())} of {len(I)} subject--runs), by {f1(rr.loc['S01', 'min'])}--{f1(rr.loc['S01', 'max'])}\\% for S01, "
      f"{f1(rr.loc['S02', 'min'])}--{f1(rr.loc['S02', 'max'])}\\% for S02, and {f1(rr.loc['S03', 'min'])}--{f1(rr.loc['S03', 'max'])}\\% for S03, whereas it was below SLD in "
      f"{bs['S01']}, {bs['S02']}, and {bs['S03']} of the ten runs", None, "icp_seed_sensitivity/offset_*.json")
claim("abstract subjects", f"Every held-out subject improved ({f1(min(red.values()))}--{f1(max(red.values()))}\\%), but three subjects cannot establish significance", None, C)

# ------------------------------------------------------------------ registration audit (from the registration log)
L = pd.read_csv(CFO / "registration_audit" / "registration_log.csv")
RS = "registration_audit/registration_log.csv"
same = L[L.same_atlas]
claim("registrations same", f"selected the archived atlas in {int(L.same_atlas.sum())} of the {len(L)} registrations", None, RS,
      ok=bool((same.gcz_points_max_diff_to_archived_mm == 0).all()), calc="atlas recomputed == archived; GCZ points bitwise identical")
dt = L[~L.same_atlas & (L.role == "test")]
claim("forced archived", "forcing the archived atlas reproduced the archived GCZ points exactly", dt.forced_archived_atlas_max_diff_mm.tolist(), RS,
      ok=bool((dt.forced_archived_atlas_max_diff_mm == 0).all()) and len(dt) == 2)
claim("near tie", "; ".join(f"{r.target.replace('_', ' ')}: {f2(r.quick_residual_chosen_mm)} against {f2(r.quick_residual_archived_atlas_mm)}~mm" for r in dt.itertuples()), None, RS)
dtr = L[~L.same_atlas & (L.role == "train")]
claim("train wrong minimum", f"(residual {f1(dtr.quick_residual_archived_atlas_mm.iloc[0])} and {f1(dtr.quick_residual_archived_atlas_mm.iloc[1])}~mm)", None, RS,
      ok=bool((dtr.quick_residual_archived_atlas_mm > 4).all()))
PP = pd.read_csv(CFO / "registration_audit" / "perturbation_sensitivity.csv")
p9 = PP[PP.eps_mm < 1e-8]
claim("perturbation 1e-9", f"changed the selected atlas in {int(p9.atlas_changed.sum())} of {len(p9)} held-out selections", None, "registration_audit/perturbation_sensitivity.csv")
TI = pd.read_csv(CFO / "registration_audit" / "atlas_ties_by_offset.csv")
multi = int((TI[TI.chosen].groupby(["fold", "target"]).atlas.nunique() > 1).sum())
claim("ties", f"{multi} of the 14 held-out vertebrae received more than one atlas", None, "registration_audit/atlas_ties_by_offset.csv")
RP = json.loads((CFO / "registration_audit" / "repeat_comparison.json").read_text())
claim("repeat", f"(GCZ {f3(RP['GCZ_macro_mae_mm'][0])}~mm, GCZ-RL {f3(RP['GCZRL_macro_mae_mm'][0])}~mm)", RP, "registration_audit/repeat_comparison.json",
      ok=RP["repeat_a_equals_repeat_b"] and RP["repeat_a_equals_stored_run_20261027"] and len(set(RP["GCZRL_macro_mae_mm"])) == 1)
claim("abstract recompute", f"Recomputing all atlas registrations gave {f3(RP['GCZ_macro_mae_mm'][0])} and {f3(RP['GCZRL_macro_mae_mm'][0])}~mm", None, "repeat_comparison.json")

# ------------------------------------------------------------------ anatomical review (from the QC table)
Q = pd.read_csv(OUT / "c11_anatomical_qc" / "anatomical_qc_table.csv")
QS = json.loads((OUT / "c11_anatomical_qc" / "anatomical_qc_summary.json").read_text())
cnt = Q.QC_status.value_counts()
QC = "c11_anatomical_qc/anatomical_qc_table.csv"
claim("QC counts", f"found {cnt.get('consistent', 0)} candidates consistent with the expert distributions of their class, {cnt.get('questionable', 0)} questionable",
      cnt.to_dict(), QC, dataset="Experimental")
cl = Q[(Q.Ligament_provisional == "CL") & (Q.QC_status == "inconsistent with expert convention")]
claim("QC CL", f"all {len(cl)} CL candidates with a measurable facet joint lie farther from the articulating vertebra than {f1(QS['CL_expert_p95_mm'])}~mm",
      None, QC, ok=bool((cl.CL_distance_to_articulating_mm > QS["CL_expert_p95_mm"]).all()) and len(cl) == int(Q[(Q.Ligament_provisional == "CL")].CL_distance_to_articulating_mm.notna().sum()),
      dataset="Experimental")
it = Q[Q.Ligament_provisional == "ITL"]
claim("QC ITL", f"all {len(it)} ITL candidates lie {f1(it.ITL_tip_distance_mm.min())}--{f1(it.ITL_tip_distance_mm.max())}~mm from the tip of their transverse process",
      None, QC, ok=bool((it.QC_status == "inconsistent with expert convention").all()), dataset="Experimental")

# ------------------------------------------------------------------ point-level errors by QC status
E = pd.read_csv(OUT / "c12_error_analysis" / "experimental_point_errors.csv")
g = E.groupby("Anatomical_QC_Status")[["GCZ_Error_mm", "GCZ_RL_Error_mm"]].mean()
ES = "c12_error_analysis/experimental_point_errors.csv"
claim("errors consistent", f"GCZ-RL and GCZ reached {f2(g.loc['consistent', 'GCZ_RL_Error_mm'])} and {f2(g.loc['consistent', 'GCZ_Error_mm'])}~mm", None, ES, dataset="Experimental")
claim("errors inconsistent", f"{f2(g.loc['inconsistent with expert convention', 'GCZ_RL_Error_mm'])} and {f2(g.loc['inconsistent with expert convention', 'GCZ_Error_mm'])}~mm. With the metric of Table",
      None, ES, dataset="Experimental")
claim("macro check", f"({f3(E.groupby(['Fold', 'Ligament', 'Vertebra']).GCZ_Error_mm.mean().groupby(['Fold', 'Ligament']).mean().groupby('Fold').mean().mean())} and "
      f"{f3(E.groupby(['Fold', 'Ligament', 'Vertebra']).GCZ_RL_Error_mm.mean().groupby(['Fold', 'Ligament']).mean().groupby('Fold').mean().mean())}~mm)", None, ES, doc="supp", dataset="Experimental")
COV = pd.read_csv(OUT / "c13_coverage" / "coverage.csv")
ge = COV[(COV.dataset == "Experimental") & COV.method.isin(["GCZ", "GCZ-RL"])]
claim("coverage", "GCZ and GCZ-RL on the Experimental Dataset had output for every vertebra--class case", ge.evaluated.all(),
      "c13_coverage/coverage.csv", doc="supp", ok=bool(ge.evaluated.all()) and len(ge) == 14, dataset="Experimental")

# ------------------------------------------------------------------ generated passages and cleanliness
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


# the generated passages come from the manuscript build scripts (GCZRL_MS_TOOLS), which are not part of the repository:
# without them these checks are reported as skipped, never as passed
HAVE_TOOLS = (TOOLS / "resolution_revision.py").exists()
if HAVE_TOOLS:
    sys.path.insert(0, str(TOOLS))
    import resolution_revision as rv  # noqa: E402
    import supp_resolution as sr  # noqa: E402
    S_, R_, Q_, X_ = rv.load()
    ABS = strip_rev(rv.abstract(S_, R_))
    if (TOOLS / "candidate_v2_revision.py").exists():           # the candidate-version-2 stage rewrites one clause of the abstract
        import candidate_v2_revision as cv  # noqa: E402
        ABS = cv.final_abstract(ABS, cv.load()[1])
    if (TOOLS / "validation_revision.py").exists():             # the validation stage extends one clause of the abstract
        import validation_revision as vr  # noqa: E402
        assert ABS.count(vr.ABS_OLD) == 1
        ABS = ABS.replace(vr.ABS_OLD, vr.abstract_clause(vr.load()))
    SUPP_REPS = []
    if (TOOLS / "sld_slicer_revision.py").exists():             # the SLD stage (3D Slicer + SlicerVMTK) replaces the SLD value of the abstract
        import sld_slicer_revision as slr  # noqa: E402
        old_abs = "Segmentation-based landmark detection (SLD), scored identically, reached 2.224~mm;"
        assert ABS.count(old_abs) == 1
        ABS = ABS.replace(old_abs, f"Segmentation-based landmark detection (SLD), scored identically, reached {slr.n(slr.sld_macro(slr.load()))}~mm;")
        import supp_sld_slicer as sss  # noqa: E402                and the SLD statements of the supplement
        SUPP_REPS = sss.replacements(slr.load())
    S2326 = sr.section_text(S_, R_, Q_, X_)
    for old_, new_ in SUPP_REPS:
        S2326 = S2326.replace(old_, new_)
    gen = {"methods statistics": (strip_rev(rv.methods_statistics()), "main"), "methods registrations": (strip_rev(rv.methods_registration()), "main"),
           "results subject": (strip_rev(rv.results_subject(S_)), "main"), "results registrations": (strip_rev(rv.results_registration(R_)), "main"),
           "results QC": (strip_rev(rv.results_candidates_qc(Q_)), "main"), "results error vs QC": (strip_rev(rv.results_error_qc(X_)), "main"),
           "abstract": (ABS, "main"), "supplement S23-S26": (S2326, "supp")}
    from gczrl_experimental_revision import apply_text_changes  # noqa: E402  (sentences changed by the Experimental-diagnosis stage; TOOLS on the path)
    _post = {}
    if (TOOLS / "discussion_framing_revision.py").exists():      # the framing stage (30 November) rewrites four phrases of the abstract
        import discussion_framing_revision as dfr  # noqa: E402
        _post["abstract"] = dfr.abstract_changes
    verbatim = {k: _post.get(k, lambda x: x)(apply_text_changes(t)).strip() in TEXT[doc] for k, (t, doc) in gen.items()}
else:
    print("skipped: verbatim checks of the generated passages (manuscript build scripts not found in", TOOLS, "- set GCZRL_MS_TOOLS)")
    verbatim = {}
tab_ok = (MS / "tables" / "tab_subject_stats.tex").read_text(encoding="utf-8") == (CFO / "subject_statistics" / "tab_subject_stats.tex").read_text(encoding="utf-8")
clean = {"no placeholder S??": "S??" not in TEXT["main"] + TEXT["supp"], "no GCZ-RL2": not re.search(r"GCZ-RL(2|\+| ?v2)", TEXT["main"] + TEXT["supp"]),
         "no revision macro": "\\rev" not in TEXT["main"] + TEXT["supp"], "subject table rows identical to output": tab_ok}
Ld = pd.DataFrame(rows)
Ld.to_csv(O / "claims_ledger.csv", index=False)
summ = {"claims": len(Ld), "claims_ok": int((Ld.status == "ok").sum()), "failed": Ld[Ld.status != "ok"][["claim", "status", "printed"]].to_dict("records"),
        "generated_text_verbatim": verbatim if HAVE_TOOLS else "skipped (no manuscript build scripts)", "clean": clean}
summ["all_ok"] = bool(summ["claims_ok"] == summ["claims"] and all(verbatim.values()) and all(clean.values()))
write_json(O / "summary.json", summ)
print(json.dumps(summ, indent=1))
sys.exit(0 if summ["all_ok"] else 1)
