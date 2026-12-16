"""C17 - Verification of the candidate-version-2 passages (main text, table, Supplementary S27).

Values are recomputed from the lowest-level outputs (v1/v2 case metrics, point-level errors, QC table, provenance table), not from
the summary files used to write the text; the generated passages must appear verbatim; the evaluation reference (version 1) and
every figure and table of version 1 must be unchanged; version 2 must never be described as validated or approved.
Writes outputs/c17_check/{claims_ledger.csv, summary.json}; exit 1 on failure.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, OUT, out_dir, sha256, write_json

O = out_dir("c17_check")
import os  # noqa: E402
from pathlib import Path  # noqa: E402
MS = MS_DIR
TOOLS = Path(os.environ.get("GCZRL_MS_TOOLS", MS))   # manuscript build scripts (submission package)
TEXT = {"main": (MS / "main.tex").read_text(encoding="utf-8"), "supp": (MS / "supplementary.tex").read_text(encoding="utf-8")}
rows = []
f1, f2 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}")
# Final manuscript (1 December 2026): the authors condensed the Methods paragraph on candidate version 2. Its details are stated in
# Supplementary Section S27 (checked verbatim below). Claims of the condensed sentences are reported with the status "condensed".
CONDENSED_V2 = ("\\paragraph{Alternative candidate locations (exploratory)} A separate post-evaluation sensitivity analysis examined "
                "alternative surface positions for 29 CL and ITL candidates, informed by transferred expert annotations (candidate version 2; "
                "the 69 candidates described above form version 1).")
CONDENSED_CLAIMS = {"displacement", "provenance"}


def claim(name, printed, value, source, doc="main", ok=True, calc=""):
    found = printed in TEXT[doc]
    rows.append({"claim": name, "printed": printed, "recomputed": str(value)[:200], "source": source, "document": doc, "dataset": "Experimental",
                 "calculation": calc, "status": "ok" if found and ok else ("condensed" if (not found and name in CONDENSED_CLAIMS and CONDENSED_V2 in TEXT["main"])
                                                       else ("MISSING" if not found else "VALUE MISMATCH"))})


S = pd.read_csv(OUT / "c16_candidate_v2_scores" / "summary_v1_v2.csv")
E = pd.read_csv(OUT / "c16_candidate_v2_scores" / "point_errors_v1_v2.csv")
Q = pd.read_csv(OUT / "c15_candidate_v2" / "candidate_v2_qc.csv")
PR = pd.read_csv(OUT / "c15_candidate_v2" / "provenance.csv")
CS = "c16_candidate_v2_scores/summary_v1_v2.csv"
m = lambda ver, meth, k: S[(S.version == ver) & (S.method == meth)][k].mean()  # noqa: E731
claim("v2 macro", f"Against version 2, the macro-averaged MAE was {f2(m('v2', 'GCZ', 'macro_mae_mm'))}~mm for GCZ and {f2(m('v2', 'GCZ-RL', 'macro_mae_mm'))}~mm for GCZ-RL "
      f"({f2(m('v1', 'GCZ', 'macro_mae_mm'))} and {f2(m('v1', 'GCZ-RL', 'macro_mae_mm'))}~mm against version 1)", None, CS, calc="fold mean of macro MAE")
claim("v2 ITL", f"the ITL error fell from {f2(m('v1', 'GCZ-RL', 'mae_ITL'))} to {f2(m('v2', 'GCZ-RL', 'mae_ITL'))}~mm for GCZ-RL.", None, CS)
# Experimental Dataset: GCZ and GCZ-RL only (final comparison structure); the candidate-version-2 text carries no SLD result
claim("no SLD in version-2 text", "for GCZ-RL. For the moved candidates, the matched error changed by", None, CS)
# version 1 scored here must reproduce the reported Experimental values of the main text (c02; one entry per surface vertex since
# 29 November 2026)
_c02 = pd.read_csv(OUT / "c02_score" / "summary.csv")
_c02 = _c02[_c02.subset == "all"].groupby("method").macro_mae_mm.mean()
claim("v1 unchanged", f"{f2(_c02['GCZ'])}~mm (GCZ) and {f2(_c02['GCZ-RL'])}~mm (GCZ-RL)", None, CS,
      ok=f2(m("v1", "GCZ", "macro_mae_mm")) == f2(_c02["GCZ"]) and f2(m("v1", "GCZ-RL", "macro_mae_mm")) == f2(_c02["GCZ-RL"]))
e1 = E[(E.version == "v1") & E.matched].set_index(["fold", "method", "CandidateID"]).error_mm
e2 = E[(E.version == "v2") & E.matched].set_index(["fold", "method", "CandidateID"]).error_mm
ch = (e2 - e1.reindex(e2.index)).reset_index()
ch = ch[ch.CandidateID.isin(Q.CandidateID)]
mc = ch.groupby("method").error_mm.mean()
claim("change by method", f"the matched error changed by {mc['GCZ']:.1f}~mm for GCZ and {mc['GCZ-RL']:.1f}~mm for GCZ-RL on average",
      mc.to_dict(), "c16 point_errors_v1_v2.csv", calc="mean over candidate-fold pairs of the 29 moved candidates")
coin = sorted(set(E[(E.version == "v2") & E.matched & E.method.isin(["GCZ", "GCZ-RL"]) & (E.error_mm < 1e-6)].CandidateID) & set(Q.CandidateID))
coin1 = set(E[(E.version == "v1") & E.matched & E.method.isin(["GCZ", "GCZ-RL"]) & (E.error_mm < 1e-6)].CandidateID)
claim("coincidences", f"{len(coin)} of the 29 moved candidates ({', '.join(coin)}) coincide with a predicted vertex of GCZ or GCZ-RL in version 2 and none in "
      f"version 1, as do {len(coin1 - set(Q.CandidateID))} of the 40 unchanged candidates", sorted(coin1), "c16 point_errors_v1_v2.csv",
      ok=not (coin1 & set(Q.CandidateID)))
gr = lambda ver: (S[(S.version == ver) & (S.method == "GCZ-RL")].set_index("fold").macro_mae_mm - S[(S.version == ver) & (S.method == "GCZ")].set_index("fold").macro_mae_mm)  # noqa: E731
rng = lambda s_: f"{s_.min():+.2f} to {s_.max():+.2f}".replace("-", "$-$")  # noqa: E731
_rev = bool(((gr("v1") > 0) != (gr("v2") > 0)).all())
claim("fold differences", f"({rng(gr('v1'))}~mm against version 1, {rng(gr('v2'))}~mm against version 2)", None, CS, ok=_rev or gr("v2").abs().max() < 0.1)
if _rev:                                        # the text states the sign reversal (reported run)
    claim("fold differences sign", "The difference between GCZ-RL and GCZ changed sign between the versions in every fold", None, CS)
cl = Q[Q.Ligament == "CL"]
it = Q[Q.Ligament == "ITL"]
QC = "c15_candidate_v2/candidate_v2_qc.csv"
claim("CL convention", f"{int(cl.CL_within_expert_p95.sum())} lie within 3.1~mm of the articulating vertebra (median {f2(cl.CL_distance_to_articulating_mm.median())}~mm, "
      f"at most {f2(cl.CL_distance_to_articulating_mm.max())}~mm)", None, QC, ok=bool(cl.CL_orientation_consistent.all()))
claim("ITL convention", f"lie a median of {f2(it.ITL_tip_distance_mm.median())}~mm from the tip of their transverse process (version 1: {f2(it.ITL_v1_tip_distance_mm.median())}~mm), "
      f"{int(it.ITL_within_expert_p95.sum())} of 10 within", None, QC)
claim("displacement", f"{f1(Q.reference_displacement_mm.min())}--{f1(Q.reference_displacement_mm.max())}~mm (median {f1(Q.reference_displacement_mm.median())}~mm) from the candidates of version 1",
      None, QC)
claim("provenance", f"the expert points it reports lie a median of {f2(PR.package_expert_vs_same_level_mm.median())}~mm from the same expert annotations", None,
      "c15_candidate_v2/provenance.csv", ok=bool((PR.package_expert_vs_same_level_mm > 0.01).all()))
claim("geometry all", "All 29 positions are vertices of the reconstructed surface of their own vertebra", None, QC, doc="supp",
      ok=bool(Q.surface_vertex.all() and Q.own_vertebra_nearest.all() and Q.side_consistent.all()))
claim("supp atlas transfer", f"{f2(PR.filter(like='v1_to_gcz_atlas').stack().mean())} and {f2(PR.filter(like='v2_to_gcz_atlas').stack().mean())}~mm", None,
      "c15_candidate_v2/provenance.csv", doc="supp")
a = json.loads((OUT / "c15_candidate_v2" / "summary.json").read_text())
claim("v1 checksum", a["v1_sha256"][:12], a["v1_sha256"], "b01_revised/audit.json", doc="supp",
      ok=sha256(OUT / "b01_revised" / "reference_revised.csv") == json.loads((OUT / "b01_revised" / "audit.json").read_text())["reference_revised_sha256"] == a["v1_sha256"])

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
HAVE_TOOLS = (TOOLS / "candidate_v2_revision.py").exists()
if HAVE_TOOLS:
    sys.path.insert(0, str(TOOLS))
    import candidate_v2_revision as cv  # noqa: E402
    import supp_candidate_v2 as sv  # noqa: E402
    from gczrl_experimental_revision import apply_text_changes  # noqa: E402  (abstract clause changed by the Experimental-diagnosis stage)
    A_, B_, ids_ = cv.load()
    verbatim = {"methods": strip_rev(cv.methods_text(A_)).strip() in TEXT["main"] or CONDENSED_V2 in TEXT["main"], "results": strip_rev(cv.results_text(A_, B_, ids_)).strip() in TEXT["main"],
                "abstract clause": apply_text_changes(cv.abstract_clause(B_)) in TEXT["main"], "discussion": cv.discussion_text(B_).strip() in TEXT["main"],
                "limitation": strip_rev(cv.limitation_text()).strip() in TEXT["main"], "supplement S27": sv.section_text(A_, B_, ids_).strip() in TEXT["supp"]}
else:
    print("skipped: verbatim checks of the generated passages (manuscript build scripts not found in", TOOLS, "- set GCZRL_MS_TOOLS)")
    verbatim = {}
vis = lambda t: re.sub(r"(?<!\\)%[^\n]*", "", t)  # noqa: E731
sent = [x for x in re.split(r"(?<=[.;])\s+", vis(TEXT["main"] + TEXT["supp"])) if re.search(r"version[- ]2", x, re.I)]
bad_sent = [x[:160] for x in sent if re.search(r"\b(validated|approved|ground truth|confirmed)\b", x, re.I)
            and not re.search(r"\b(not|no|cannot|never|unverified)\b", x, re.I)]
clean = {"version 2 never called validated, approved, or ground truth": not bad_sent,
         "comparison figure still on version 1": "{fig_dataset_comparison.pdf}" in TEXT["main"]
         and sha256(OUT / "figures_revised" / "fig_dataset_comparison.pdf") == sha256(MS / "figs" / "fig_dataset_comparison.pdf"),
         "table rows identical to the outputs": all((MS / "tables" / f).read_text(encoding="utf-8") == (OUT / "c16_candidate_v2_scores" / f).read_text(encoding="utf-8")
                                                   for f in ("tab_ext_candidate_v2.tex", "tab_s_candidate_v2_points.tex")),
         "no GCZ-RL2": not re.search(r"GCZ-RL(2|\+| ?v2)", TEXT["main"] + TEXT["supp"]), "no revision macro": "\\rev" not in TEXT["main"] + TEXT["supp"]}
L = pd.DataFrame(rows)
L.to_csv(O / "claims_ledger.csv", index=False)
summ = {"claims": len(L), "claims_ok": int((L.status == "ok").sum()), "claims_condensed": int((L.status == "condensed").sum()),
        "failed": L[~L.status.isin(["ok", "condensed"])][["claim", "status", "printed"]].to_dict("records"),
        "generated_text_verbatim": verbatim if HAVE_TOOLS else "skipped (no manuscript build scripts)", "clean": clean}
summ["all_ok"] = bool(summ["claims_ok"] + summ["claims_condensed"] == summ["claims"] and all(verbatim.values()) and all(clean.values()))
write_json(O / "summary.json", summ)
print(json.dumps(summ, indent=1))
sys.exit(0 if summ["all_ok"] else 1)
