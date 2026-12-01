"""Subject-level statistics of the primary evaluation (three independent subjects).

Vertebrae of one subject are correlated, and the three held-out subjects are the only independent units of the primary
evaluation. This script audits the folds, reports every result at the subject, vertebra, and vertebra-class level with the
level stated, and quantifies uncertainty with methods for clustered data:
  * subject level: per-subject paired differences; exact sign-flip test over the three subjects (2^3 sign patterns, so a
    two-sided p value cannot fall below 0.25); t interval with 2 degrees of freedom (descriptive only);
  * two-stage hierarchical bootstrap: subjects resampled with replacement, then vertebrae within each resampled subject
    (10000 replicates; unstable with three subjects, reported as such);
  * vertebra-level cluster bootstrap and Wilcoxon test over vertebra-class cases (the statistics of the paper), labeled as
    within-cohort statistics that treat vertebrae, not patients, as units;
  * leave-one-subject-out sensitivity of the pooled result;
  * per-subject consistency across the ten complete recomputations of the ICP registrations (icp_seed_sensitivity).
It also lists which subjects of the Expert-Annotated Dataset are eligible for the primary (lumbar) evaluation.
Outputs: paper/outputs/subject_statistics/.
"""
from __future__ import annotations

import ast
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
P2 = REPO / "part2_patient_loso_14" / "outputs"
OUT = REPO / "paper" / "outputs" / "subject_statistics"
sys.path.insert(0, str(REPO / "code" / "ligament"))
from data_io import LIGAMENTS, SUBJECT_CODE  # noqa: E402

B_HIER, B_VERT = 10000, 5000
SUBJ = ["S01", "S02", "S03"]


def macro(df, m):
    """Macro MAE over the seven classes: mean over the vertebra-class cases of a class, then over classes."""
    return df[df.method == m].groupby("ligament").mae_mm.mean().reindex(LIGAMENTS).mean()


def macro_p5(df, m):
    return df[df.method == m].groupby("ligament").pass5.mean().reindex(LIGAMENTS).mean()


def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    vals = [abs((d * np.array(s)).mean()) for s in itertools.product([-1, 1], repeat=len(d))]
    return float(np.mean([v >= obs - 1e-12 for v in vals]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
    P = P[~P.missing_prediction].copy()
    folds = json.loads((P2 / "fold_details.json").read_text())

    # ------------------------------------------------------------- 1. fold audit
    audit = []
    for f in folds:
        train_s = ast.literal_eval(f["training_subjects"]) if isinstance(f["training_subjects"], str) else f["training_subjects"]
        train_v = ast.literal_eval(f["training_vertebrae"]) if isinstance(f["training_vertebrae"], str) else f["training_vertebrae"]
        test_v = ast.literal_eval(f["test_vertebrae"]) if isinstance(f["test_vertebrae"], str) else f["test_vertebrae"]
        atl = f["test_atlas_choice"] if isinstance(f["test_atlas_choice"], dict) else ast.literal_eval(f["test_atlas_choice"])
        held = f["held_out_subject"]
        audit.append({"fold": f["fold"], "held_out_subject": held, "training_subjects": train_s,
                      "held_out_in_training_subjects": held in train_s,
                      "training_vertebrae_from_held_out_subject": [v for v in train_v if v.startswith(held)],
                      "test_vertebrae_all_from_held_out_subject": all(v.startswith(held) for v in test_v),
                      "atlas_from_held_out_subject": [t for t, a in atl.items() if a.split()[0].startswith(held)],
                      "held_out_annotations_read_before_evaluation": f.get("held_out_annotations_read_before_evaluation")})
    leak_free = all(not a["held_out_in_training_subjects"] and not a["training_vertebrae_from_held_out_subject"]
                    and a["test_vertebrae_all_from_held_out_subject"] and not a["atlas_from_held_out_subject"]
                    and str(a["held_out_annotations_read_before_evaluation"]) == "False" for a in audit)

    # ------------------------------------------------------------- 2. levels of reporting
    pooled = {m: {"macro_mae_mm": macro(P, m), "pass5_pct": macro_p5(P, m)} for m in ("GCZ", "GCZ-RL", "SLD")}
    per_subject = []
    for s in SUBJ:
        q = P[P.subject == s]
        row = {"subject": s, "vertebrae": int(q.case.nunique()), "vertebra_class_cases": int(len(q[q.method == "GCZ"]))}
        for m in ("GCZ", "GCZ-RL", "SLD"):
            row[f"{m}_mae_mm"] = macro(q, m)
            row[f"{m}_pass5_pct"] = macro_p5(q, m)
        row["GCZRL_minus_GCZ_mm"] = row["GCZ-RL_mae_mm"] - row["GCZ_mae_mm"]
        row["reduction_pct"] = 100 * (1 - row["GCZ-RL_mae_mm"] / row["GCZ_mae_mm"])
        row["GCZRL_minus_SLD_mm"] = row["GCZ-RL_mae_mm"] - row["SLD_mae_mm"]
        per_subject.append(row)
    S = pd.DataFrame(per_subject)
    stored = pd.read_csv(P2 / "table_P2_4_per_subject.csv").pivot(index="held_out_subject", columns="method", values="MAE_mm")
    assert all(abs(round(S.set_index("subject").loc[s, f"{m}_mae_mm"], 3) - stored.loc[s, m]) < 1e-9 for s in SUBJ for m in ("GCZ", "GCZ-RL", "SLD"))
    S.to_csv(OUT / "per_subject.csv", index=False)
    V = P.groupby(["subject", "case", "method"]).mae_mm.mean().unstack("method").reset_index()
    V["GCZRL_minus_GCZ_mm"] = V["GCZ-RL"] - V["GCZ"]
    V["GCZRL_minus_SLD_mm"] = V["GCZ-RL"] - V["SLD"]
    V.to_csv(OUT / "per_vertebra.csv", index=False)

    # ------------------------------------------------------------- 3. uncertainty
    unc = {}
    for other in ("GCZ", "SLD"):
        d = S[f"GCZRL_minus_{other}_mm"].to_numpy()
        tcrit = stats.t.ppf(0.975, len(d) - 1)
        unc[f"subject_level_vs_{other}"] = {
            "unit": "held-out subject (n = 3)", "differences_mm": dict(zip(SUBJ, map(float, d))), "mean_mm": float(d.mean()),
            "sd_mm": float(d.std(ddof=1)), "t_interval95_df2_mm": [float(d.mean() - tcrit * d.std(ddof=1) / np.sqrt(3)), float(d.mean() + tcrit * d.std(ddof=1) / np.sqrt(3))],
            "subjects_GCZRL_lower": int((d < 0).sum()), "exact_sign_flip_p_two_sided": sign_flip_p(d),
            "smallest_attainable_p_with_3_subjects": 0.25}
    # two-stage hierarchical bootstrap
    rng = np.random.default_rng(0)
    vert_by_subj = {s: sorted(P[P.subject == s].case.unique()) for s in SUBJ}
    blocks = {c: g for c, g in P.groupby("case")}
    hb = {"GCZ": [], "SLD": []}
    for _ in range(B_HIER):
        parts = []
        for s in rng.choice(SUBJ, 3, replace=True):
            vs = vert_by_subj[s]
            parts += [blocks[c] for c in rng.choice(vs, len(vs), replace=True)]
        sub = pd.concat(parts)
        for other in hb:
            hb[other].append(macro(sub, "GCZ-RL") - macro(sub, other))
    for other in hb:
        x = np.array(hb[other])
        unc[f"hierarchical_bootstrap_vs_{other}"] = {"unit": "subjects, then vertebrae within subjects", "replicates": B_HIER,
                                                    "percentile_ci95_mm": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))],
                                                    "share_of_replicates_below_zero": float((x < 0).mean()),
                                                    "distinct_subject_resamples": 10, "note": "with three subjects only 10 distinct subject multisets exist"}
    # vertebra-level cluster bootstrap and Wilcoxon (statistics of the paper, within the cohort)
    rng = np.random.default_rng(0)
    pv = P.pivot_table(index=["case", "ligament"], columns="method", values="mae_mm")
    keys = pv.groupby(level="case").mean().index.to_numpy()
    vb = {k: pv.xs(k, level="case", drop_level=False) for k in keys}
    mac = lambda sub, m: sub[m].groupby(level="ligament").mean().reindex(LIGAMENTS).mean()  # noqa: E731
    boot = {"GCZ": [], "SLD": []}
    for _ in range(B_VERT):
        sub = pd.concat([vb[k] for k in rng.choice(keys, len(keys), replace=True)])
        for other in boot:
            boot[other].append(mac(sub, "GCZ-RL") - mac(sub, other))
    for other in boot:
        unc[f"vertebra_level_vs_{other}"] = {"unit": "vertebra (n = 14; within-cohort, not independent patients)",
                                            "difference_mm": float(mac(pv, "GCZ-RL") - mac(pv, other)),
                                            "cluster_bootstrap_ci95_mm": [float(np.percentile(boot[other], 2.5)), float(np.percentile(boot[other], 97.5))],
                                            "wilcoxon_p_98_cases": float(wilcoxon(pv["GCZ-RL"], pv[other]).pvalue),
                                            "vertebrae_GCZRL_lower": int((V["GCZRL_minus_" + other + "_mm"] < 0).sum())}
    (OUT / "uncertainty.json").write_text(json.dumps(unc, indent=1), encoding="utf-8")

    # ------------------------------------------------------------- 4. leave-one-subject-out sensitivity of the pooled result
    lo = []
    for s in [None] + SUBJ:
        q = P if s is None else P[P.subject != s]
        g, r, sl = macro(q, "GCZ"), macro(q, "GCZ-RL"), macro(q, "SLD")
        lo.append({"excluded_subject": s or "none", "subjects": 3 if s is None else 2, "vertebrae": int(q.case.nunique()),
                   "GCZ_mm": g, "GCZRL_mm": r, "SLD_mm": sl, "reduction_pct": 100 * (1 - r / g), "GCZRL_minus_SLD_mm": r - sl})
    LO = pd.DataFrame(lo)
    LO.to_csv(OUT / "leave_one_subject_out.csv", index=False)

    # ------------------------------------------------------------- 5. per subject across the ten ICP recomputations
    rows = []
    sld = S.set_index("subject")["SLD_mae_mm"]
    for p in sorted((REPO / "paper" / "outputs" / "icp_seed_sensitivity").glob("offset_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        d = json.loads(p.read_text())
        for s in SUBJ:
            g, r = d["GCZ"]["by_subject"][s], d["GCZ-RL"]["by_subject"][s]
            rows.append({"offset": d["offset"], "subject": s, "GCZ_mm": g, "GCZRL_mm": r, "reduction_pct": 100 * (1 - r / g),
                         "GCZRL_below_GCZ": r < g, "GCZRL_below_SLD": r < sld[s]})
    I = pd.DataFrame(rows)
    I.to_csv(OUT / "icp_seed_runs_by_subject.csv", index=False)
    icp = {"subject_runs": len(I), "GCZRL_below_GCZ": int(I.GCZRL_below_GCZ.sum()),
           "reduction_pct_range_by_subject": {s: [float(g.reduction_pct.min()), float(g.reduction_pct.max())] for s, g in I.groupby("subject")},
           "GCZRL_below_SLD_by_subject": {s: int(g.GCZRL_below_SLD.sum()) for s, g in I.groupby("subject")}}

    # ------------------------------------------------------------- 6. eligibility of further subjects
    man = pd.read_csv(REPO / "dataset" / "split_manifest_57.csv")
    man["subject"] = man["patient"].map(lambda p: SUBJECT_CODE.get(p, p))
    man["region"] = man["level"].str[0].map({"C": "cervical", "T": "thoracic", "L": "lumbar"})
    elig = man.groupby(["subject", "region"]).size().unstack(fill_value=0).reset_index()
    elig["eligible_for_primary_lumbar_evaluation"] = elig.get("lumbar", 0) > 0
    elig.to_csv(OUT / "eligibility.csv", index=False)

    summ = {"folds_leak_free": leak_free, "fold_audit": audit, "pooled": pooled, "per_subject": S.round(4).to_dict("records"),
            "uncertainty": unc, "leave_one_subject_out": LO.round(4).to_dict("records"), "icp_recomputations": icp,
            "eligibility": elig.to_dict("records"),
            "eligibility_rule": "lumbar vertebrae with expert annotations of all seven classes (the primary-evaluation cohort as defined before this analysis)"}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")

    # ------------------------------------------------------------- 7. table rows for the manuscript
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    sg = lambda x: ("$-$" if x < 0 else "") + f"{abs(x):.3f}"  # noqa: E731
    lines = []
    for r in per_subject:
        lines.append(f"{r['subject']} & {r['vertebrae']} & {f3(r['GCZ_mae_mm'])} & {f3(r['GCZ-RL_mae_mm'])} & {f3(r['SLD_mae_mm'])} & "
                     f"{sg(r['GCZRL_minus_GCZ_mm'])} & {r['reduction_pct']:.1f} & {sg(r['GCZRL_minus_SLD_mm'])} \\\\")
    lines.append("\\midrule")
    lines.append(f"Mean of the three subjects & 14 & {f3(S['GCZ_mae_mm'].mean())} & {f3(S['GCZ-RL_mae_mm'].mean())} & {f3(S['SLD_mae_mm'].mean())} & "
                 f"{sg(unc['subject_level_vs_GCZ']['mean_mm'])} & {S['reduction_pct'].mean():.1f} & {sg(unc['subject_level_vs_SLD']['mean_mm'])} \\\\")
    (OUT / "tab_subject_stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k in ("folds_leak_free", "pooled", "uncertainty", "icp_recomputations")}, indent=1, default=str))
    print(LO.round(3).to_string(index=False))
    print(elig.to_string(index=False))


if __name__ == "__main__":
    main()
