"""Generate the Results subsection of the extended residual correction (ms_tools/rev4_gczrl2_results.tex) with every number
read from the evaluation outputs (seed offsets 0-4, primary run = offset 0). Also returns the numbers for the abstract and
other passages (written to outputs/text_numbers.json for the verification script)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import gczrl2 as g2

OUTR = g2.OUT2
TOOLS = g2.OUT2
SUMM = "summary_seed0_seed1_seed2_seed3_seed4"
f2 = lambda x: f"{x:.2f}"         # noqa: E731
f3 = lambda x: f"{x:.3f}"         # noqa: E731


def g2_margin():
    return json.loads((OUTR / "seed0" / "run_record.json").read_text())["margin"]     # adoption margin of the protocol (0.02)


def ci_of(s):
    lo, hi = (float(v) for v in s.strip("()").split(","))
    return lo, hi


def sgn(x, d=3):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else "+" + s


def main():
    ov = pd.read_csv(OUTR / SUMM / "overall.csv")
    p0 = ov[ov.run == "seed0"].set_index("method")
    rng = ov.groupby("method").macro_mae_mm.agg(["min", "max"])
    pc = pd.read_csv(OUTR / SUMM / "per_class.csv")
    pc0 = pc[pc.run == "seed0"].set_index(["method", "ligament"])
    sel = pd.read_csv(OUTR / "seed0" / "selection.csv")
    s2 = sel[sel.family == "GCZ-RL2"]
    s1 = sel[sel.family == "GCZ-RL"].set_index(["fold", "ligament"])
    adopt = s2[s2.config.apply(lambda c: not (c.startswith("F0|ET-") and c.endswith("joint|noaug"))) | (s2.kappa > 0)]
    B = pd.read_csv(OUTR / "seed0" / "experimental_scores" / "summary.csv").set_index("method")
    Bs = pd.read_csv(OUTR / "seed0" / "experimental_scores" / "summary_by_fold.csv")
    dA1 = pd.read_csv(OUTR / "diagnosis" / "expert_annotated_gczrl_seed0_per_landmark.csv")
    dA2 = pd.read_csv(OUTR / "diagnosis" / "expert_annotated_gczrl2_seed0_per_landmark.csv")
    dB1 = pd.read_csv(OUTR / "diagnosis" / "experimental_gczrl_seed0_per_landmark.csv")
    dB2 = pd.read_csv(OUTR / "diagnosis" / "experimental_gczrl2_seed0_per_landmark.csv")
    cnt = lambda d, c: int((d["class"] == c).sum())  # noqa: E731
    variants = ["Geometry-aware", "Confidence-aware", "Geometry+confidence", "Ligament-specific", "Augmentation", "Random forest", "Gradient boosting", "MLP"]
    N = {
        "gczrl": f3(p0.loc["GCZ-RL", "macro_mae_mm"]), "gczrl_p5": f"{p0.loc['GCZ-RL', 'pass5_pct']:.1f}",
        "gczrl_range": f"{f3(rng.loc['GCZ-RL', 'min'])}--{f3(rng.loc['GCZ-RL', 'max'])}",
        "g2": f3(p0.loc["GCZ-RL2", "macro_mae_mm"]), "g2_p5": f"{p0.loc['GCZ-RL2', 'pass5_pct']:.1f}",
        "g2_range": f"{f3(rng.loc['GCZ-RL2', 'min'])}--{f3(rng.loc['GCZ-RL2', 'max'])}",
        "n_adopt": len(adopt), "n_adopt_itl": int((adopt.ligament == "ITL").sum()),
        "low": int(p0.loc["GCZ-RL2", "vs_GCZRL_lower"]), "eq": int(p0.loc["GCZ-RL2", "vs_GCZRL_equal"]), "high": int(p0.loc["GCZ-RL2", "vs_GCZRL_higher"]),
        "p": f"{p0.loc['GCZ-RL2', 'vs_GCZRL_wilcoxon_p']:.2f}",
        "ci": "{} to {}".format(*(sgn(v) for v in ci_of(p0.loc["GCZ-RL2", "ci95_diff_vs_GCZRL_mm"]))),
    }
    for v, k in zip(variants, ["geo", "conf", "geoconf", "lig", "aug", "rf", "gbr", "mlp"]):
        N[k] = f3(p0.loc[v, "macro_mae_mm"])
        N[k + "_range"] = f"{f3(rng.loc[v, 'min'])}--{f3(rng.loc[v, 'max'])}"
        N[k + "_ci"] = "{} to {}".format(*(sgn(x) for x in ci_of(p0.loc[v, "ci95_diff_vs_GCZRL_mm"])))
        N[k + "_p"] = f"{p0.loc[v, 'vs_GCZRL_wilcoxon_p']:.3f}"
    # how often each single variant was below GCZ-RL over the seed runs
    piv = ov.pivot(index="run", columns="method", values="macro_mae_mm")
    for v, k in zip(variants, ["geo", "conf", "geoconf", "lig", "aug", "rf", "gbr", "mlp"]):
        N[k + "_nbelow"] = int((piv[v] < piv["GCZ-RL"]).sum())
    N["g2_nbelow"] = int((piv["GCZ-RL2"] < piv["GCZ-RL"]).sum())
    mean = ov.groupby("method").macro_mae_mm.mean()
    for m, k in (("GCZ-RL", "gczrl"), ("GCZ-RL2", "g2"), ("Augmentation", "aug"), ("Ligament-specific", "lig")):
        N[k + "_mean"] = f3(mean.loc[m])
    N["nruns"] = int(len(piv))
    for lig in ("ITL", "PLL", "SSL", "ISL", "ALL"):
        N[f"{lig}_rl"], N[f"{lig}_g2"] = f3(pc0.loc[("GCZ-RL", lig), "mae_mm"]), f3(pc0.loc[("GCZ-RL2", lig), "mae_mm"])
    N.update({"a_n1": len(dA1), "a_unch1": cnt(dA1, "unchanged"), "a_imp1": cnt(dA1, "improved"), "a_harm1": cnt(dA1, "harmful"),
              "a_n2": len(dA2), "a_unch2": cnt(dA2, "unchanged"), "a_imp2": cnt(dA2, "improved"), "a_harm2": cnt(dA2, "harmful"),
              "a_harm_isl1": int(((dA1["class"] == "harmful") & (dA1.ligament == "ISL")).sum()), "a_imp_isl1": int(((dA1["class"] == "improved") & (dA1.ligament == "ISL")).sum()),
              "a_imp_itl1": int(((dA1["class"] == "improved") & (dA1.ligament == "ITL")).sum()), "a_n_itl1": int((dA1.ligament == "ITL").sum()),
              "b_n1": len(dB1), "b_unch1": cnt(dB1, "unchanged"), "b_imp1": cnt(dB1, "improved"), "b_harm1": cnt(dB1, "harmful"),
              "b_harm_itl1": int(((dB1["class"] == "harmful") & (dB1.ligament == "ITL")).sum()), "b_imp_itl1": int(((dB1["class"] == "improved") & (dB1.ligament == "ITL")).sum()),
              "b_harm_isl1": int(((dB1["class"] == "harmful") & (dB1.ligament == "ISL")).sum()), "b_imp_isl1": int(((dB1["class"] == "improved") & (dB1.ligament == "ISL")).sum()),
              "b_maxcorr1": f"{dB1.correction_mm.max():.1f}", "a_maxcorr1": f"{dA1.correction_mm.max():.1f}",
              "b_imp2": cnt(dB2, "improved"), "b_harm2": cnt(dB2, "harmful")})
    # ITL: lateral position relative to the vertebra (centre = mean x of its reference landmarks; x is left-right in both frames)
    def itl_lateral(d, key):
        cx = d.groupby(key).ref_x.transform("mean")
        it = d[d.ligament == "ITL"]
        c = cx[it.index]
        offset = ((it.gcz_x - c).abs() - (it.ref_x - c).abs()).mean()      # > 0: GCZ point lateral to the reference
        lat_corr = (np.sign(it.gcz_x - c) * it.correction_x).mean()       # > 0: correction moves outwards
        comp = np.abs(it[["correction_x", "correction_y", "correction_z"]].values).mean(0)
        return offset, lat_corr, comp
    oa, la, _ = itl_lateral(dA1, ["vertebra"])
    ob, lb, cb = itl_lateral(dB1, ["fold", "vertebra"])
    # the ITL sentence below was written for corrections that are mainly antero-posterior and superior-inferior;
    # whether that holds is recorded, and the sentence follows the numbers either way
    itl_ap_si = bool(oa < 0 < la and ob > 0 and cb[0] < max(cb[1], cb[2]))
    if not itl_ap_si:
        print(f"note: ITL corrections on the Experimental Dataset are mainly left-right (mean |LR|, |AP|, |SI| = {cb.round(2).tolist()} mm)")
    N.update({"itl_corrections_mainly_ap_si": itl_ap_si, "b_itl_comp": ", ".join(f"{v:.1f}" for v in cb)})
    N.update({"a_itl_medial": f"{-oa:.1f}", "a_itl_latcorr": f"{la:.1f}", "b_itl_lateral": f"{ob:.1f}", "b_itl_latcorr": f"{lb:.2f}",
              "b_itl_maxcorr": f"{dB1[dB1.ligament == 'ITL'].correction_mm.max():.1f}"})
    # the remaining deviations on the Experimental Dataset: left-right is the largest mean component for ALL, ITL, and CL
    comp = dB1.groupby("ligament")[["abs_LR", "abs_AP", "abs_SI"]].mean()
    assert all(comp.loc[l].idxmax() == "abs_LR" for l in ("ALL", "ITL", "CL")), comp
    N["b_lr_classes"] = [l for l in comp.index if comp.loc[l].idxmax() == "abs_LR"]
    g = lambda m, k: B.loc[m, k]  # noqa: E731
    N.update({"b_gz": f2(g("GCZ", "macro_mae_mm")), "b_rl": f2(g("GCZ-RL", "macro_mae_mm")), "b_g2": f2(g("GCZ-RL2", "macro_mae_mm")),
              "b_g2_range": f"{f2(g('GCZ-RL2', 'mae_min'))}--{f2(g('GCZ-RL2', 'mae_max'))}",
              "b_var_min": f2(B.loc[variants, "macro_mae_mm"].min()), "b_var_max": f2(B.loc[variants, "macro_mae_mm"].max()),
              "b_sld4": f2(g("SLD", "macro_mae_SLD_classes_mm")), "b_gz4": f2(g("GCZ", "macro_mae_SLD_classes_mm")),
              "b_rl4": f2(g("GCZ-RL", "macro_mae_SLD_classes_mm")), "b_g24": f2(g("GCZ-RL2", "macro_mae_SLD_classes_mm")),
              "b_sld4_p5": f"{g('SLD', 'pass5_SLD_classes_pct'):.1f}", "b_gz4_p5": f"{g('GCZ', 'pass5_SLD_classes_pct'):.1f}",
              "b_sld_itl": f2(g("SLD", "mae_ITL")), "b_sld_ssl": f2(g("SLD", "mae_SSL")), "b_sld_all": f2(g("SLD", "mae_ALL")), "b_sld_pll": f2(g("SLD", "mae_PLL"))})
    # inner selection: in how many class-fold selections augmentation or ligament-specific regressors had the lowest inner error
    grid = pd.read_csv(OUTR / "seed0" / "inner_grid.csv.gz")
    best = grid.sort_values("inner_loso_mae_mm").groupby(["fold", "ligament"]).head(1)
    N["n_inner_best_aug_or_lig"] = int(((best.augment) | (best.scope == "class")).sum())
    is_rl = (grid.features == "F0") & (~grid.augment) & (grid.scope == "joint") & grid.estimator.str.startswith("ET") & (grid.kappa < 0)
    best = best.set_index(["fold", "ligament"])
    gain = (1 - best.inner_loso_mae_mm / grid[is_rl].groupby(["fold", "ligament"]).inner_loso_mae_mm.min()) * 100
    al = best.augment | (best.scope == "class")
    assert gain[al].max() < 100 * g2_margin() and (gain >= 100 * g2_margin()).sum() == N["n_adopt"], (gain[al].max(), (gain >= 2).sum())
    N["auglig_maxgain"] = f"{gain[al].max():.1f}"
    N["adopt_gain_range"] = f"{gain[gain >= 100 * g2_margin()].min():.1f}--{gain[gain >= 100 * g2_margin()].max():.1f}"
    # per-vertebra difference GCZ-RL2 - GCZ-RL
    pv = pd.read_csv(OUTR / SUMM / "per_vertebra.csv")
    pv = pv[pv.run == "seed0"].pivot(index="case", columns="method", values="macro_mae_mm")
    N["pv_maxdiff_A"] = f2((pv["GCZ-RL2"] - pv["GCZ-RL"]).abs().max())
    pb = pd.read_csv(OUTR / "seed0" / "experimental_scores" / "per_vertebra.csv")
    pb = pb.pivot_table(index=["fold", "level"], columns="method", values="macro_mae_mm")
    N["pv_maxdiff_B"] = f2((pb["GCZ-RL2"] - pb["GCZ-RL"]).abs().max())
    adopted = "; ".join(f"{r.ligament} in fold {r.fold[-3:]}: {r.config.split('|')[1]}" + (", geometry-aware" if r.config.startswith("F1") else "")
                        + (f", $\\kappa={r.kappa:g}$~mm" if r.kappa > 0 else "") for r in adopt.itertuples())
    N["adopted"] = adopted
    below_runs = (f"it was not lower in any of the {N['nruns']} seed runs" if N["g2_nbelow"] == 0
                  else f"lower in {N['g2_nbelow']} of the {N['nruns']} seed runs")
    seed_means = (f"both reached {N['aug_mean']}~mm" if N["aug_mean"] == N["lig_mean"]
                  else f"they reached {N['aug_mean']} and {N['lig_mean']}~mm")
    itl_sentence = (f"were mainly antero-posterior and superior--inferior, with a mean lateral component of {N['b_itl_latcorr']}~mm, so that they did not reduce this offset"
                    if N["itl_corrections_mainly_ap_si"] else
                    f"were mainly left--right (mean absolute components {N['b_itl_comp']}~mm, left--right, antero-posterior, superior--inferior), with a mean outward component of {N['b_itl_latcorr']}~mm")
    text = rf"""\subsection{{Extended residual correction (GCZ-RL2)}}
\label{{ssec:gczrl2_results}}

\revstart
\paragraph{{Expert-Annotated Dataset}} Table~\ref{{tab:gczrl2_ablation}} and Fig.~\ref{{fig:ablation}} report every variant: the outer-fold results of the primary run (seed offset 0) with the range over the {N['nruns']} seed offsets, and the frozen fold models on the Experimental Dataset. The re-implemented GCZ-RL reproduced the published result ({N['gczrl']}~mm, Pass@5 {N['gczrl_p5']}\%). GCZ-RL2, defined by the pre-specified rule, adopted a configuration other than GCZ-RL in {N['n_adopt']} of the 21 class--fold selections ({adopted}; Table~\ref{{tab:gczrl2_selection}}). Its macro-averaged MAE was {N['g2']}~mm ({N['g2_range']}~mm over the seed offsets) against {N['gczrl']}~mm ({N['gczrl_range']}~mm) for GCZ-RL. It was lower than GCZ-RL in {N['low']} of the 98 vertebra--class cases, equal in {N['eq']}, and higher in {N['high']} (Wilcoxon $p={N['p']}$; 95\% bootstrap interval of the difference {N['ci']}~mm), and {below_runs}. GCZ-RL2 therefore did not improve on GCZ-RL, and GCZ-RL remains the method of this paper.

Among the single dimensions, augmentation ({N['aug']}~mm; interval of the difference {N['aug_ci']}~mm) and ligament-specific regressors ({N['lig']}~mm; {N['lig_ci']}~mm) had the lowest errors in the primary run and were below GCZ-RL in {N['aug_nbelow']} and {N['lig_nbelow']} of the {N['nruns']} seed runs ({N['aug_range']} and {N['lig_range']}~mm), but both intervals include zero, and averaged over the seed offsets {seed_means} against {N['gczrl_mean']}~mm for GCZ-RL ({N['g2_mean']}~mm for GCZ-RL2). Geometry-aware features ({N['geo']}~mm), their combination with confidence gating ({N['geoconf']}~mm), confidence gating alone ({N['conf']}~mm), and gradient boosting ({N['gbr']}~mm) did not differ significantly from GCZ-RL, whereas the random forest ({N['rf']}~mm, $p={N['rf_p']}$) and the perceptron ({N['mlp']}~mm, $p={N['mlp_p']}$) had higher errors (Wilcoxon tests not corrected for the eight comparisons). In the inner leave-one-subject-out, in which one subject predicts the other, augmentation or ligament-specific regressors gave the lowest error in {N['n_inner_best_aug_or_lig']} of the 21 class--fold selections, but by at most {N['auglig_maxgain']}\% relative to GCZ-RL, below the margin of the rule, whereas the {N['n_adopt']} adopted configurations lowered the inner error by {N['adopt_gain_range']}\%. Choosing augmentation or ligament-specific regressors after inspecting the outer results would be a selection on the test folds; they are therefore reported as hypotheses for evaluation on independent data, not as an improved method. By class (Table~\ref{{tab:gczrl2_class}}), GCZ-RL2 differed from GCZ-RL mainly for PLL ({N['PLL_g2']} against {N['PLL_rl']}~mm), SSL ({N['SSL_g2']} against {N['SSL_rl']}~mm), and ITL ({N['ITL_g2']} against {N['ITL_rl']}~mm).

\paragraph{{Error analysis}} The per-landmark analysis (Fig.~\ref{{fig:error_analysis}}) shows where the residual correction acts. On the Expert-Annotated Dataset, GCZ-RL left {N['a_unch1']} of the {N['a_n1']} matched landmarks unchanged, improved {N['a_imp1']}, and harmed {N['a_harm1']} (error change of more than 0.25~mm); {N['a_imp_itl1']} of its {N['a_n_itl1']} ITL landmarks improved, with corrections of up to {N['a_maxcorr1']}~mm, and the harmful corrections were concentrated in ISL ({N['a_harm_isl1']} harmful against {N['a_imp_isl1']} improved). GCZ-RL2 corrected more landmarks ({N['a_imp2']} improved) but also harmed more ({N['a_harm2']}), so that the errors did not change on balance. On the Experimental Dataset, the corrections of GCZ-RL (at most {N['b_maxcorr1']}~mm) were harmful more often ({N['b_harm1']} of {N['b_n1']} candidate--fold pairs) than helpful ({N['b_imp1']}), most clearly for ITL ({N['b_harm_itl1']} against {N['b_imp_itl1']}) and ISL ({N['b_harm_isl1']} against {N['b_imp_isl1']}). For ITL, the two datasets differ in where the reference lies: on the Expert-Annotated Dataset, the GCZ points lay on average {N['a_itl_medial']}~mm medial to the expert landmarks, which mark the extreme tips of the transverse processes, and the correction moved them {N['a_itl_latcorr']}~mm laterally; on the Experimental Dataset, the GCZ points lay {N['b_itl_lateral']}~mm lateral to the candidates, which lie medial to the tips (Section~\ref{{ssec:ansys_results}}), and the corrections (at most {N['b_itl_maxcorr']}~mm) {itl_sentence}. The remaining deviations on the Experimental Dataset were mainly left--right for ALL, ITL, and CL. Per vertebra (Fig.~\ref{{fig:per_vertebra}}), the macro-averaged MAE of GCZ-RL2 differed from that of GCZ-RL by at most {N['pv_maxdiff_A']}~mm on the held-out vertebrae and {N['pv_maxdiff_B']}~mm on the vertebrae of the Experimental Dataset.

\paragraph{{Experimental Dataset}} With the frozen fold models, GCZ-RL2 reached {N['b_g2']}~mm ({N['b_g2_range']}~mm over the folds) against {N['b_rl']}~mm for GCZ-RL and {N['b_gz']}~mm for GCZ, and the single variants ranged from {N['b_var_min']} to {N['b_var_max']}~mm (Table~\ref{{tab:gczrl2_ablation}}); no variant changed the agreement with the candidates materially. On the four classes with SLD output (ALL, PLL, SSL, ITL), the macro-averaged MAE was {N['b_gz4']}~mm for GCZ, {N['b_rl4']}~mm for GCZ-RL, {N['b_g24']}~mm for GCZ-RL2, and {N['b_sld4']}~mm for SLD; SLD was closest for ALL ({N['b_sld_all']}~mm) and PLL ({N['b_sld_pll']}~mm) and farthest for SSL ({N['b_sld_ssl']}~mm) and ITL ({N['b_sld_itl']}~mm), and it had the highest Pass@5 on these classes ({N['b_sld4_p5']}\% against {N['b_gz4_p5']}\% for GCZ).
\revend
"""
    (TOOLS / "rev4_gczrl2_results_text.tex").write_text(text, encoding="utf-8")
    json.dump(N, open(OUTR / "text_numbers.json", "w"), indent=1)
    print(json.dumps(N, indent=1)[:3000])


if __name__ == "__main__":
    main()
