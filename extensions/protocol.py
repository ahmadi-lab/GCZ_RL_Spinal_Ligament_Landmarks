"""Write the pre-specified protocol of the GCZ-RL2 experiments (before any outer-fold result of a new variant exists)."""
import datetime as dt
import json
from pathlib import Path

import run_loso2 as R

P = {
    "written_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    "development_data": "Expert-Annotated Dataset, 14 lumbar vertebrae of S01-S03, patient-level LOSO (3 outer folds); "
                        "GCZ geometry from the checkpoints of the primary evaluation",
    "inner_selection": "leave-one-subject-out on the two training subjects of each outer fold, exactly as GCZ-RL "
                       "(inner contexts and correction radii without the inner held-out subject)",
    "configurations": [R.cfg_name(c) for c in R.CONFIGS],
    "kappas_mm": [None, 1.0, 2.0, 4.0], "alphas": R.ALPHAS,
    "families": {
        "GCZ-RL": "F0, ET-1..4, joint, no gating, no augmentation (the published method)",
        "Geometry-aware": "F1, ET-1..4, joint", "Confidence-aware": "F0, ET-1..4, joint, kappa in {none, 1, 2, 4}",
        "Ligament-specific": "F0, ET-1..4, one model per class", "Geometry+confidence": "F1, ET-1..4, joint, kappa grid",
        "Augmentation": "F0, ET-1..4, joint, one rigidly perturbed copy per training vertebra",
        "Random forest": "F0, RF, joint", "Gradient boosting": "F0, GBR, joint", "MLP": "F0, MLP, joint"},
    "selection_within_family": "per class, the configuration (and kappa, alpha) with the lowest inner-LOSO MAE",
    "final_model": "GCZ-RL2: per class, the best configuration over all families if its inner-LOSO MAE is at least 2 % below "
                   "the best GCZ-RL configuration of the class, otherwise the GCZ-RL configuration. This rule, not the outer "
                   "results, defines the final model; all families are reported as ablations.",
    "outer_evaluation": "code/ligament/metrics.py: Hungarian matching within vertebra and class; MAE averaged over cases "
                        "of a class then over classes; Pass@5 averaged over vertebra-class cases (Table 5 convention); "
                        "paired Wilcoxon over the 98 vertebra-class cases and cluster bootstrap over the 14 vertebrae "
                        "(5000 replicates) for GCZ-RL2 versus GCZ-RL",
    "seeds": "seed offsets 0-4 of all stochastic estimators (and of the augmentation rotations); offset 0 is the primary run; "
             "the mean and range over the five runs are reported",
    "experimental_dataset": "the frozen fold models are applied once to the Experimental Dataset after the final model is "
                            "fixed; it was inspected in earlier analyses and is not an unseen test set; no choice uses it",
}
out = Path(__file__).resolve().parent / "outputs"
out.mkdir(exist_ok=True)
p = out / "protocol.json"
if not p.exists():
    p.write_text(json.dumps(P, indent=1), encoding="utf-8")
print(p.read_text(encoding="utf-8")[:400])
