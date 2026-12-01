"""Check that the framework reproduces the published GCZ-RL fold holding out S01 (selection and predicted points)."""
import numpy as np
import pandas as pd

import run_loso2 as R
from gczrl2 import gczrl, LIGAMENTS

F = R.Fold("Verse005", 0)
F.build_rows()
grid = []
for cfg in [c for c in R.CONFIGS if c[0] == "F0" and c[1] in R.ETS and c[2] == "joint" and not c[3]]:
    grid += F.grid(cfg, F.inner_predictions(cfg))
grid = pd.DataFrame(grid)
grid["cfg"] = [tuple([f, e, s, a]) for f, e, s, a in zip(grid.features, grid.estimator, grid.scope, grid.augment)]
stored = pd.read_csv(R.P2 / "outputs" / "table_P2_6_selected_models.csv")
stored = stored[stored.held_out_subject == "S01"].set_index("ligament")
cache = {}
pred = pd.read_csv(R.P2 / "outputs" / "predictions_gczrl.csv")
pred = pred[pred.patient == "Verse005"]
dev = []
for lig in LIGAMENTS:
    r = R.select(grid[grid.ligament == lig], R.FAMILIES["GCZ-RL"])
    print(lig, r.estimator, r.alpha, round(r.inner_loso_mae_mm, 3), "| stored", stored.loc[lig, "extra_trees"], stored.loc[lig, "alpha"], stored.loc[lig, "inner_loso_mae_mm"])
    model = F.final_model(r.cfg, lig, cache)
    for key in F.test_keys:
        d = F.test_X.get((key, lig))
        if d is None:
            continue
        import gczrl2 as g2
        dp, sg = g2.predict(model, r.cfg[1], d["F0"])
        fin = g2.correct(F.ctx, F.ctx, F.verts_of(key), d["gp"], lig, dp, sg, F.radius[lig], None, r.alpha)
        s = pred[(pred.level == key[1]) & (pred.ligament == lig)].sort_values("point_index")[["x", "y", "z"]].to_numpy()
        dev.append(np.abs(fin - s).max())
print("max deviation from stored GCZ-RL predictions (mm):", max(dev))
