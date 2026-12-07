"""Build poster/data.json for the no-inference poster demo.

Reads the per-dataset results written by talks/fado/realdata/run_real.py (paper model
probe_intersample_L_seed0, 512-row subsample, 30 bootstrap resamples; TreeSHAP on a GBM fitted
to standardised y) and adds permutation importance (plus bootstrap sds for SHAP and permutation importance, see below): the same GBM, 5-fold, importance = drop in
held-out R^2 when a column is shuffled (10 shuffles), averaged over folds.

Usage: python tools/make_poster_data.py <results_dir> poster/data.json   (also writes poster/data.js)
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
import shap

res, out = Path(sys.argv[1]), Path(sys.argv[2])
NAMES = ["titanic", "adult", "compas", "heart", "student", "bike", "nhanes", "lalonde_log", "nhefs", "cattaneo2"]
std = lambda a: (a - a.mean(0)) / a.std(0)
D = {}
for name in NAMES:
    z = np.load(res / f"{name}.npz", allow_pickle=True)
    X, y = z["X"].astype(float), z["y"].astype(float)
    Z, yz = std(X), std(y)
    pis = []
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(Z)):
        gbm = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
        gbm.fit(Z[tr], yz[tr])
        pis.append(permutation_importance(gbm, Z[te], yz[te], n_repeats=10, random_state=k, scoring="r2").importances_mean)
    pi = np.mean(pis, 0)
    # uncertainty for the baselines, matched to FADO's: 30 bootstrap resamples; each refits the GBM,
    # takes mean |TreeSHAP| on the resample and permutation importance on the out-of-bag rows
    sb, pb = [], []
    for bi in range(30):
        r = np.random.default_rng(1000 + bi); ib = r.integers(0, len(yz), len(yz)); oob = np.setdiff1d(np.arange(len(yz)), ib)
        gbm = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=bi)
        gbm.fit(Z[ib], yz[ib])
        sb.append(np.abs(shap.TreeExplainer(gbm).shap_values(Z[ib])).mean(0))
        pb.append(permutation_importance(gbm, Z[oob], yz[oob], n_repeats=5, random_state=bi, scoring="r2").importances_mean)
    sb, pb = np.array(sb), np.array(pb)
    boots = z["boots"]
    D[name] = dict(
        y=str(z["ylab"]), n_total=int(z["n_total"]), n_used=int(len(y)), cv_r2=round(float(z["cv_r2"]), 3),
        features=[str(v) for v in z["names"]],
        fado=[round(float(v), 3) for v in z["tau_hat"]],
        fado_sd=[round(float(v), 3) for v in boots.std(0, ddof=1)],
        shap=[round(float(v), 4) for v in np.abs(z["shap"]).mean(0)],
        shap_sd=[round(float(v), 4) for v in sb.std(0, ddof=1)],
        perm=[round(float(v), 4) for v in pi],
        perm_sd=[round(float(v), 4) for v in pb.std(0, ddof=1)],
        sd_x=[float(f"{v:.4g}") for v in X.std(0)], sd_y=float(f"{y.std():.4g}"),
        binary=[bool(set(np.unique(c)) <= {0.0, 1.0}) for c in X.T],
    )
    print(name, " ".join(f"{f}:{p:.3f}" for f, p in zip(D[name]["features"], pi)), flush=True)
out.parent.mkdir(exist_ok=True)
json.dump(D, open(out, "w"), indent=1)
out.with_suffix(".js").write_text("window.FADO_DATA = " + json.dumps(D) + ";\n")
