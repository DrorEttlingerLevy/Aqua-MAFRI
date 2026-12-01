"""Regression validation of the feeding-intensity label (paper Sec. 2.5, Sec. 3.4, Tables 1-2, A.2).

Reimplemented from the paper's description: grid search with K-fold CV (MSE) on an 80 %
training split, then 10-fold cross-validated R², RMSE and MAE (mean ± SD) with a
t-based 95 % CI for R², held-out test metrics, residual diagnostics and feature importances.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split


def make_models(random_state: int) -> Dict[str, Any]:
    from xgboost import XGBRegressor

    return {
        "xgboost": XGBRegressor(objective="reg:squarederror", random_state=random_state, n_jobs=1),
        "random_forest": RandomForestRegressor(random_state=random_state, n_jobs=1),
    }


def _ci95(values: np.ndarray) -> tuple[float, float]:
    """Two-sided 95 % CI of the mean using the t distribution (n - 1 degrees of freedom)."""
    n = values.size
    half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return float(values.mean() - half), float(values.mean() + half)


def breusch_pagan_p(residuals: np.ndarray, X: np.ndarray) -> float:
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.tools.tools import add_constant

    return float(het_breuschpagan(residuals, add_constant(X))[1])


def evaluate(events: pd.DataFrame, cfg: dict) -> Dict[str, Any]:
    v = cfg["validation"]
    features: List[str] = v["features"]
    target: str = v["target"]
    data = events.dropna(subset=features + [target])
    if len(data) < 2 * v["cv_folds"]:
        raise ValueError(f"Only {len(data)} usable events; need at least {2 * v['cv_folds']}")
    X = data[features].to_numpy(dtype=float)
    y = data[target].to_numpy(dtype=float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=v["test_size"], random_state=v["random_state"])
    kfold = KFold(n_splits=v["cv_folds"], shuffle=True, random_state=v["random_state"])

    pearson = data[[target] + features].corr(method="pearson")
    results: Dict[str, Any] = {"n_events": int(len(data)), "features": features, "target": target,
                               "pearson": pearson, "models": {}}

    for name, model in make_models(v["random_state"]).items():
        grid = GridSearchCV(model, v["grids"][name], cv=kfold, scoring="neg_mean_squared_error", n_jobs=-1)
        grid.fit(X_tr, y_tr)
        best = grid.best_estimator_

        cv = cross_validate(
            best, X, y, cv=kfold,
            scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
        )
        r2 = cv["test_r2"]
        rmse = -cv["test_rmse"]
        mae = -cv["test_mae"]

        best.fit(X_tr, y_tr)
        pred = best.predict(X_te)
        resid = y_te - pred
        perm = permutation_importance(best, X_te, y_te, n_repeats=30, random_state=v["random_state"])

        results["models"][name] = {
            "best_params": grid.best_params_,
            "cv_r2_mean": float(r2.mean()), "cv_r2_std": float(r2.std(ddof=1)),
            "cv_r2_ci95": _ci95(r2),
            "cv_rmse_mean": float(rmse.mean()), "cv_rmse_std": float(rmse.std(ddof=1)),
            "cv_mae_mean": float(mae.mean()), "cv_mae_std": float(mae.std(ddof=1)),
            "test_r2": float(r2_score(y_te, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
            "test_mae": float(mean_absolute_error(y_te, pred)),
            "shapiro_p": float(stats.shapiro(resid).pvalue) if resid.size >= 3 else float("nan"),
            "breusch_pagan_p": breusch_pagan_p(resid, X_te),
            "impurity_importance": dict(zip(features, map(float, best.feature_importances_))),
            "permutation_importance": dict(zip(features, map(float, perm.importances_mean))),
        }
    return results


def metrics_table(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 1 layout: R², RMSE, MAE (mean ± SD over CV folds) and 95 % CI for R²."""
    rows = []
    for name, m in results["models"].items():
        lo, hi = m["cv_r2_ci95"]
        rows.append({
            "model": name,
            "R2": f"{m['cv_r2_mean']:.4f} ± {m['cv_r2_std']:.4f}",
            "RMSE": f"{m['cv_rmse_mean']:.4f} ± {m['cv_rmse_std']:.4f}",
            "MAE": f"{m['cv_mae_mean']:.4f} ± {m['cv_mae_std']:.4f}",
            "R2_CI95": f"[{lo:.4f}, {hi:.4f}]",
            "test_R2": round(m["test_r2"], 4),
            "shapiro_p": round(m["shapiro_p"], 4),
            "breusch_pagan_p": round(m["breusch_pagan_p"], 4),
            "best_params": m["best_params"],
        })
    return pd.DataFrame(rows)
