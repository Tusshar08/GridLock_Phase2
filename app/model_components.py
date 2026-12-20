"""Model wrappers pickled into the bundles; must stay importable as `model_components`."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class TabularGBM:
    """LightGBM / XGBoost / CatBoost classifier that takes a raw feature DataFrame."""

    def __init__(self, kind: str, num_cols: list[str], cat_cols: list[str], params: dict[str, Any] | None = None):
        self.kind = kind
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.params = dict(params or {})
        self.model = None
        self.categories_: dict[str, list[str]] = {}
        self.classes_ = None
        self.best_iteration_: int | None = None

    def _frame(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X = X.reindex(columns=self.num_cols + self.cat_cols)
        out = {col: pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float) for col in self.num_cols}
        for col in self.cat_cols:
            values = X[col].astype("string").fillna("unknown").str.strip().str.lower()
            if self.kind == "catboost":
                out[col] = values.astype(str)
                continue
            if fit:
                self.categories_[col] = sorted(values.unique().tolist())
            out[col] = pd.Categorical(values, categories=self.categories_[col])
        return pd.DataFrame(out, index=X.index)

    def fit(self, X, y, sample_weight=None, eval_set=None, n_estimators: int | None = None):
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        Xf = self._frame(X, fit=True)
        Xv = yv = None
        if eval_set is not None:
            Xv, yv = self._frame(eval_set[0]), np.asarray(eval_set[1]).astype(int)
        params = dict(self.params)
        if n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        use_es = eval_set is not None and n_estimators is None

        if self.kind == "lightgbm":
            import lightgbm as lgb

            self.model = lgb.LGBMClassifier(verbose=-1, **params)
            kwargs: dict[str, Any] = {"sample_weight": sample_weight}
            if use_es:
                kwargs.update(eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
            self.model.fit(Xf, y, **kwargs)
            self.best_iteration_ = int(self.model.best_iteration_ or params.get("n_estimators", 100)) if use_es else params.get("n_estimators")
        elif self.kind == "xgboost":
            import xgboost as xgb

            objective = {"objective": "binary:logistic"} if n_classes == 2 else {"objective": "multi:softprob"}
            self.model = xgb.XGBClassifier(
                enable_categorical=True, tree_method="hist", max_cat_to_onehot=1,
                early_stopping_rounds=100 if use_es else None, **objective, **params,
            )
            kwargs = {"sample_weight": sample_weight, "verbose": False}
            if use_es:
                kwargs["eval_set"] = [(Xv, yv)]
            self.model.fit(Xf, y, **kwargs)
            self.best_iteration_ = int(self.model.best_iteration + 1) if use_es else params.get("n_estimators")
        elif self.kind == "catboost":
            from catboost import CatBoostClassifier

            self.model = CatBoostClassifier(
                cat_features=self.cat_cols, verbose=False, allow_writing_files=False,
                loss_function="Logloss" if n_classes == 2 else "MultiClass", **params,
            )
            kwargs = {"sample_weight": sample_weight}
            if use_es:
                kwargs.update(eval_set=(Xv, yv), early_stopping_rounds=100, use_best_model=True)
            self.model.fit(Xf, y, **kwargs)
            self.best_iteration_ = int(self.model.get_best_iteration() + 1) if use_es else params.get("iterations", params.get("n_estimators"))
        else:
            raise ValueError(f"Unknown model kind: {self.kind}")
        return self

    def predict_proba(self, X) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self._frame(X)), dtype=float)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def feature_importance(self) -> pd.Series:
        cols = self.num_cols + self.cat_cols
        if self.kind == "catboost":
            values = self.model.get_feature_importance()
        else:
            values = self.model.feature_importances_
        return pd.Series(values, index=cols).sort_values(ascending=False)


class WeightedEnsemble:
    """Weighted average of member ``predict_proba`` outputs."""

    def __init__(self, members: dict[str, TabularGBM], weights: dict[str, float]):
        self.members = members
        total = sum(weights.values()) or 1.0
        self.weights = {k: float(v) / total for k, v in weights.items()}
        self.classes_ = next(iter(members.values())).classes_

    def predict_proba(self, X) -> np.ndarray:
        return sum(self.weights[name] * m.predict_proba(X) for name, m in self.members.items() if self.weights.get(name, 0) > 0)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]



GBM_PARAMS = {
    "lightgbm": dict(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8,
                     subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0, cat_smooth=20, min_data_per_group=30,
                     random_state=42, n_jobs=-1),
    "xgboost": dict(n_estimators=3000, learning_rate=0.03, max_depth=5, min_child_weight=3, subsample=0.8,
                    colsample_bytree=0.6, reg_lambda=2.0, random_state=42, n_jobs=-1),
    "catboost": dict(n_estimators=3000, learning_rate=0.05, depth=6, l2_leaf_reg=5, random_seed=42, thread_count=-1),
}


def chrono_split(df: pd.DataFrame):
    """70 / 15 / 15 split ordered by start time."""
    df = df.assign(_t=pd.to_datetime(df["start_datetime"], errors="coerce", utc=True)).sort_values("_t", kind="stable")
    df = df.drop(columns="_t").reset_index(drop=True)
    a, b = int(len(df) * 0.70), int(len(df) * 0.85)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def split_cols(df: pd.DataFrame, cols: list[str]):
    cat = [c for c in cols if df[c].dtype == object or str(df[c].dtype).startswith(("string", "category"))]
    return [c for c in cols if c not in cat], cat


def _weights(y, weighted: bool):
    from sklearn.utils.class_weight import compute_sample_weight

    return compute_sample_weight("balanced", y) ** 0.5 if weighted else None


def fit_candidate(kind: str, num, cat, tr, va, target: str, weighted: bool = False) -> TabularGBM:
    """Train with early stopping on the validation window."""
    model = TabularGBM(kind, num, cat, GBM_PARAMS[kind])
    model.weighted = weighted
    return model.fit(tr, tr[target], sample_weight=_weights(tr[target], weighted), eval_set=(va, va[target]))


def refit_full(model: TabularGBM, full: pd.DataFrame, target: str) -> TabularGBM:
    """Refit on all rows with the early-stopped iteration count (+15% for the extra data)."""
    n = max(50, int((model.best_iteration_ or 300) * 1.15))
    weighted = getattr(model, "weighted", False)
    out = TabularGBM(model.kind, model.num_cols, model.cat_cols, GBM_PARAMS[model.kind])
    return out.fit(full, full[target], sample_weight=_weights(full[target], weighted), n_estimators=n)


def weight_grid(names: list[str], step: float = 0.25):
    import itertools

    ticks = np.arange(0, 1 + 1e-9, step)
    for combo in itertools.product(ticks, repeat=len(names)):
        if abs(sum(combo) - 1) < 1e-9 and sum(c > 0 for c in combo) >= 2:
            yield dict(zip(names, combo))
