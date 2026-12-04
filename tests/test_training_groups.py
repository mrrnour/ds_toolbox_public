"""Group-aware CV: ``groups`` reaches the splitter in ml_prediction, ml_comparison and the
nested CV, so a GroupKFold keeps every group's rows in one validation fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from dstoolbox.ml_funcs.training import ml_comparison, ml_prediction, ml_prediction_nested_cv


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(0)
    n = 120
    groups = pd.Series(np.repeat(np.arange(12), n // 12), name="card")
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int), name="y")
    return X, y, groups


def folds_of_each_group(y_model: pd.DataFrame, groups: pd.Series) -> pd.Series:
    """How many validation folds each group's rows landed in."""
    folds = y_model.assign(group=groups.loc[y_model.index].to_numpy())
    return folds.groupby("group")["CV_Iteration"].nunique()


def test_ml_prediction_passes_groups_to_the_splitter(data) -> None:
    X, y, groups = data
    y_model, models, _ = ml_prediction(LogisticRegression(), X, y, GroupKFold(n_splits=3),
                                       groups=groups)  # fmt: skip
    assert len(models) == 3
    assert (folds_of_each_group(y_model, groups) == 1).all()
    assert sorted(y_model.index) == list(range(len(X)))  # every row validated once


def test_ml_prediction_without_groups_behaves_as_before(data) -> None:
    X, y, _ = data
    from sklearn.model_selection import KFold

    y_model, models, _ = ml_prediction(LogisticRegression(), X, y, KFold(n_splits=3))
    assert len(models) == 3 and len(y_model) == len(X)


def test_ml_comparison_passes_groups_through(data) -> None:
    X, y, groups = data
    metrics, predictions = ml_comparison(
        [LogisticRegression()], X, y, ["accuracy"], GroupKFold(n_splits=4), plot=False,
        verbose=False, show_capabilities=False, return_predictions=True, groups=groups,
    )  # fmt: skip
    assert not metrics.empty
    assert (folds_of_each_group(predictions, groups) == 1).all()


def test_nested_cv_splits_both_levels_by_group(data) -> None:
    xgboost = pytest.importorskip("xgboost")
    X, y, groups = data
    model = xgboost.XGBClassifier(n_estimators=20, early_stopping_rounds=5, n_jobs=1)
    y_model, _ = ml_prediction_nested_cv(model, X, y, GroupKFold(n_splits=3),
                                         GroupKFold(n_splits=2), groups=groups)  # fmt: skip
    outer = y_model.assign(outer=y_model["CV_Iteration"].str.split("_").str[0],
                           group=groups.loc[y_model.index].to_numpy())  # fmt: skip
    assert (outer.groupby("group")["outer"].nunique() == 1).all()
