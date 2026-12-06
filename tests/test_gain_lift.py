"""The gain/lift chart splits the ranked rows into groups (pandas 3 safe)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from dstoolbox.ml_funcs.classifier_report import ProbabilisticClassifierReport


def test_gain_lift_groups_cover_every_row(tmp_path):
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 203), name="y")
    prob = pd.Series(rng.random(203), name="p")
    summary, _, _ = ProbabilisticClassifierReport(y, prob).plot_gain_lift(
        group_no=10, outputFile=[str(tmp_path / "gain.png"), str(tmp_path / "lift.png")])
    assert summary["case"].sum() == 203 and len(summary) == 10
    assert summary["event"].sum() == int(y.sum())
    assert (tmp_path / "gain.png").exists() and (tmp_path / "lift.png").exists()


def test_precision_recall_draws_on_current_scikit_learn(tmp_path):
    rng = np.random.default_rng(1)
    y = pd.Series(rng.integers(0, 2, 120), name="y")
    prob = pd.Series(rng.random(120), name="p")
    ProbabilisticClassifierReport(y, prob).plot_precision_recall(
        outputFile=str(tmp_path / "pr.png"))
    assert (tmp_path / "pr.png").exists()
