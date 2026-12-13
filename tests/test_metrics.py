import numpy as np

from healthsense.evaluation.metrics import episode_metrics, evaluate_predictions


def test_episode_metrics_resets_by_group():
    y = np.array([1, 1, 0, 1, 1, 0])
    p = np.array([0.9, 0.9, 0.1, 0.9, 0.9, 0.1])
    result = episode_metrics(
        y, p, threshold=0.5, hop_seconds=5, group_ids=np.array(["A"] * 3 + ["B"] * 3)
    )
    assert result["n_true_episodes"] == 2
    assert result["stress_episode_recall"] == 1.0


def test_metrics_returns_frontier():
    y = np.array([0, 1, 2, 1, 0, 2])
    p = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.7, 0.1],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    metrics, frontier = evaluate_predictions(
        y, p, hop_seconds=5, thresholds=[0.3, 0.5, 0.7], target_false_alert_minutes_per_hour=10
    )
    assert "macro_f1" in metrics
    assert len(frontier) == 3


def test_subject_slices_keep_independent_session_clocks_and_positional_alignment():
    import pandas as pd

    from healthsense.evaluation.metrics import slice_metrics

    # A and B start together. Only session A's stress episode is detected.
    metadata = pd.DataFrame(
        {
            "subject_id": ["P", "Q", "P", "P", "Q", "P"],
            "session_id": ["B", "A", "A", "B", "A", "A"],
            "window_end_s": [10, 5, 5, 5, 10, 10],
        },
        index=[30, 7, 39, 3, 4, 17],
    )
    truth = np.array([0, 1, 1, 1, 0, 0])
    scores = np.array([0.1, 0.9, 0.9, 0.1, 0.1, 0.1])
    probabilities = np.column_stack((1 - scores, scores))
    kwargs = dict(
        hop_seconds=5,
        thresholds=[0.5],
        operating_threshold=0.5,
        target_false_alert_minutes_per_hour=8,
    )
    result = slice_metrics(metadata, truth, probabilities, **kwargs).set_index("slice_value")
    regular = slice_metrics(
        metadata.reset_index(drop=True),
        truth,
        probabilities,
        group_ids=np.zeros(len(truth)),
        **kwargs,
    ).set_index("slice_value")
    pd.testing.assert_frame_equal(result, regular)
    assert result.loc["P", "operating_n_true_episodes"] == 2
    assert result.loc["P", "operating_n_pred_episodes"] == 1
    assert result.loc["P", "operating_stress_episode_recall"] == 0.5
    assert result.loc["Q", "operating_stress_episode_recall"] == 1
    assert result["n_samples"].sum() == len(truth)


def test_episode_metrics_reject_incomplete_trace_ownership():
    import pytest

    for groups in (np.array(["a"]), np.array(["a", None])):
        with pytest.raises(ValueError, match="group_ids"):
            episode_metrics(
                np.array([1, 1]),
                np.array([0.8, 0.8]),
                threshold=0.5,
                hop_seconds=5,
                group_ids=groups,
            )
