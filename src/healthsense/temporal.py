"""Stable trace grouping shared by temporal correction and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


TRACE_FIELDS = ("dataset_id", "subject_id", "session_id", "sensor_config")


def _validate_groups(group_ids: np.ndarray, n: int) -> None:
    if group_ids.shape != (n,) or pd.isna(group_ids).any():
        raise ValueError("group_ids must have shape [N] and contain no missing values")


def trace_ids(metadata: pd.DataFrame, group_ids: np.ndarray | None = None) -> np.ndarray:
    """Identify traces by separate fields, even when IDs contain delimiters."""
    if not {"subject_id", "session_id"}.issubset(metadata):
        raise ValueError("trace metadata requires subject_id and session_id")
    keys = metadata[[name for name in TRACE_FIELDS if name in metadata]]
    if keys.isna().any().any():
        raise ValueError("trace identifiers must not be missing")
    if group_ids is not None:
        # Additional boundaries can subdivide a session, never merge two sessions.
        groups = np.asarray(group_ids)
        _validate_groups(groups, len(metadata))
        keys = keys.assign(subgroup=groups)
    return pd.MultiIndex.from_frame(keys).factorize(sort=False)[0]


def ordered_trace_indices(groups: np.ndarray, ordering: np.ndarray) -> list[np.ndarray]:
    """Group normalized trace IDs in first-seen order and sort times stably."""
    groups = np.asarray(groups)
    _validate_groups(groups, len(ordering))
    return [
        positions[np.argsort(ordering[positions], kind="stable")]
        for positions in pd.Series(groups).groupby(groups, sort=False).indices.values()
    ]
