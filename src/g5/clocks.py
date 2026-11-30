"""Map native collector stamps to a common clock and keep observed display latency distinct."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from g5 import arrival_pilot as pilot


def map_receipts(raw, name, device, signals):
    path = raw / (name + ".receipts.csv")
    mapping = raw / (name + ".clock.json")
    info = dict(clock="declared_session_seconds", error_bound=0.0, issues={})
    if not mapping.exists():
        return (*pilot.receipt_times(path, device, signals), info)
    obj = json.loads(mapping.read_text())
    if not isinstance(obj, dict) or not isinstance(obj.get("issues", {}), dict):
        raise ValueError("invalid session clock schema")
    markers = np.asarray(obj["markers"], float)
    if (
        markers.ndim != 2
        or markers.shape[1] != 2
        or len(markers) < 1
        or not np.isfinite(markers).all()
    ):
        raise ValueError("invalid synchronization markers")
    if len(markers) > 1:
        if np.any(np.diff(markers, axis=0) <= 0):
            raise ValueError("nonmonotone clock markers")
        if len(markers) == 2:
            slope = (markers[1, 1] - markers[0, 1]) / (markers[1, 0] - markers[0, 0])
            offset = markers[0, 1] - slope * markers[0, 0]
        else:
            x = markers[:, 0] - markers[:, 0].mean()
            y = markers[:, 1] - markers[:, 1].mean()
            slope = np.dot(x, y) / np.dot(x, x)
            offset = markers[:, 1].mean() - slope * markers[:, 0].mean()
    else:
        slope, offset = 1.0, markers[0, 1] - markers[0, 0]
    error = float(obj["bound_s"])
    if not np.isfinite(error) or error < max(
        0, np.max(abs(markers[:, 0] * slope + offset - markers[:, 1])) - 1e-8
    ):
        raise ValueError("clock error bound does not cover markers")
    info.update(
        clock="collector monotonic to session",
        slope=slope,
        offset=offset,
        error_bound=error,
        drift_identified=len(markers) > 1,
        issues=obj.get("issues", {}),
    )
    if not path.exists():
        return (*pilot.receipt_times(path, device, signals), info)
    with tempfile.TemporaryDirectory() as tmp:
        converted = Path(tmp) / "receipts.csv"
        with path.open(encoding="utf-8-sig", newline="") as f, converted.open("w", newline="") as g:
            reader = csv.DictReader(f)
            writer = csv.DictWriter(g, fieldnames=reader.fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in reader:
                try:
                    r["received_s"] = float(r["received_s"]) * slope + offset
                except (ValueError, KeyError, TypeError):
                    pass
                writer.writerow(r)
        return (*pilot.receipt_times(converted, device, signals), info)
