"""Compare frozen G5 fold-1 decisions with packet availability at each window deadline."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import runpy
import tempfile
from importlib.metadata import version
from zipfile import BadZipFile, ZipFile

import numpy as np


CHANNELS = {
    "BVP": (64, 1, "native"),
    "EDA": (4, 1, "uS"),
    "TEMP": (4, 1, "degC"),
    "ACC": (32, 3, "counts_1/64g"),
}
RECEIPT_FIELDS = [
    "channel",
    "device",
    "unit",
    "first_sample",
    "sample_count",
    "received_s",
    "payload_sha256",
]
ANCHORS = {"baseline", "update"}
ARMS = ("fixed8", "received")


def kit_reference():
    return json.loads((Path(__file__).parent / "configs" / "kit.json").read_text(encoding="utf-8"))


def frozen_scorer(kit):
    import joblib
    import pandas as pd

    ref = kit_reference()
    if kit.stat().st_size != ref["size_bytes"]:
        raise ValueError("unexpected kit size")
    data = kit.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("unexpected kit SHA-256")
    with ZipFile(BytesIO(data)) as outer:
        prefix = Path(ref["name"]).stem + "/"
        spec = json.loads(outer.read(prefix + "archives.json"))["06_final"]
        stage = outer.read(prefix + "archives/" + spec["file"])
    with ZipFile(BytesIO(stage)) as z:
        base = "G5_HealthSense/"
        ext = base + "dependencies/prior/inputs/External/"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "wrist_features.py"
            source.write_bytes(z.read(ext + "analysis/wrist_features.py"))
            features = runpy.run_path(str(source))
        model = joblib.load(BytesIO(z.read(ext + "models/fold_1.joblib")))
        cuts = pd.read_csv(
            z.open(base + "dependencies/prior/out/thresholds.csv"), float_precision="round_trip"
        )
        early = cuts.query(
            "train==9 and cal==3 and fold==1 and arm=='early_gC_base_joint_full_1_c'"
        ).base_cut.item()
        recent = joblib.load(BytesIO(z.read(base + "out/models/correction_rules.joblib")))[0][
            "cuts"
        ]["C"]

    def predict(parts):
        rep = features["encode"](parts)
        x = features["tabular"]([rep], model["mean"], model["std"])
        p = model["C"].predict_proba(x)[0].astype("f4").astype(float)
        return p, hashlib.sha256(rep.sequence.tobytes() + x.tobytes()).hexdigest()

    predict.cuts = {"early": early, "recent": recent, "recent_early_cut": early}
    return predict


def session_signals(path):
    try:
        with np.load(path, allow_pickle=False) as arch:
            if not set(CHANNELS).issubset(arch.files):
                return {}, "missing_channel"
            signals = {}
            for name, (_, dim, _) in CHANNELS.items():
                a = arch[name]
                if a.ndim == 1:
                    a = a[:, None]
                if a.ndim != 2 or a.shape[1] != dim or a.dtype.kind not in "fiu":
                    return {}, "invalid_signal"
                signals[name] = np.ascontiguousarray(a, dtype="<f4")
    except FileNotFoundError:
        return {}, "missing_file"
    except (OSError, TypeError, ValueError, BadZipFile, EOFError):
        return {}, "invalid_signal"
    return signals, None


def receipt_times(path, device, signals):
    times = {ch: np.full(len(a), np.inf) for ch, a in signals.items()}
    rejected = 0
    if not device:
        return times, "missing_device_id", rejected
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not set(RECEIPT_FIELDS) <= set(reader.fieldnames or []):
                return times, "invalid_receipt_schema", rejected
            for row in reader:
                try:
                    ch = row["channel"]
                    hz, _, unit = CHANNELS[ch]
                    first, count = int(row["first_sample"]), int(row["sample_count"])
                    end = first + count
                    stamp = float(row["received_s"])
                    if (
                        row["device"] != device
                        or row["unit"] != unit
                        or first < 0
                        or count <= 0
                        or end > len(signals[ch])
                        or not math.isfinite(stamp)
                        or stamp < (end - 1) / hz
                    ):
                        raise ValueError
                    payload = signals[ch][first:end]
                    if hashlib.sha256(payload.tobytes()).hexdigest() != row["payload_sha256"]:
                        raise ValueError
                except (KeyError, TypeError, ValueError):
                    rejected += 1
                    continue
                # Retransmission or overlapping packets never move a sample's first receipt later.
                selected = times[ch][first:end]
                np.minimum(selected, stamp, out=selected)
    except FileNotFoundError:
        return times, "missing_receipts", rejected
    except (OSError, csv.Error, UnicodeError):
        return times, "invalid_receipts", rejected
    return times, None, rejected


def feature_window(signals, times, start, cutoff):
    parts, masks = [], {}
    complete = True
    for ch, (hz, dim, _) in CHANNELS.items():
        i = round(start * hz)
        length = 22 * hz
        native = signals[ch][i : i + length]
        acquired = np.zeros(length, dtype=bool)
        acquired[: len(native)] = np.isfinite(native).all(axis=1)
        received = np.arange(length) < len(native)
        if times is None:
            # Nominal one-second packets share the session clock, including fractional block starts.
            nominal_receipts = (i + np.arange(length)) // hz + 1 + 8
            received &= nominal_receipts <= cutoff
        else:
            received[: len(native)] = times[ch][i : i + len(native)] <= cutoff
        valid = acquired & received
        complete &= bool(valid.all())
        # Mirror encode's interpolation operands (even a zero weight can propagate NaN).
        grid = np.linspace(0, 30 * hz - 1, 60)
        left = np.minimum(grid, length - 1).astype(int)
        right = np.minimum(left + 1, length - 1)
        ok = valid[left] & valid[right]
        held = grid > length - 1
        observed = (grid == left) & ~held
        masks[ch] = {
            "acquired_finite": int(acquired.sum()),
            "acquired_mask_sha256": hashlib.sha256(np.packbits(acquired).tobytes()).hexdigest(),
            "received_by_cutoff": int(received.sum()),
            "receipt_mask_sha256": hashlib.sha256(np.packbits(received).tobytes()).hexdigest(),
            "available_native": int(valid.sum()),
            "expected_native": length,
            "native_mask_sha256": hashlib.sha256(np.packbits(valid).tobytes()).hexdigest(),
            "observed": int((ok & observed).sum()),
            "held": int((ok & held).sum()),
            "interpolated": int((ok & ~held & ~observed).sum()),
            "missing": int((~ok).sum()),
        }
        parts.append(native)
    return (parts if complete else None), masks


def confirmed_label(block):
    role = block["role"]
    if role in ANCHORS:
        return None, None
    if role == "high_arousal":
        return None, "unconfirmed_high_arousal"
    try:
        amusement = float(block["self_amusement"])
        field = "self_stress" if role == "stress" else "self_neutrality"
        other = float(block[field])
    except (KeyError, TypeError, ValueError):
        return None, "missing_rating"
    if role == "amusement" and 6 <= amusement <= 8 and 0 <= other <= 2:
        return 1, None
    if role in ("neutral", "stress") and 0 <= amusement <= 2 and 6 <= other <= 8:
        return (2 if role == "stress" else 0), None
    return None, "ambiguous_rating"


def plan(blocks, direct=False):
    slots = []
    block_states = Counter()
    intervals = []
    valid = True
    roles = ANCHORS | {"amusement", "neutral"}
    if direct:
        roles |= {"high_arousal", "stress"}
    for block in blocks:
        role = block["role"]
        try:
            lo, hi = float(block["start_s"]), float(block["stop_s"])
            if (
                role not in roles
                or not math.isfinite(lo)
                or not math.isfinite(hi)
                or not 0 <= lo < hi
                or lo * 4 != round(lo * 4)
            ):
                raise ValueError
        except (ValueError, TypeError):
            valid = False
            block_states["unschedulable"] += 1
            continue
        intervals.append((lo, hi, role))
        n = min(3 if role in ANCHORS else 2, int((hi - lo) // 30))
        disposition = block.get("disposition") or "scheduled"
        reason = None if disposition == "scheduled" else disposition
        if reason not in (
            None,
            "aborted",
            "timed_out",
            "withdrawn",
            "deferred",
            "rejected",
            "incomplete",
        ):
            reason = "invalid_disposition"
        if role not in ANCHORS and not (block.get("stimulus") or "").strip():
            reason = reason or "missing_stimulus"
        _, label_reason = confirmed_label(block)
        block_states[reason or label_reason or ("scheduled" if n else "no_full_window")] += 1
        for j in range(n):
            slots.append((lo + 30 * j, role, reason))
    intervals.sort()
    refs = [i for i in intervals if i[2] in ANCHORS]
    tests = [i for i in intervals if i[2] not in ANCHORS]
    ordered = (
        len(refs) == 2
        and [i[2] for i in refs] == ["baseline", "update"]
        and all(hi - lo >= 90 for lo, hi, _ in refs)
        and tests
        and tests[0][0] >= refs[-1][1]
        and all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:]))
    )
    return (
        sorted(slots, key=lambda s: s[0]),
        None if valid and ordered else "invalid_enrollment",
        dict(block_states),
    )


def score_session(subject, session, slots, arm, signals, times, error, predictor):
    rows = []
    refs = {"baseline": [], "update": []}
    for start, role, excluded in slots:
        cutoff = start + 30
        row = {"subject": subject, "session": session, "arm": arm, "role": role, "cutoff_s": cutoff}
        rows.append(row)
        reason = excluded or error
        if reason:
            row["status"] = reason
            continue
        parts, row["masks"] = feature_window(signals, times, start, cutoff)
        if parts is None:
            row["status"] = "unavailable_at_cutoff"
            continue
        if role not in ANCHORS and not all(len(v) == 3 for v in refs.values()):
            row["status"] = "incomplete_enrollment"
            continue
        probs, row["feature_sha256"] = predictor(parts)
        odds = float(np.log(probs[2]) - np.log(probs[0]))
        row["probabilities"] = probs.tolist()
        if role in ANCHORS:
            refs[role].append(odds)
            row["status"] = "anchor_used"
            continue
        early, recent = float(np.median(refs["baseline"])), float(np.median(refs["update"]))
        row["references"] = {"early": early, "recent": recent}
        row["scores"] = {
            "early": odds - early,
            "recent": odds - recent,
            "recent_early_cut": odds - recent,
        }
        row["flags"] = {
            k: bool(np.argmax(probs) != 1 and score > predictor.cuts[k])
            for k, score in row["scores"].items()
        }
        row["status"] = "scored"
    return rows


def evaluate(manifest, rawdir, predictor, receipt_kind):
    groups = {}
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "subject",
            "session",
            "role",
            "start_s",
            "stop_s",
            "stimulus",
            "self_amusement",
            "self_neutrality",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("missing block manifest columns")
        for block in reader:
            key = (block["subject"], block["session"])
            groups.setdefault(key, []).append(block)
    if any(not sub or not sess for sub, sess in groups):
        raise ValueError("manifest has a missing subject/session key")
    names = Counter("_".join(key) for key in groups)
    windows, sessions, inputs = [], [], []
    for (sub, sess), blocks in groups.items():
        slots, error, block_states = plan(blocks)
        name = sub + "_" + sess
        devices = {b.get("device", "") for b in blocks}
        if names[name] != 1 or not all(
            s and all(c.isalnum() or c in "-_" for c in s) for s in (sub, sess)
        ):
            error = "invalid_session_id"
        signals, signal_error = ({}, error) if error else session_signals(rawdir / (name + ".npz"))
        times, receipt_error, rejected = {}, signal_error, 0
        if signal_error is None:
            device = next(iter(devices)) if len(devices) == 1 else None
            times, receipt_error, rejected = receipt_times(
                rawdir / (name + ".receipts.csv"), device, signals
            )
        inputs.append(
            {
                "subject": sub,
                "session": sess,
                "devices": sorted(d for d in devices if d),
                "canonical_channel_sha256": {
                    ch: hashlib.sha256(memoryview(a)).hexdigest() for ch, a in signals.items()
                },
                "first_receipt_array_sha256": {
                    ch: hashlib.sha256(a.astype("<f8", copy=False).tobytes()).hexdigest()
                    for ch, a in times.items()
                },
            }
        )
        for arm in ARMS:
            problem = signal_error if arm == "fixed8" else receipt_error
            rows = score_session(
                sub,
                sess,
                slots,
                arm,
                signals,
                None if arm == "fixed8" else times,
                problem,
                predictor,
            )
            windows.extend(rows)
            tests = [r for r in rows if r["role"] not in ANCHORS]
            count = sum(r["status"] == "scored" for r in tests)
            if not tests:
                state = problem or "no_planned_test_window"
            elif count == len(tests):
                state = "scored"
            elif count:
                state = "partially_scored"
            else:
                state = problem or "no_scored_window"
            sessions.append(
                {
                    "subject": sub,
                    "session": sess,
                    "arm": arm,
                    "status": state,
                    "registered_blocks": len(blocks),
                    "block_status": block_states,
                    "rejected_receipt_rows": rejected if arm == "received" else 0,
                }
            )
    summary = {}
    for arm in ARMS:
        s = [r for r in sessions if r["arm"] == arm]
        tests = [r for r in windows if r["arm"] == arm and r["role"] not in ANCHORS]
        anchors = [r for r in windows if r["arm"] == arm and r["role"] in ANCHORS]
        people = {}
        for row in s:
            people.setdefault(row["subject"], []).append(row["status"])
        person_status = Counter()
        for states in people.values():
            if all(st == "scored" for st in states):
                person_status["fully_scored"] += 1
            elif any(st in ("scored", "partially_scored") for st in states):
                person_status["partially_scored"] += 1
            else:
                person_status["unscored"] += 1
        summary[arm] = {
            "participants": len({r["subject"] for r in s}),
            "sessions": len(s),
            "participant_status": dict(person_status),
            "session_status": dict(Counter(r["status"] for r in s)),
            "planned_test_windows": len(tests),
            "test_status": dict(Counter(r["status"] for r in tests)),
            "planned_anchor_windows": len(anchors),
            "anchor_status": dict(Counter(r["status"] for r in anchors)),
        }
    pairs = Counter()
    comparable = Counter()
    differences = Counter()
    for fixed, received in zip(
        (w for w in windows if w["arm"] == "fixed8"),
        (w for w in windows if w["arm"] == "received"),
        strict=True,
    ):
        for field in ("masks", "feature_sha256", "references", "probabilities", "flags"):
            if field in fixed and field in received:
                comparable[field] += 1
                differences[field] += int(fixed[field] != received[field])
        if fixed["role"] in ANCHORS:
            continue
        if fixed["status"] == received["status"] == "scored":
            category = (
                "both_scored_equal_flags"
                if fixed["flags"] == received["flags"]
                else "both_scored_changed_flags"
            )
        else:
            category = fixed["status"] + " -> " + received["status"]
        pairs[category] += 1
    return {
        "receipt_kind": receipt_kind,
        "summary": summary,
        "test_window_pairs": dict(pairs),
        "paired_field_counts": dict(comparable),
        "paired_field_changes": dict(differences),
        "inputs": inputs,
        "sessions": sessions,
        "windows": windows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("rawdir", type=Path)
    parser.add_argument("output", type=Path, help="new local JSON file")
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--receipt-kind", choices=["measured", "synthetic"], required=True)
    args = parser.parse_args()
    result = evaluate(args.manifest, args.rawdir, frozen_scorer(args.kit), args.receipt_kind)
    result["provenance"] = {
        "kit_sha256": kit_reference()["sha256"],
        "model": "06_final fold 1 C",
        "seed": None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "packages": {
            pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "joblib")
        },
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "input_dir": str(args.rawdir.resolve()),
        "manifest": str(args.manifest.resolve()),
        "kit": str(args.kit.resolve()),
        "output": str(args.output.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    # Exclusive creation preserves previous runs. Prepare the complete payload before opening.
    output = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with args.output.open("x", encoding="utf-8") as f:
        f.write(output)
    print(
        json.dumps(
            {
                "receipt_kind": args.receipt_kind,
                "summary": result["summary"],
                "test_window_pairs": result["test_window_pairs"],
            }
        )
    )
    return 0 if result["summary"]["received"]["test_status"].get("scored") else 2


if __name__ == "__main__":
    raise SystemExit(main())
