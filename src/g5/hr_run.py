import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import heart as h
from .assets import final_stage, publisher_sessions, read_csv
from .protocol import clean, decision, mean, paired, target, unique, verify_model_code


def data(cfg, inputs):
    if cfg["adapter"] == "json":
        obj = json.loads(Path(inputs["registry"]).read_text())
        records, boundaries = (
            h.join_controls(obj["pulse"], obj["controls"]) if "pulse" in obj else (obj["rows"], [])
        )
        if "schedule" in obj:
            lookup = unique(records, ("person", "session", "end"))
            unique(obj["schedule"], ("person", "session", "end"))
            records = [
                lookup.pop(
                    (r["person"], r["session"], r["end"]),
                    {**r, "estimates": [], "single12": None, "y": r.get("y")},
                )
                for r in obj["schedule"]
            ]
            if lookup:
                raise ValueError("HR observations outside schedule")
        return records, boundaries
    if cfg["adapter"] == "archived_hr":
        pulse = []
        controls = []
        with final_stage(inputs["kit"], include=lambda n: n.startswith("out/hr_")) as root:
            for dest, pattern in ((pulse, "hr_S*.csv.gz"), (controls, "hr_control_S*.csv.gz")):
                for p in sorted((root / "out").glob(pattern)):
                    for r in read_csv(p):
                        dest.append({**r, "target_end_s": float(r["target_end_s"])})
        rows, boundaries = h.join_controls(pulse, controls)
        index = unique(rows, ("person", "session", "end"))
        scheduled = []
        # The original scheduler uses array lengths, before any ECG validity mask or score join.
        for person, obj in publisher_sessions(inputs["public_zip"]):
            samples = len(obj["signal"]["wrist"]["BVP"])
            stop = min(len(obj["label"]), (samples // 64 - 12) // 2 + 1)
            for k in range(2, stop):
                end = float(2 * k + 8)
                row = index.pop(
                    (person, "1", end),
                    dict(
                        person=person,
                        session="1",
                        end=end,
                        y=None,
                        estimates=[],
                        single12=None,
                        disposition="unavailable_registered_target",
                    ),
                )
                if h.current_bpm(row) is None:
                    # Publish the native 8 s estimate without extending the archived joint MAE registry.
                    bvp = obj["signal"]["wrist"]["BVP"]
                    peaks, _ = h.peaks(bvp[int((end - 8) * 64) : int(end * 64)])
                    row["single8"] = peaks[0]["bpm"] if peaks else None
                    row["single8_source"] = "publisher BVP"
                scheduled.append(row)
        if index:
            raise ValueError("archive target outside independent publisher schedule")
        if {r["person"] for r in scheduled} != {"S" + str(n) for n in range(1, 16)}:
            raise ValueError("publisher HR roster incomplete")
        return scheduled, boundaries
    rows = []
    for person, obj in publisher_sessions(inputs["public_zip"]):
        wrist = obj["signal"]["wrist"]
        bvp = wrist["BVP"]
        acc = wrist.get("ACC")
        is_wesad = cfg["task"] == "hr-transfer"
        for r in h.raw_rows(person, "1", bvp, acc, range(8, len(bvp) // 64 + 1, 2)):
            t = int(r["end"])
            if is_wesad:
                ecg = obj["signal"].get("chest", {}).get("ECG")
                y = h.ecg_reference(ecg[(t - 8) * 700 : t * 700]) if ecg is not None else None
            else:
                labels = np.asarray(obj["label"]).ravel()
                ix = (t - 8) // 2
                y = (
                    float(labels[ix])
                    if ix < len(labels) and np.isfinite(labels[ix]) and labels[ix] > 0
                    else None
                )
            r["y"] = y
            rows.append(r)
    return rows, []


def predictions(model, rows):
    state = {}
    for r in sorted(rows, key=lambda x: (x["person"], x["session"], x["end"])):
        k = (r["person"], r["session"])
        last, prev, tracks = state.get(k, (None, None, {}))
        if last is None or r["end"] - last != 2:
            prev = None
            tracks = {}
        out, detail = h.predict(model, r, prev)
        for arm in ("top3_fixed", "top3_bvp", "top3_acc"):
            if arm in out and arm in tracks:
                ps = r["candidates"]
                if arm == "top3_fixed":
                    scores = [p["power"] - 0.25 * abs(p["bpm"] - tracks[arm]) / 20 for p in ps]
                else:
                    b = model["selectors"][arm]
                    scores = [np.dot(h.peak_features(p, tracks[arm])[: len(b)], b) for p in ps]
                out[arm] = ps[int(np.argmax(scores))]["bpm"]
                detail[arm + "_scores"] = scores
        state[k] = (
            r["end"],
            out.get("single8"),
            {a: out[a] for a in ("top3_fixed", "top3_bvp", "top3_acc") if a in out},
        )
        yield r, out, detail


def select(train, seed):
    # Tune one low-dimensional regularization choice by inner held-person MAE.
    scores = {}
    held = defaultdict(list)
    for row in train:
        held[row["person"]].append(row)
    people = sorted(held)
    if len(people) < 2:
        raise ValueError("inner selection needs two training people")
    errors_by_penalty = {p: defaultdict(list) for p in (0.1, 1)}
    for person in people:
        complement = [r for r in train if r["person"] != person]
        for penalty, errors in errors_by_penalty.items():
            m = h.fit(complement, True, seed, penalty)
            own = defaultdict(dict)
            for r, out, _ in predictions(m, held[person]):
                if r["y"] is not None and out:
                    for arm in h.SELECTABLE:
                        if out.get(arm) is not None:
                            own[arm][r["session"], r["end"]] = abs(out[arm] - r["y"])
            support = own["past_mean_bias"].keys()
            for a, v in own.items():
                if support and support <= v.keys():
                    errors[a].append(mean(v[k] for k in support))
    for penalty, errors in errors_by_penalty.items():
        scores.update({(p, penalty): mean(e) for p, e in errors.items() if len(e) == len(people)})
    if not scores:
        raise ValueError("no common inner held-person support")
    return min(scores, key=lambda k: (scores[k], k[0] != "past_mean_bias", k)), scores


def matched_coverage(details, level=0.8):
    """Retrospective interpolation on the held-person width/coverage frontier; never an issue rule."""
    result = []
    known = [d for d in details if "lo" in d and d.get("y") is not None]
    if not known:
        return result
    w = h.weights([d["person"] for d in known])
    labels = np.asarray([d["y"] for d in known])
    for name in ("symmetric_20", "translated_20", "fraction_20", "adaptive", "shrunk"):
        if not all(name in d for d in known):
            continue
        bounds = np.asarray([d[name] for d in known])
        mid = bounds.mean(1)
        half = (bounds[:, 1] - bounds[:, 0]) / 2
        distance = np.abs(labels - mid)
        # Dilate or shrink about each fixed center, with a 1 bpm scale for zero-width bands.
        scale = np.maximum(half, 1.0)
        need = distance / scale
        order = np.argsort(need)
        mass = np.cumsum(w[order])
        j = min(len(order) - 1, np.searchsorted(mass, level))
        top = need[order[j]]
        bottom = max((v for v in need if v < top), default=0.0)
        below = float(w[need < top].sum())
        at = float(w[need == top].sum())
        if top == 0:
            result.append(
                dict(
                    arm=name,
                    metric="held_equal_coverage_width",
                    value=0.0,
                    target=level,
                    achieved=float(w[need == 0].sum()),
                    mode="zero-width ties",
                )
            )
            continue
        mix = np.clip((level - below) / at, 0, 1)
        result.append(
            dict(
                arm=name,
                metric="held_equal_coverage_width",
                value=float(2 * (w @ scale) * ((1 - mix) * bottom + mix * top)),
                target=level,
                achieved=float(below + mix * at),
                boundary_mix=float(mix),
                mode="retrospective interpolated frontier",
            )
        )
    return result


def interval_summary(details):
    records = []
    for d in details:
        y = d.get("y")
        if y is None or "lo" not in d:
            continue
        for k, v in d.items():
            if k.split("_")[0] not in h.BANDS or not isinstance(v, (tuple, list)):
                continue
            lo, hi = v
            records.append(
                dict(
                    person=d["person"],
                    session=d["session"],
                    end=d["end"],
                    band=k,
                    width=hi - lo,
                    covered=int(lo <= y <= hi),
                    lower_miss=max(lo - y, 0),
                    upper_miss=max(y - hi, 0),
                )
            )
        if "adaptive" in d:
            lo, hi = d["adaptive"]
            width = (hi - lo) - (d["hi"] - d["lo"])
            for name, delta in (
                ("symmetric_equal_width", 0),
                ("translated_equal_width", width / 4),
            ):
                lower = d["lo"] - width / 2 + delta
                upper = d["hi"] + width / 2 + delta
                records.append(
                    dict(
                        person=d["person"],
                        session=d["session"],
                        end=d["end"],
                        band=name,
                        width=upper - lower,
                        covered=int(lower <= y <= upper),
                        lower_miss=max(lower - y, 0),
                        upper_miss=max(y - upper, 0),
                    )
                )
    return records


def model_identity(winner, model):
    content = json.dumps(
        clean([winner, model]), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(content.encode()).hexdigest()


def development_disposition(evidence):
    if evidence["delta"] is None:
        return "inconclusive"
    if evidence["delta"] >= 0:
        return "retain baseline"
    stable = evidence["leave_one_out"]
    supported = (
        len(stable) >= 2
        and all(v is not None and v < 0 for v in stable.values())
        and evidence["matched"] >= len(stable)
        and evidence["matched"] == evidence["candidate_scored"] == evidence["baseline_scored"]
        and evidence["rapid_delta"] is not None
        and evidence["rapid_delta"] <= 0
    )
    return "advance" if supported else "inconclusive"


def transfer_lock(inputs):
    lock = json.loads(Path(inputs["lock"]).read_text())
    if lock.get("schema") != "g5-hr-v1" or lock.get("dataset") != "PPG-DaLiA":
        raise ValueError("unexpected HR lock")
    verify_model_code(lock, ["g5/heart.py", "g5/hr_run.py", "g5/protocol.py"])
    if (
        lock.get("fft") != [64, 8, 2048, 0.7, 3.3]
        or lock.get("units") != "bpm; ACC counts/64g"
        or lock.get("gap_reset_s") != 2
        or lock.get("warmup_s") != 12
        or lock.get("winner") not in h.SELECTABLE
    ):
        raise ValueError("unsupported HR lock signal or selection contract")
    evidence = lock.get("development", {})
    if (
        evidence.get("disposition") != "advance"
        or evidence.get("winner") != lock["winner"]
        or evidence.get("model_sha256") != model_identity(lock["winner"], lock["model"])
        or evidence.get("candidate", {}).get("arm") != lock["winner"]
        or evidence.get("nested", {}).get("arm") != "inner_selected"
        or not evidence.get("person_groups")
        or not evidence.get("people")
        or not set(lock["model"]["train_ids"]) <= set(evidence["people"])
        or any(development_disposition(evidence[k]) != "advance" for k in ("nested", "candidate"))
    ):
        raise ValueError("HR transfer requires development advance evidence for the locked model")
    return lock


def run(cfg, inputs):
    transfer = cfg["task"] == "hr-transfer"
    lock = transfer_lock(inputs) if transfer else None
    rows, boundary = data(cfg, inputs)
    if transfer:
        external = {cfg.get("person_groups", {}).get(r["person"], r["person"]) for r in rows}
        if external.intersection(lock["development"]["person_groups"]):
            raise ValueError("development and external participant identifiers overlap")
    unique(rows, ("person", "session", "end"))
    by_session = defaultdict(list)
    for r in rows:
        by_session[r["person"], r["session"]].append(r)
    # Each adapter supplies its scheduled grid, including unavailable boundary/reference rows.
    for (p, s), rr in by_session.items():
        lookup = {r["end"]: r for r in rr}
        last = None
        previous = None
        for t in sorted(lookup):
            r = lookup[t]
            r.setdefault("estimates", [])
            if r.get("y") is not None and not np.isfinite(r["y"]):
                r["y"] = None
            r.pop("previous", None)
            if last is not None and t - last == 2 and previous is not None:
                r["previous"] = previous
            previous = h.current_bpm(r)
            last = t
            before = lookup.get(t - 4, {}).get("y")
            r["trend"] = (
                "unknown"
                if before is None or r.get("y") is None
                else "rising"
                if r["y"] > before
                else "falling"
                if r["y"] < before
                else "stable"
            )
            if "rapid" not in r:
                r["rapid"] = (
                    None if before is None or r.get("y") is None else abs(before - r["y"]) >= 5
                )
    people = sorted({r["person"] for r in rows})
    rich = cfg["task"] != "hr-bias"
    ds = cfg["dataset"]
    decisions = []
    details = []
    splits = []
    offsets = []
    checks = []
    arm_names = list(h.BASE)
    if transfer:
        arm_names = ["single8", "past_mean", "past_mean_bias"]
    elif rich:
        arm_names.extend([*h.EXTRA, "inner_selected"])
    else:
        arm_names.extend(("future2", "future4"))
    for fold, person in enumerate(people, 1):
        train = [r for r in rows if r["person"] != person]
        if transfer:
            model = lock["model"]
            winner = lock["winner"]
        else:
            (winner, penalty), inner = (
                select(train, cfg["seed"]) if rich else (("past_mean_bias", 1), {})
            )
            model = h.fit(train, rich, cfg["seed"], penalty)
        offsets.append(
            dict(
                fold=fold,
                held=person,
                fit_ids=model["train_ids"],
                offset=model["bias"],
                winner=winner,
            )
        )
        for p, s in by_session:
            if transfer and p != person:
                continue
            splits.append(
                dict(
                    dataset=ds,
                    fold=fold,
                    person=p,
                    session=s,
                    role="transfer" if transfer else "test" if p == person else "train",
                )
            )
        for r, out, d in predictions(model, [r for r in rows if r["person"] == person]):
            t = r["end"]
            y = r.get("y")
            row = target(
                ds,
                person,
                r["session"],
                t,
                t - 12,
                fold=fold,
                label=y,
                label_source="ECG evaluation",
                clock=cfg["clock"],
                reference_source="wrist",
                unit="bpm",
                rates="BVP 64 Hz / ACC 32 Hz",
                source=cfg["adapter"],
                block="scheduled",
                device="wrist",
            )
            if not rich and len(r.get("future", [])) == 2 and len(r["estimates"]) == 3:
                _, b, c = r["estimates"]
                f, g = r["future"]
                for arm, values in (("future2", [b, c, f]), ("future4", [c, f, g])):
                    if all(v is not None and np.isfinite(v) for v in values):
                        out[arm] = sum(values) / 3
            if transfer:
                out["locked_winner"] = out.get(winner)
            elif rich:
                out["inner_selected"] = out.get(winner)
            for arm in arm_names + (["locked_winner"] if transfer else []):
                delay = {"future2": 2, "future4": 4}.get(arm, 0)
                v = out.get(arm)
                source_arm = winner if arm in ("locked_winner", "inner_selected") else arm
                prefix_start = (
                    t
                    - (
                        8
                        if source_arm in ("single8", "top1", "top3_fixed", "top3_bvp", "top3_acc")
                        else 12
                    )
                    + delay
                )
                decisions.append(
                    decision(
                        row,
                        arm,
                        v,
                        reason=""
                        if v is not None
                        else {
                            "single8": "missing_8s_estimate",
                            "single12": "missing_12s_estimate",
                            "top1": "missing_peak",
                            "top3_fixed": "missing_peak",
                            "top3_bvp": "missing_peak_or_selector",
                            "top3_acc": "missing_peak_acc_or_selector",
                            "future2": "missing_delayed_support",
                            "future4": "missing_delayed_support",
                        }.get(source_arm, "missing_three_estimates_or_features"),
                        issue=t + delay if v is not None else None,
                        source=r.get("single8_source", cfg["adapter"])
                        if source_arm == "single8"
                        else cfg["adapter"],
                        acquisition_start=prefix_start,
                        acquisition_end=t + delay,
                        clock="delayed_diagnostic" if delay else cfg["clock"],
                        rapid=r.get("rapid"),
                        motion=r.get("motion"),
                        trend=r.get("trend"),
                        gap=not bool(r.get("estimates")),
                        recovery_eligible=d.get("recovery_eligible"),
                        reference_review="blinded QC review needed"
                        if y is None and transfer
                        else None,
                    )
                )
            joint = out.get("past_mean") is not None and out.get("single12") is not None
            if not joint:
                boundary.append(
                    dict(person=person, session=r["session"], end=t, reason="missing_joint_support")
                )
            if joint and "lo" in d and y is not None:
                d.update(
                    lower_error=max(d["lo"] - y, 0),
                    upper_error=max(y - d["hi"], 0),
                    selected=out.get("top3_acc"),
                )
                if rich:
                    nearest = min(
                        (abs(p["bpm"] - y) for p in d.get("candidates", [])), default=None
                    )
                    d.update(
                        nearest_error=nearest,
                        candidate_present=nearest is not None and nearest <= 5,
                        selection_failure=nearest is not None
                        and nearest <= 5
                        and abs(out.get("top3_acc", np.inf) - y) > 5,
                    )
            details.append(
                dict(
                    person=person,
                    session=r["session"],
                    end=t,
                    y=y,
                    rapid=r.get("rapid"),
                    joint=joint,
                    motion=r.get("motion"),
                    **d,
                )
            )
    if transfer:
        arm_names.append("locked_winner")
    references = {
        (r["person"], r["session"], r["target"]): abs(r["output"] - r["label"])
        for r in decisions
        if r["arm"] == "past_mean_bias" and r["output"] is not None and r["label"] is not None
    }
    matched = defaultdict(lambda: defaultdict(list))
    errors = defaultdict(lambda: defaultdict(list))
    joint_keys = {(r["person"], r["session"], r["end"]) for r in details if r["joint"]}
    issued = Counter(r["arm"] for r in decisions if r["output"] is not None)
    for r in decisions:
        if (
            not rich
            and r["arm"] in h.BASE
            and (r["person"], r["session"], r["target"]) not in joint_keys
        ):
            continue
        if r["output"] is None or r["label"] is None:
            continue
        slices = [
            "all",
            "rapid" if r["rapid"] else "other",
            r["trend"] or "unknown_trend",
            "HR_below_60"
            if r["label"] < 60
            else "HR_above_100"
            if r["label"] > 100
            else "HR_60_100",
        ]
        if r["motion"] is not None:
            slices.append("high_motion" if r["motion"] >= 4 else "low_motion")
        if r["recovery_eligible"] is not None:
            slices.append("recovery" if r["recovery_eligible"] else "fallback")
        for sl in slices:
            err = abs(r["output"] - r["label"])
            errors[r["arm"], sl][r["person"]].append(err)
            baseline = references.get((r["person"], r["session"], r["target"]))
            if baseline is not None:
                matched[r["arm"], sl][r["person"]].append(err - baseline)
    summary = []
    for (arm, sl), groups in errors.items():
        effects = {p: mean(v) for p, v in matched[arm, sl].items()}
        summary.append(
            dict(
                arm=arm,
                slice=sl,
                metric="MAE",
                value=mean([mean(v) for v in groups.values()]),
                pooled=mean([x for v in groups.values() for x in v]),
                issued=sum(map(len, groups.values())),
                matched=sum(len(v) for v in matched[arm, sl].values()),
                paired_candidate_minus_bias=paired(
                    effects, cfg["draws"], cfg["seed"], lower_is_better=True
                ),
            )
        )
    common = [d for d in details if "lower_error" in d]
    direction = Counter(
        "below" if d["lower_error"] else "above" if d["upper_error"] else "inside" for d in common
    )
    if cfg.get("historical"):
        observed = {r["arm"]: r["value"] for r in summary if r["slice"] == "all"}
        checks = [
            k
            for k, ok in dict(
                common=len(common) == 64622,
                rapid=sum(bool(d["rapid"]) for d in common) == 8885,
                rapid_above=sum(bool(d["rapid"]) and d["upper_error"] > 0 for d in common) == 4561,
                delayed=sum(len(g) for g in errors.get(("future4", "all"), {}).values()) == 64637,
                unmatched=sum(r["reason"] == "missing_joint_support" for r in boundary) == 15,
                directions=[direction[k] for k in ("below", "inside", "above")]
                == [7942, 26974, 29706],
                mean=abs(observed.get("past_mean", 0) - 16.275) <= 0.001,
                bias=abs(observed.get("past_mean_bias", 0) - 15.519) <= 0.001,
            ).items()
            if not ok
        ]
    result = dict(
        arms=[
            dict(
                arm=a,
                comparator="past_mean_bias",
                channels="wrist BVP; optional ACC",
                reference="ECG scoring only",
                rule=a,
                deadline=a if a.startswith("future") else "target end",
            )
            for a in arm_names
        ],
        splits=splits,
        decisions=decisions,
        summary=summary,
        details=dict(
            peaks=details, bands=interval_summary(details), offsets=offsets, boundary=boundary
        ),
        verification=dict(
            failures=checks,
            target_keys=len(rows),
            joint=len(common),
            rapid_joint=sum(bool(d["rapid"]) for d in common),
            delayed_scored={
                a: sum(map(len, errors[a, "all"].values()))
                for a in ("future2", "future4")
                if a in arm_names
            },
            direction_counts=dict(direction),
            unique_keys=True,
        ),
        disposition="inconclusive" if checks else "retain baseline",
        rationale="Held-person common-support comparison; inspect rapid slice, influence and coverage before transfer.",
    )
    summary.extend(matched_coverage(details))
    for field in ("lower_error", "upper_error"):
        per = defaultdict(list)
        for r in common:
            per[r["person"]].append(r[field])
        summary.append(
            dict(
                arm="convex_lower_bound", metric=field, value=mean([mean(g) for g in per.values()])
            )
        )
    for name in {b["band"] for b in result["details"]["bands"]}:
        per = defaultdict(list)
        for b in result["details"]["bands"]:
            if b["band"] == name:
                per[b["person"]].append(b)
        summary.append(
            dict(
                arm=name,
                metric="held_person_band",
                value=mean([mean([v["covered"] for v in g]) for g in per.values()]),
                width=mean([mean([v["width"] for v in g]) for g in per.values()]),
                matched="training 80% coverage"
                if "coverage80" in name
                else "width or observed adaptive",
            )
        )
    maes = {(r["arm"], r["slice"]): r for r in summary if r["metric"] == "MAE"}
    for arm in arm_names:
        summary.append(
            dict(
                arm=arm,
                metric="own_coverage",
                value=issued[arm] / len(rows) if rows else None,
                issued=issued[arm],
                planned=len(rows),
            )
        )
        for sl in ("all", "rapid", "other"):
            if (arm, sl) in maes:
                effect = maes[arm, sl]["paired_candidate_minus_bias"]
                summary.append(
                    dict(
                        arm=arm,
                        slice=sl,
                        metric="person_outcomes_vs_bias",
                        **{k: effect[k] for k in ("n", "improved", "tied", "worse")},
                    )
                )
    if rich and not transfer:
        (winner, penalty), _ = select(rows, cfg["seed"])
        model = h.fit(rows, True, cfg["seed"], penalty)

        def assessment(arm):
            overall = maes.get((arm, "all"), {})
            paired_all = overall.get("paired_candidate_minus_bias", {})
            rapid = maes.get((arm, "rapid"), {})
            return dict(
                arm=arm,
                delta=paired_all.get("delta"),
                leave_one_out=paired_all.get("influence", {}),
                rapid_delta=rapid.get("paired_candidate_minus_bias", {}).get("delta"),
                matched=overall.get("matched", 0),
                candidate_scored=overall.get("issued", 0),
                baseline_scored=maes.get(("past_mean_bias", "all"), {}).get("issued", 0),
            )

        nested = assessment("inner_selected")
        candidate = assessment(winner)
        status = development_disposition(nested)
        if status == "advance":
            status = development_disposition(candidate)
        result["disposition"] = status
        development = dict(
            disposition=status,
            winner=winner,
            model_sha256=model_identity(winner, model),
            nested=nested,
            candidate=candidate,
            people=people,
            person_groups=[cfg.get("person_groups", {}).get(p, p) for p in people],
        )
        result["verification"]["development"] = development
        result["lock"] = dict(
            schema="g5-hr-v1",
            dataset=ds,
            winner=winner,
            model=model,
            development=development,
            units="bpm; ACC counts/64g",
            fft=[64, 8, 2048, 0.7, 3.3],
            gap_reset_s=2,
            warmup_s=12,
        )
    if transfer:
        effect = maes.get(("locked_winner", "all"))
        baseline = maes.get(("past_mean_bias", "all"))
        supported = (
            effect
            and baseline
            and effect["matched"] == effect["issued"] == baseline["issued"]
            and effect["paired_candidate_minus_bias"]["upper"] is not None
        )
        result["disposition"] = (
            "advance"
            if supported and effect["paired_candidate_minus_bias"]["upper"] < 0
            else "inconclusive"
        )
        result["verification"]["development"] = lock["development"]
        result["verification"]["participant_identity"] = (
            "dataset transfer; cross-dataset identity requires linkage"
        )
        result["details"]["reference_review"] = [
            dict(
                person=r["person"],
                session=r["session"],
                target=r["end"],
                source="chest_ECG_700Hz",
                reason="reference_QC_failed",
                review="blinded; locked wrist outputs withheld",
            )
            for r in rows
            if r.get("y") is None
        ]
    return result
