"""Issued alert intervals on a full independently registered session clock."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assets import publisher_sessions
from .protocol import decision, mean, paired, target, validate_splits


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if not np.isfinite([a, b]).all() or b < a:
            raise ValueError("invalid interval")
        if a == b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def seconds(intervals):
    return sum(b - a for a, b in union(intervals))


def overlap(A, B):
    x = union(A)
    y = union(B)
    i = j = 0
    out = []
    while i < len(x) and j < len(y):
        a, b = x[i]
        c, d = y[j]
        if min(b, d) > max(a, c):
            out.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return out


def alerts(s, policy):
    hop = s["hop"]
    lo, hi = s["span"]
    prev = None
    on = False
    pos = neg = 0
    pieces = []
    notifications = []
    enter, release, threshold, lower = policy
    ordered = sorted(
        s["issues"], key=lambda r: r["issue"] if r.get("issue") is not None else r["target"]
    )
    for idx, r in enumerate(ordered):
        t = r.get("issue")
        if t is None or r.get("score") is None:
            on = False
            pos = neg = 0
            continue
        if t < r["target"] or not lo <= t <= hi:
            raise ValueError("issue outside session or before cutoff")
        if prev is not None and t <= prev:
            raise ValueError("ambiguous or duplicate issue")
        if prev is None or t - prev > hop + 1e-7:
            on = False
            pos = neg = 0
        prev = t
        positive = r["score"] >= threshold
        negative = r["score"] < lower
        pos = pos + 1 if positive else 0
        neg = neg + 1 if negative else 0
        if not on and pos >= enter:
            on = True
            notifications.append(t)
        if on and neg >= release:
            on = False
        if on:
            next_row = ordered[idx + 1] if idx + 1 < len(ordered) else None
            next_time = (
                (next_row["issue"] if next_row.get("issue") is not None else next_row["target"])
                if next_row
                else hi
            )
            pieces.append((t, min(t + hop, hi, next_time)))
    return union(pieces), notifications


def complement(span, known):
    lo, hi = span
    gaps = []
    for a, b in union(known):
        if a < lo or b > hi:
            raise ValueError("invalid task markers")
        if lo < a:
            gaps.append((lo, a))
        lo = b
    if lo < hi:
        gaps.append((lo, hi))
    return gaps


def burden(false_seconds, nonstress_seconds):
    return 60 * false_seconds / nonstress_seconds if nonstress_seconds else None


def metrics(session, predicted, notes):
    lo, hi = session["span"]
    G = union(session["stress"])
    N = union(session.get("nonstress", []))
    unknown = complement(session["span"], G + N)
    predicted = union(predicted)
    if (
        not np.isfinite([lo, hi]).all()
        or hi <= lo
        or overlap(G, N)
        or any(a < lo or b > hi for a, b in predicted)
    ):
        raise ValueError("invalid task markers")
    hits = seconds(overlap(G, predicted))
    gt = seconds(G)
    ad = seconds(predicted)
    non = seconds(N)
    false = seconds(overlap(N, predicted))
    episodes = []
    for a, b in G:
        times = overlap([(a, b)], predicted)
        delay = times[0][0] - a if times else b - a
        first_note = min((t for t in notes if a <= t < b), default=None)
        episodes.append(
            dict(
                start=a,
                stop=b,
                detected=bool(times),
                delay=delay,
                first_notification_delay=None if first_note is None else first_note - a,
                censored=not times,
                recall=seconds(times) / (b - a),
            )
        )
    return dict(
        recall=hits / gt if gt else None,
        precision=hits / (hits + false) if hits + false else None,
        alarm_seconds=ad,
        false_seconds=false,
        wear_seconds=hi - lo,
        stress_seconds=gt,
        unknown_seconds=seconds(unknown),
        unknown_alarm_seconds=seconds(overlap(unknown, predicted)),
        unknown_only_alerts=sum(any(c <= a and b <= d for c, d in unknown) for a, b in predicted),
        nonstress_seconds=non,
        false_minutes_per_hour=burden(false, non),
        notifications_per_hour=len(notes) * 3600 / (hi - lo),
        first_notification=notes[0] if notes else None,
        at_risk_seconds=hi - lo,
        alerts=predicted,
        notes=notes,
        episodes=episodes,
        unissued_targets=sum(r.get("score") is None for r in session["issues"]),
    )


def rearm(scores):
    active = True
    neg = 0
    notes = []
    for row in scores:
        if row.get("score") is None:
            continue
        if row["score"] > 0:
            if active:
                notes.append(row["issue"])
            active = False
            neg = 0
        else:
            neg += 1
            if neg >= 2:
                active = True
    return notes


def screens(episodes, false_seconds, non_seconds):
    s5 = [e for e in episodes if e["person"] == "S5"]
    detected = bool(s5) and all(e["detected"] for e in s5)
    timely = detected and all(
        e.get("first_notification_delay", e["delay"]) is not None
        and e.get("first_notification_delay", e["delay"]) <= 60
        for e in s5
    )
    rate = burden(false_seconds, non_seconds)
    return dict(
        s5_detected=detected,
        within_60=timely,
        false_minutes_per_nonstress_hour=rate,
        at_most_8=rate is not None and rate <= 8,
        pass_all=bool(timely and rate is not None and rate <= 8),
    )


def marker_sample_ranges(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def real_sessions(cfg, inputs):
    from .affect_run import archived

    timeline = {}
    for p, obj in publisher_sessions(inputs["public_zip"]):
        labels = np.asarray(obj["label"]).ravel()
        non_codes = [1, 3, 4] if cfg["include_meditation_as_nonstress"] else [1, 3]
        timeline[p] = (
            len(labels),
            marker_sample_ranges(labels == 2),
            marker_sample_ranges(np.isin(labels, non_codes)),
        )
    for fold in archived(cfg, inputs):
        people = defaultdict(list)
        for r in fold["rows"]:
            people[r["person"]].append(r)
        for p, rows in people.items():
            role = rows[0]["role"]
            if role == "train":
                continue
            samples, stress, nonstress = timeline[p]
            # Published cutoffs are on the raw chest clock. The aligned labels start
            # at the manifest's matched chest accelerometer sample, not raw time zero.
            origin = fold["chest_origin_samples"][p]
            end_sample = origin + samples
            issued = {}
            for r in rows:
                if r["phase"] == "test":
                    x = r["p"]
                    margin = float(x[1] - max(x[0], x[2]))
                    issued[r["end"]] = (
                        float(np.nextafter(0.0, -1.0))
                        if margin == 0 and np.argmax(x) != 1
                        else margin
                    )
            # Anchor/impure/unavailable times remain in the registered risk period.
            hop_samples = 30 * 700
            ends = range((origin // hop_samples + 1) * 30, end_sample // hop_samples * 30 + 1, 30)
            if not set(issued).issubset(ends):
                raise ValueError("WESAD issued cutoff outside the annotated chest-clock grid")
            yield dict(
                person=p,
                session="1",
                fold=fold["fold"],
                role="policy" if role == "calibration" else "test",
                span=[origin / 700, end_sample / 700],
                chest_origin_samples=origin,
                stress=[((origin + a) / 700, (origin + b) / 700) for a, b in stress],
                nonstress=[((origin + a) / 700, (origin + b) / 700) for a, b in nonstress],
                hop=30,
                issues=[
                    dict(target=t, issue=t if t in issued else None, score=issued.get(t))
                    for t in ends
                ],
            )


def run(cfg, inputs):
    sessions = (
        json.loads(Path(inputs["registry"]).read_text())["sessions"]
        if cfg["adapter"] == "json"
        else list(real_sessions(cfg, inputs))
    )
    ss = [
        dict(dataset=cfg["dataset"], **{k: r[k] for k in ("person", "session", "fold", "role")})
        for r in sessions
    ]
    validate_splits(ss)
    details = []
    dec = []
    summ = []
    times = []
    frontier = []
    ep = []
    for fold in sorted({s["fold"] for s in sessions}):
        policy = [s for s in sessions if s["fold"] == fold and s["role"] == "policy"]
        options = [
            (i, j, cfg["entry"], lower)
            for i in (1, 2)
            for j in (1, 2)
            for lower in cfg["release_grid"]
        ]

        def rank(pol):
            vals = [metrics(s, *alerts(s, pol)) for s in policy]
            recall = mean([v["recall"] for v in vals])
            false = sum(v["false_seconds"] for v in vals)
            non = sum(v["nonstress_seconds"] for v in vals)
            rate = burden(false, non)
            frontier.append(
                dict(
                    fold=fold,
                    policy=pol,
                    recall=recall,
                    burden=rate,
                    false_seconds=false,
                    nonstress_seconds=non,
                )
            )
            return (
                rate is None or rate > 8,
                -(recall or 0),
                float("inf") if rate is None else rate,
                pol,
            )

        if not policy:
            raise ValueError("separate development policy episodes required")
        chosen = min(options, key=rank)
        for row in frontier:
            if row["fold"] == fold:
                row["selected"] = row["policy"] == chosen
        for s in sessions:
            if s["fold"] != fold or s["role"] != "test":
                continue
            for name, pol in (
                ("independent", (1, 1, cfg["entry"], cfg["entry"])),
                ("selected", chosen),
            ):
                A, notes = alerts(s, pol)
                out = metrics(s, A, notes)
                identity = dict(person=s["person"], session=s["session"], fold=fold, arm=name)
                for e in out.pop("episodes"):
                    ep.append({**identity, **e})
                for a, b in A:
                    times.append(dict(**identity, start=a, stop=b, kind="issued"))
                for a, b in union(s["stress"]):
                    times.append(dict(**identity, start=a, stop=b, kind="reference"))
                non = s.get("nonstress", [])
                for kind, spans in (
                    ("nonstress", non),
                    ("unknown", complement(s["span"], [*s["stress"], *non])),
                ):
                    for a, b in union(spans):
                        times.append(dict(**identity, start=a, stop=b, kind=kind))
                if "chest_origin_samples" in s:
                    out["chest_origin_samples"] = s["chest_origin_samples"]
                details.append({**identity, **out})
                for r in s["issues"]:
                    t = r["target"]
                    issue = r.get("issue")
                    row = target(
                        cfg["dataset"],
                        s["person"],
                        s["session"],
                        t,
                        t - s["hop"],
                        acquisition_end=t - 8 if cfg["adapter"] == "archived_events" else t,
                        fold=fold,
                        clock=cfg["clock"],
                        label_source="task marker",
                        label=True
                        if any(a <= t < b for a, b in s["stress"])
                        else False
                        if any(a <= t < b for a, b in non)
                        else None,
                        source=cfg["adapter"],
                        block="timeline",
                    )
                    v = (
                        any(a <= issue < b for a, b in A)
                        if r.get("score") is not None and issue is not None
                        else None
                    )
                    dec.append(
                        decision(row, name, v, "unavailable" if v is None else "", issue=issue)
                    )
    for name in ("independent", "selected"):
        vals = [v for v in details if v["arm"] == name]
        episodes = [e for e in ep if e["arm"] == name]
        pers = defaultdict(list)
        for v in vals:
            pers[v["person"]].append(v)
        screening = screens(
            episodes,
            sum(v["false_seconds"] for v in vals),
            sum(v["nonstress_seconds"] for v in vals),
        )
        summ.append(
            dict(
                arm=name,
                metric="duration_recall",
                value=mean([mean([v["recall"] for v in vs]) for vs in pers.values()]),
                equal_episode=mean([e["recall"] for e in episodes]),
                precision=mean([mean([v["precision"] for v in vs]) for vs in pers.values()]),
                undefined_precision=sum(v["precision"] is None for v in vals),
                detection=mean([e["detected"] for e in episodes]),
                censored=sum(e["censored"] for e in episodes),
                notifications_per_hour=mean(
                    [mean([v["notifications_per_hour"] for v in group]) for group in pers.values()]
                ),
                **{
                    k: sum(v[k] for v in vals)
                    for k in (
                        "wear_seconds",
                        "stress_seconds",
                        "nonstress_seconds",
                        "unknown_seconds",
                        "false_seconds",
                        "unknown_alarm_seconds",
                        "unknown_only_alerts",
                    )
                },
                **screening,
            )
        )
    matched = defaultdict(dict)
    for row in details:
        matched[row["person"]].setdefault(row["arm"], []).append(row["recall"])
    delta = {
        p: mean(g["selected"]) - mean(g["independent"])
        for p, g in matched.items()
        if mean(g.get("selected", [])) is not None and mean(g.get("independent", [])) is not None
    }
    summ.append(
        dict(
            arm="selected",
            metric="paired_person_duration_recall",
            **paired(delta, cfg["draws"], cfg["seed"]),
        )
    )
    return dict(
        splits=ss,
        arms=[
            dict(
                arm=n,
                rule=n,
                deadline=cfg["clock"],
                channels="G5 stress score",
                comparator="independent",
                reference="task markers",
            )
            for n in ("independent", "selected")
        ],
        decisions=dec,
        summary=summ,
        details=dict(
            episodes=ep, intervals=times, session_metrics=details, policy_frontier=frontier
        ),
        verification=dict(
            failures=[],
            at_risk="full marker timeline",
            historical_RCP="HOLD_FOR_FAILURE_ANALYSIS",
            nonstress_definition="explicit nonstress intervals"
            if cfg["adapter"] == "json"
            else "WESAD marker intervals",
            include_meditation_as_nonstress=cfg.get("include_meditation_as_nonstress", False),
            wesad_nonstress_labels=[1, 3, 4]
            if cfg.get("include_meditation_as_nonstress")
            else [1, 3],
        ),
        disposition="retain baseline",
    )
