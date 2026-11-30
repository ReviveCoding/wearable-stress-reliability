"""Prospectively registered two-wearing endpoint with paired person and film sensitivity."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .protocol import decision, digest, mean, paired, target
from .timing import load_sessions, predictor, session_policy


def pair_report(rows, arm, base, eligible, cfg, alpha=0.05, complete_support=True):
    lookup = {(r["person"], r["session"], r["target"], r["arm"]): r for r in rows}
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["person"] not in eligible or r["arm"] != arm or r["label"] is None:
            continue
        other = lookup[(r["person"], r["session"], r["target"], base)]
        if complete_support and (r["output"] is None or other["output"] is None):
            continue
        per[r["person"]][r["label"]].append((r["output"] == 1, other["output"] == 1))
    delta = {p: mean([int(x) - int(y) for x, y in g[1]]) for p, g in per.items() if g[1] and g[0]}
    neu = {p: mean([x for x, _ in g[0]]) for p, g in per.items() if g[0]}
    numden = [(sum(x for x, _ in per[p][0]), len(per[p][0])) for p in sorted(per) if per[p][0]]
    pooled = sum(x for x, _ in numden) / sum(n for _, n in numden) if numden else None
    interval = paired(delta, cfg["draws"], cfg["seed"], alpha)
    neutral = paired(neu, cfg["draws"], cfg["seed"], alpha)
    pool_ci = None
    if len(numden) >= 2:
        arr = np.array(numden)
        ix = np.random.default_rng(cfg["seed"]).integers(len(arr), size=(cfg["draws"], len(arr)))
        totals = arr[ix].sum(1)
        pool_ci = np.quantile(totals[:, 0] / totals[:, 1], [alpha / 2, 1 - alpha / 2]).tolist()
    passed = (
        pooled is not None
        and pooled <= 0.1
        and neutral["delta"] <= 0.1
        and interval["lower"] is not None
        and interval["lower"] > 0
    )
    return dict(
        arm=arm,
        comparator=base,
        metric="participant_recall_delta",
        value=interval["delta"],
        pooled_neutral=pooled,
        pooled_neutral_interval=pool_ci,
        person_neutral=neutral,
        paired=interval,
        people=len(delta),
        interval_status="estimated"
        if len(delta) >= 2
        else "one_participant"
        if delta
        else "no_eligible_pairs",
        passes=passed,
    )


def pilot_size(differences, complete, planned, gain=0.05, neutral_halfwidth=0.05):
    """Normal-approximation planning on development subjects only."""
    from math import ceil
    from statistics import NormalDist

    if len(differences) < 2 or not complete or not planned:
        return dict(status="insufficient pilot")
    if gain <= 0 or not 0 < neutral_halfwidth < 1:
        raise ValueError("invalid planning target")
    z = NormalDist().inv_cdf(0.975)
    power = NormalDist().inv_cdf(0.8)
    sd = float(np.std(differences, ddof=1))
    efficacy = ceil(((z + power) * sd / gain) ** 2)
    neutral = ceil(z * z * 0.1 * 0.9 / neutral_halfwidth**2)
    return dict(
        status="development estimate",
        sd=sd,
        efficacy_complete=efficacy,
        neutral_complete=neutral,
        completion_fraction=complete / planned,
        recruit=ceil(max(efficacy, neutral) * planned / complete),
    )


def candidate_endpoint(rows, registered, cfg):
    """Evaluate the registered system at its deadline, including unissued planned targets."""
    limits = registered.get("candidate_endpoint", {})
    grace = float(limits.get("deadline_grace_s", 0))
    minimum = limits.get("minimum_coverage")
    stress_margin = float(limits.get("stress_excess_limit", 0))
    if (
        not np.isfinite(grace)
        or grace < 0
        or not 0 <= stress_margin <= 1
        or (minimum is not None and not 0 <= minimum <= 1)
    ):
        raise ValueError("invalid candidate endpoint limits")
    scored = []
    for row in rows:
        if row["arm"] not in ("candidate", "recent"):
            continue
        issue = row.get("actual_issue")
        issued = (
            row["output"] is not None
            and issue is not None
            and issue <= row["scheduled_issue"] + grace
        )
        scored.append({**row, "output": row["output"] if issued else None})
    comparison = pair_report(
        scored, "candidate", "recent", set(registered["participants"]), cfg, complete_support=False
    )

    def rates(arm):
        own = [r for r in scored if r["arm"] == arm]
        return mean([r["output"] is not None for r in own]), mean(
            [r["output"] == 1 for r in own if r["label"] == 2]
        )

    coverage, stress = rates("candidate")
    reference, stress_ref = rates("recent")
    required = reference if minimum is None else minimum
    coverage_ok = coverage is not None and required is not None and coverage >= required
    stress_ok = stress is None or (stress_ref is not None and stress - stress_ref <= stress_margin)
    comparison.update(
        deadline_grace_s=grace,
        coverage=coverage,
        comparator_coverage=reference,
        required_coverage=required,
        coverage_passes=coverage_ok,
        stress_rate=stress,
        comparator_stress_rate=stress_ref,
        stress_excess_limit=stress_margin,
        stress_status="no_confirmed_stress" if stress is None else "pass" if stress_ok else "fail",
        passes=bool(comparison["passes"] and coverage_ok and stress_ok),
    )
    return comparison


def run(cfg, inputs):
    registered = json.loads(Path(inputs["registration"]).read_text())
    family = registered["family"]
    candidate = registered.get("candidate")
    if family not in (["recent_vs_early"], ["recent_vs_early", "candidate_vs_recent"]):
        raise ValueError("unregistered efficacy family")
    if candidate and (
        not inputs.get("lock") or digest(inputs["lock"]) != registered["model_sha256"]
    ):
        raise ValueError("confirmation lock mismatch")
    if (len(family) == 2) != bool(candidate):
        raise ValueError("candidate and registered family disagree")
    if registered.get("locked_before_enrollment") is not True:
        raise ValueError("missing prospective lock")
    if set(registered["participants"]) & set(registered.get("prior_people", [])):
        raise ValueError("confirmation person overlap")
    if candidate:
        lock = json.loads(Path(inputs["lock"]).read_text())
        if cfg["adapter"] != "json":
            from .protocol import verify_model_code

            if lock.get("schema") != "g5-affect-v1" or lock.get("dataset") != "WESAD":
                raise ValueError("unexpected confirmation source lock")
            verify_model_code(
                lock,
                [
                    "g5/affect.py",
                    "g5/representation.py",
                    "g5/locked_session.py",
                    "g5/timing.py",
                    "g5/clocks.py",
                    "g5/arrival_pilot.py",
                ],
                inputs["kit"],
            )
        representation = registered.get("representation", "frozen")
        candidates = [
            s for s in lock["folds"] if s["fold"] == 1 and s["representation"] == representation
        ]
        if len(candidates) != 1 or candidate not in (
            "recent",
            "two_margin",
            "retuned",
            "conservative",
            "softened",
            "quality",
            "trajectory",
        ):
            raise ValueError("registration does not identify a deployable fold-1 rule")
        spec = candidates[0]
        from .locked_session import extractor

        extract = (
            extractor(inputs, spec, needs_gate=candidate in ("quality", "trajectory"))
            if representation != "frozen" or candidate in ("quality", "trajectory")
            else lambda parts: {}
        )
        development = (
            set(spec["train_ids"])
            | set(spec.get("calibration_ids", []))
            | set(spec.get("source_ids", []))
            | set(registered.get("prior_people", []))
        )
        if set(registered["participants"]) & development:
            raise ValueError("confirmation person overlap")
    policies = {"fixed8", "observed", "immediate", "uniform", "anchor_first", "test_first"}
    if registered["policy"] not in policies or any(
        not np.isfinite(registered[k]) or registered[k] < 0 for k in ("budget", "cap", "sync_error")
    ):
        raise ValueError("invalid registered timing policy")
    primary_policy = (
        registered["policy"] if registered["policy"] in ("fixed8", "observed") else "immediate"
    )
    scorer = predictor(inputs)
    rows = []
    ss = []
    notes = []
    eligible = set()
    contracts = {}
    for s in load_sessions(inputs, direct=True):
        sync = max(registered["sync_error"], s["clock_info"].get("error_bound", 0.0))
        if (
            s["person"] not in registered["participants"]
            or s["session"] not in registered["participants"][s["person"]]
        ):
            raise ValueError("unregistered wearing")
        tests = [b for b in s["blocks"] if b["role"] in ("amusement", "neutral")]
        counts = {
            role: len({b["stimulus"] for b in tests if b["role"] == role})
            for role in ("amusement", "neutral")
        }
        baseline = [b for b in s["blocks"] if b["role"] == "baseline"]
        update = [b for b in s["blocks"] if b["role"] == "update"]
        intervening = bool(
            baseline and update and float(update[0]["start_s"]) > float(baseline[0]["stop_s"])
        )
        assigned = [
            b
            for b in s["blocks"]
            if b["role"] in ("amusement", "neutral", "high_arousal", "stress")
        ]
        order = [b["stimulus"] for b in sorted(assigned, key=lambda b: float(b["start_s"]))]
        expected = registered["participants"][s["person"]][s["session"]]
        activity = [
            (float(b["start_s"]), float(b["stop_s"]))
            for b in s["blocks"]
            if b["role"] == "activity"
        ] or expected.get("activity_intervals", [])
        intervening = intervening and any(
            float(baseline[0]["stop_s"]) <= lo < hi <= float(update[0]["start_s"])
            for lo, hi in activity
        )
        contract = min(counts.values()) >= 2 and order == expected["order"] and intervening
        contracts[s["person"], s["session"]] = contract
        for name, mode, fb in (
            ("early", "early", False),
            ("recent", "recent", False),
            ("fallback", "recent", True),
        ):
            rr = session_policy(
                s,
                scorer,
                registered["policy"] if fb else primary_policy,
                registered["budget"],
                registered["cap"],
                sync,
                fb,
                cfg["clock"],
                cfg["dataset"],
                mode,
            )
            if name == "recent" and candidate:
                from .locked_session import evaluate

                candidate_rows = rr
                if registered["policy"] != primary_policy:
                    candidate_rows = session_policy(
                        s,
                        scorer,
                        registered["policy"],
                        registered["budget"],
                        registered["cap"],
                        sync,
                        False,
                        cfg["clock"],
                        cfg["dataset"],
                    )
                rows.extend(
                    evaluate(
                        s,
                        candidate_rows,
                        spec,
                        candidate,
                        extract,
                        registered.get("candidate_fallback", False),
                    )
                )
            rr = [{**r, "arm": name} for r in rr if not r["anchor"]]
            rows.extend(rr)
        notes.append(
            dict(
                person=s["person"],
                session=s["session"],
                ordered=order == expected["order"],
                counts=counts,
                intervening=intervening,
                full_protocol=contract,
                states=s["block_status"],
            )
        )
    # Include roster sessions absent from acquired files or from the block manifest.
    for p, declared in registered["participants"].items():
        if len(declared) != 2:
            raise ValueError("two registered wearing sessions required")
        visit_ok = []
        confirmed = set()
        for session, plan in declared.items():
            ss.append(
                dict(dataset=cfg["dataset"], person=p, session=session, fold=1, role="confirmation")
            )
            registered_targets = plan["targets"]
            lookup = {
                (r["target"], r["arm"]): r
                for r in rows
                if r["person"] == p and r["session"] == session
            }
            for t in registered_targets:
                if (
                    t.get("role") not in ("amusement", "neutral", "high_arousal", "stress")
                    or not t.get("stimulus")
                    or not isinstance(t.get("end"), (float, int))
                    or not np.isfinite(t["end"])
                    or t["end"] < 30
                ):
                    raise ValueError("invalid registered target, stimulus or role")
            if len(set(t["end"] for t in registered_targets)) != len(registered_targets):
                raise ValueError("duplicate registered target")
            if {k[0] for k in lookup} - {t["end"] for t in registered_targets}:
                raise ValueError("unregistered endpoint")
            complete = contracts.get((p, session), False)
            visit_labels = set()
            for t in registered_targets:
                if t.get("label") is not None and t["label"] != {
                    "neutral": 0,
                    "amusement": 1,
                    "stress": 2,
                }.get(t["role"]):
                    raise ValueError(
                        "registered confirmation label conflicts with assigned condition"
                    )
                for arm in (
                    ["early", "recent", "fallback", "candidate"]
                    if candidate
                    else ["early", "recent", "fallback"]
                ):
                    entry = lookup.get((t["end"], arm))
                    if entry is not None:
                        if entry["stimulus"] != t["stimulus"] or entry["block"] != t["role"]:
                            raise ValueError("registered stimulus or role mismatch")
                        if t.get("label") is not None:
                            if entry["label"] is not None and entry["label"] != t["label"]:
                                raise ValueError("registered confirmation label mismatch")
                            entry["label"] = t["label"]
                            entry["label_source"] = "independently confirmed registry"
                            entry["block_label_reason"] = entry.get("label_reason")
                            entry["label_reason"] = None
                    else:
                        row = target(
                            cfg["dataset"],
                            p,
                            session,
                            t["end"],
                            t["end"] - 30,
                            fold=1,
                            acquisition_end=t["end"] - 8,
                            stimulus=t["stimulus"],
                            block=t["role"],
                            clock=cfg["clock"],
                            label=t.get("label"),
                            label_source="independently confirmed registry"
                            if t.get("label") is not None
                            else "missing",
                            source=cfg["adapter"],
                        )
                        rows.append(decision(row, arm, reason="absent_scheduled_target"))
                        if arm in ("early", "recent"):
                            complete = False
                original = [lookup.get((t["end"], a)) for a in ("early", "recent")]
                if all(r is not None and r["output"] is not None for r in original):
                    visit_labels.add(original[0]["label"])
            visit_ok.append(complete and bool(visit_labels & {0, 1}))
            confirmed.update(visit_labels)
        if all(visit_ok) and {0, 1} <= confirmed:
            eligible.add(p)
    order_patterns = Counter()
    for sessions_for_person in registered["participants"].values():
        for plan in sessions_for_person.values():
            order_patterns[tuple(t["role"] for t in plan["targets"])] += 1
    designated = set(registered.get("held_films", []))
    if designated & set(registered.get("development_films", [])):
        raise ValueError("held-film leakage")
    primary = pair_report(rows, "recent", "early", eligible, cfg)
    summary = [
        primary,
        pair_report(
            rows, "fallback", "early", set(registered["participants"]), cfg, complete_support=False
        ),
    ]
    success = primary["passes"]
    if candidate:
        compare = candidate_endpoint(rows, registered, cfg)
        compare["hierarchical_success"] = bool(primary["passes"] and compare["passes"])
        success = compare["hierarchical_success"]
        summary.append(compare)
    sensitivity = []
    visit_details = []
    visit_recall = defaultdict(dict)
    by_visit = defaultdict(list)
    for row in rows:
        by_visit[row["person"], row["session"], row["arm"], row["block"]].append(row)
    for (p, session, arm, condition), group in sorted(by_visit.items()):
        known = [r for r in group if r["label"] is not None]
        rate = mean([r["output"] == 1 for r in known])
        visit_details.append(
            dict(
                person=p,
                session=session,
                arm=arm,
                condition=condition,
                planned=len(group),
                confirmed=len(known),
                issued=sum(r["output"] is not None for r in group),
                unknown_labels=len(group) - len(known),
                system_flag_rate=rate,
            )
        )
        if condition == "amusement" and rate is not None:
            visit_recall[p, arm][session] = rate
    for arm in sorted({r["arm"] for r in rows}):
        differences = [
            abs(max(g.values()) - min(g.values()))
            for (_, a), g in visit_recall.items()
            if a == arm and len(g) == 2
        ]
        summary.append(
            dict(
                arm=arm,
                metric="between_wearing_absolute_system_recall_difference",
                value=mean(differences),
                paired_people=len(differences),
            )
        )
    if registered.get("stage") == "development":
        differences = [pair_report(rows, "recent", "early", {p}, cfg)["value"] for p in eligible]
        size = pilot_size(
            [v for v in differences if v is not None],
            len(eligible),
            len(registered["participants"]),
        )
        summary.append(dict(arm="protocol", metric="pilot_sample_size", **size))
    if designated:
        for tag, include in (("held_films", True), ("fixed_films", False)):
            subset = [r for r in rows if (r.get("stimulus") in designated) == include]
            sensitivity.append(
                dict(
                    excluded_field="registered_stimulus_split",
                    excluded=tag,
                    **pair_report(subset, "recent", "early", eligible, cfg),
                )
            )
    for field in ("stimulus", "session"):
        for leave in {r.get(field) for r in rows}:
            v = pair_report(
                [r for r in rows if r.get(field) != leave], "recent", "early", eligible, cfg
            )
            sensitivity.append(dict(excluded_field=field, excluded=leave, **v))
    for arm in ["recent", "candidate", "fallback"] if candidate else ["recent", "fallback"]:
        stress = [r for r in rows if r["arm"] == arm and r["label"] == 2]
        summary.append(
            dict(
                arm=arm,
                metric="confirmed_stress_as_amusement",
                value=mean([r["output"] == 1 for r in stress]),
                planned_stress=len(stress),
            )
        )
    for arm in ["recent", "fallback", "candidate"] if candidate else ["recent", "fallback"]:
        known = [r for r in rows if r["arm"] == arm and r["label"] == 1]
        summary.append(
            dict(
                arm=arm,
                metric="all_known_positive_system_recall",
                value=mean([r["output"] == 1 for r in known]),
                planned_positive=len(known),
            )
        )
    return dict(
        arms=[
            dict(
                arm=arm,
                comparator="early" if arm == "recent" else "recent",
                channels="four wrist",
                reference=arm,
                rule="registered",
                deadline=primary_policy if arm in ("early", "recent") else registered["policy"],
            )
            for arm in sorted({r["arm"] for r in rows})
        ],
        splits=ss,
        decisions=rows,
        summary=summary,
        details=dict(
            protocol=notes, visit_conditions=visit_details, film_session_sensitivity=sensitivity
        ),
        verification=dict(
            failures=[],
            planned_people=len(registered["participants"]),
            eligible_people=len(eligible),
            family=family,
            condition_orders={str(k): v for k, v in order_patterns.items()},
            counterbalance_observed=len(order_patterns) > 1,
            multiplicity="fixed sequence" if candidate else "single primary",
        ),
        disposition="advance"
        if success and registered.get("stage", "confirmation") == "confirmation"
        else "inconclusive",
    )
