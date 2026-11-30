"""Budgeted release using immutable acquisition support and session-local packet receipts."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g5 import arrival_pilot as pilot

from .affect import margins
from .protocol import decision, mean, target


def predictor(inputs):
    if "kit" in inputs:
        return pilot.frozen_scorer(Path(inputs["kit"]))
    # Explicit portable linear probability model for device contracts and synthetic fixtures.
    model = json.loads(Path(inputs["model"]).read_text())
    coef = np.array(model["coef"])
    if coef.shape != (6, 3):
        raise ValueError("expected six native channel coefficients")

    def predict(parts):
        x = np.concatenate([a.mean(0) for a in parts])
        scores = x @ coef + model["bias"]
        p = np.exp(scores - scores.max())
        return p / p.sum(), hashlib.sha256(x.tobytes()).hexdigest()

    predict.cuts = model["cuts"]
    return predict


def covers(block, start):
    try:
        return float(block["start_s"]) <= start < float(block["stop_s"])
    except (ValueError, TypeError, KeyError):
        return False


def load_sessions(inputs, direct=False):
    directory = Path(inputs["raw"])
    groups = defaultdict(list)
    with Path(inputs["manifest"]).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            groups[r["subject"], r["session"]].append(r)
    names = Counter("_".join(k) for k in groups)
    for (sub, sess), blocks in groups.items():
        name = sub + "_" + sess
        planning = [b for b in blocks if not direct or b["role"] not in ("activity", "gap")]
        slots, plan_error, states = pilot.plan(planning, direct=direct)
        if names[name] != 1 or not all(
            p and all(c.isalnum() or c in "-_" for c in p) for p in (sub, sess)
        ):
            plan_error = "invalid_session_id"
        signals, err = (
            ({}, plan_error) if plan_error else pilot.session_signals(directory / (name + ".npz"))
        )
        devices = {b.get("device", "") for b in blocks}
        device = next(iter(devices)) if len(devices) == 1 else ""
        from .clocks import map_receipts

        try:
            times, receipt_error, rejected, clock_info = (
                ({}, err, 0, {}) if err else map_receipts(directory, name, device, signals)
            )
        except (ValueError, KeyError, OSError, csv.Error):
            times, receipt_error, rejected, clock_info = {}, "invalid_clock", 0, {}
        yield dict(
            direct=direct,
            person=sub,
            session=sess,
            device=device,
            slots=slots,
            blocks=blocks,
            block_status=states,
            signals=signals,
            error=err,
            times=times,
            receipt_error=receipt_error,
            rejected=rejected,
            clock_info=clock_info,
        )


def allowance(slots, i, policy, balance, cap):
    count = len(slots) - i
    if policy in ("immediate", "fixed8", "observed"):
        return 0.0
    if policy != "uniform":
        priority = policy == "anchor_first"
        n = sum((role in pilot.ANCHORS) == priority for _, role, _ in slots[i:])
        if n and (slots[i][1] in pilot.ANCHORS) != priority:
            return 0.0
        if n:
            count = n
    return min(cap, balance / count)


def simulated_trace(times, rng, block=30):
    # Session-wide contiguous delay blocks sampled together across channels.
    duration = max((len(v) / pilot.CHANNELS[c][0] for c, v in times.items()), default=0)
    n = max(1, int(np.ceil(duration / block)))
    draw = rng.integers(n, size=n)
    out = {}
    for c, v in times.items():
        hz = pilot.CHANNELS[c][0]
        t = np.arange(len(v)) / hz
        src = (
            draw[np.minimum((t // block).astype(int), n - 1)] * block * hz
            + np.arange(len(v)) % (block * hz)
        ).astype(int)
        good = src < len(v)
        delay = np.full(len(v), np.inf)
        delay[good] = np.maximum(0, v[src[good]] - t[src[good]])
        out[c] = t + delay
    return out


def session_policy(s, pred, policy, rate, cap, sync, fallback, source, ds, mode="recent"):
    slots = s["slots"]
    budget = rate * sum(role not in pilot.ANCHORS for _, role, _ in slots)
    balance = budget
    refs = defaultdict(list)
    rows = []
    cache = s["times"]
    for i, (start, role, excluded) in enumerate(slots):
        end = start + 30
        is_anchor = role in pilot.ANCHORS
        wait = allowance(slots, i, policy, balance, cap)
        consumed = 0.0
        err = excluded or (s["error"] if policy == "fixed8" else s["receipt_error"])
        observed = s.get("clock_info", {}).get("issues", {}).get(str(float(end)))
        issued = None
        display = None
        display_reason = None
        if policy == "observed":
            if not isinstance(observed, dict) or "issued_s" not in observed:
                err = err or "missing_issue_clock"
            else:
                actual = observed["issued_s"]
                if type(actual) not in (int, float) or not np.isfinite(actual) or actual < end:
                    err = err or "invalid_issue_clock"
                else:
                    issued = actual
                    wait = actual - end
                    display = observed.get("display_s")
                    if display is not None and (
                        type(display) not in (int, float)
                        or not np.isfinite(display)
                        or display < actual
                    ):
                        display = None
                        display_reason = "invalid_display_clock"
        times = None if policy == "fixed8" else cache
        masks = {}
        signal_hash = None
        probs = None
        k = ""
        ref_value = None
        val = None
        if not err:
            parts, masks = pilot.feature_window(
                s["signals"], times, start, end - sync if times is not None else end
            )
            if parts is None and wait and times:
                needed = max(
                    (
                        max(
                            times[ch][round(start * hz) : round(start * hz) + 22 * hz],
                            default=np.inf,
                        )
                        for ch, (hz, _, _) in pilot.CHANNELS.items()
                    ),
                    default=np.inf,
                )
                consumed = max(0, min(wait, needed + sync - end))
                parts, masks = pilot.feature_window(
                    s["signals"], times, start, end + consumed - sync
                )
            if parts is None:
                err = "unavailable_at_cutoff"
            else:
                probs, signal_hash = pred(parts)
                a, _, arg = margins(probs)
                issue = end + (wait if policy == "observed" else consumed)
                if is_anchor:
                    refs[role].append((issue, a))
                    val = a
                    k = role
                else:
                    available = {
                        key: [value for time, value in group if time <= issue]
                        for key, group in refs.items()
                    }
                    if (
                        len(available.get("baseline", [])) == 3
                        and len(available.get("update", [])) == 3
                    ):
                        k = "baseline" if mode == "early" else "update"
                    elif fallback and len(available.get("baseline", [])) == 3:
                        k = "baseline"
                    if k:
                        ref_value = float(np.median(available[k]))
                        cut = pred.cuts["early" if k == "baseline" else "recent"]
                        val = int(arg != 1 and a - ref_value > cut)
                    else:
                        err = "incomplete_enrollment"
            if policy == "observed":
                consumed = wait
            issued = end + consumed
        if policy != "observed":
            balance -= consumed
        receipt_support = {}
        if times is not None and issued is not None and times:
            for ch, (hz, _, _) in pilot.CHANNELS.items():
                begin = round(start * hz)
                stamps = times[ch][begin : begin + 22 * hz]
                arrived = stamps[np.isfinite(stamps) & (stamps <= issued - sync)]
                receipt_support[ch] = dict(
                    last_received_s=float(arrived.max()) if len(arrived) else None,
                    timing_ambiguous=int(
                        sum((stamps > issued - abs(sync)) & (stamps <= issued + abs(sync)))
                    ),
                )
        block = next(b for b in s["blocks"] if covers(b, start))
        label, label_reason = pilot.confirmed_label(block)
        row = target(
            ds,
            s["person"],
            s["session"],
            end,
            start,
            fold=1,
            clock="fixed-delay replay" if policy == "fixed8" else source,
            device=s["device"],
            source=source,
            stimulus=block.get("stimulus"),
            block=role,
            block_start=float(block["start_s"]),
            unit="native/uS/degC/1:64g",
            rates=[64, 4, 4, 32],
            label_source="assigned condition and self report",
            label_reason=excluded or label_reason,
            self_amusement=block.get("self_amusement"),
            self_neutrality=block.get("self_neutrality"),
            self_stress=block.get("self_stress"),
            label=None if excluded else label,
            acquisition_end=start + 22,
            acquisition_end_allowed=start + 22,
            anchor=is_anchor,
        )
        arm = f"{policy}_w{rate}_sync{sync}_{'fallback' if fallback else mode}"
        rows.append(
            decision(
                row,
                arm,
                val,
                reason=err or "",
                actual_issue=issued,
                reference_source=k,
                reference_value=ref_value,
                probabilities=probs,
                masks=masks,
                feature_hash=signal_hash,
                wait_spent=consumed,
                remaining=balance,
                budget=budget,
                technical_available=bool(probs is not None),
                timely=val is not None and issued <= end,
                extended=val is not None,
                lost_after_enrollment=err == "incomplete_enrollment",
                rejected_receipts=s["rejected"],
                sync_bound=sync,
                receipt_support=receipt_support,
                raw_clock=s.get("clock_info", {}).get("clock"),
                issue_provenance="recorded receiver"
                if policy == "observed"
                else "policy replay on " + source,
                display_s=display,
                display_reason=display_reason,
                observed_issuance=observed,
            )
        )
    return rows


def run(cfg, inputs):
    pred = predictor(inputs)
    rows = []
    ss = []
    blocks = []
    summ = []
    reg = {}
    has_uncertainty = False
    rng = np.random.default_rng(cfg["seed"])
    for s in load_sessions(inputs):
        ss.append(
            dict(
                person=s["person"],
                session=s["session"],
                dataset=cfg["dataset"],
                role="test",
                fold=1,
            )
        )
        blocks.append(
            dict(
                person=s["person"],
                session=s["session"],
                status=s["block_status"],
                file_reason=s["error"],
            )
        )
        for source in cfg.get("sources", [cfg["clock"]]):
            ssig = {
                **s,
                "times": simulated_trace(s["times"], rng) if source == "simulated" else s["times"],
            }
            for policy in cfg["policies"]:
                if policy == "observed" and source == "simulated":
                    continue
                for rate in (
                    [0] if policy in ("fixed8", "immediate", "observed") else cfg["budgets"]
                ):
                    error_bound = max(cfg["sync_error"], s["clock_info"].get("error_bound", 0))
                    has_uncertainty |= error_bound > 0
                    bounds = (
                        [("fixed", 0.0)]
                        if policy == "fixed8"
                        else [("optimistic", -error_bound), ("conservative", error_bound)]
                    )
                    for bound, sync in bounds:
                        for fallback in (False, True):
                            result = session_policy(
                                ssig,
                                pred,
                                policy,
                                rate,
                                cfg["cap"],
                                sync,
                                fallback,
                                source,
                                cfg["dataset"],
                            )
                            for r in result:
                                mode = "fallback" if fallback else "recent"
                                r["arm"] = f"{source}_{policy}_w{rate}_{bound}_{mode}"
                                r["bound_scenario"] = bound
                                r["immediate_comparator"] = (
                                    f"{source}_immediate_w0_{'conservative' if bound == 'fixed' else bound}_{mode}"
                                )
                                reg[r["arm"]] = dict(
                                    arm=r["arm"],
                                    comparator="fixed8",
                                    channels=list(pilot.CHANNELS),
                                    reference="valid own deadline",
                                    rule=policy,
                                    deadline="same acquisition interval; bounded issue grace",
                                )
                            rows.extend(result)
    if not has_uncertainty:
        rows = [r for r in rows if r["bound_scenario"] != "optimistic"]
        used = {r["arm"] for r in rows}
        reg = {k: v for k, v in reg.items() if k in used}
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"]].append(r)
    for name, g in groups.items():
        tests = [r for r in g if not r["anchor"]]
        delay = [r["actual_issue"] - r["scheduled_issue"] for r in tests if r["output"] is not None]
        summ.append(
            dict(
                arm=name,
                metric="timely_coverage",
                value=mean([r["timely"] for r in tests]),
                extended=mean([r["extended"] for r in tests]),
                planned=len(tests),
                anchor_wait=sum(r["wait_spent"] for r in g if r["anchor"]),
                test_wait=sum(r["wait_spent"] for r in tests),
                lost_after_enrollment=sum(r["lost_after_enrollment"] for r in tests),
                p50_delay=mean(np.quantile(delay, [0.5])) if delay else None,
                p95_delay=mean(np.quantile(delay, [0.95])) if delay else None,
            )
        )
    from .events import overlap, seconds, union

    comparison = []
    for arm, g in groups.items():
        tests = [r for r in g if not r["anchor"]]
        delays = [
            r["display_s"] - r["actual_issue"]
            for r in tests
            if r["display_s"] is not None and r["actual_issue"] is not None
        ]
        by = defaultdict(list)
        for r in tests:
            by[r["person"], r["session"]].append(r)
        false_seconds = non_seconds = 0.0
        first = []
        for batch in by.values():
            non = union(
                [(r["acquisition_start"], r["scheduled_issue"]) for r in batch if r["label"] == 0]
            )
            alarms = union(
                [(r["actual_issue"], r["actual_issue"] + 30) for r in batch if r["output"] == 1]
            )
            non_seconds += seconds(non)
            false_seconds += seconds(overlap(alarms, non))
            positive_blocks = defaultdict(list)
            for row in batch:
                if row["label"] == 1:
                    positive_blocks[row["stimulus"], row["block_start"]].append(row)
            for (_, start), positives in positive_blocks.items():
                times = [r["actual_issue"] for r in positives if r["output"] == 1]
                first.append(min(times) - start if times else None)
        summ.append(
            dict(
                arm=arm,
                metric="confirmed_system_recall",
                value=mean([r["output"] == 1 for r in tests if r["label"] == 1]),
                neutral_burden=mean([r["output"] == 1 for r in tests if r["label"] == 0]),
                first_alert_from_assigned_block_start_s=mean(first),
                known_positive_blocks=len(first),
                positive_blocks_without_alert=sum(t is None for t in first),
                false_minutes_per_nonstress_hour=60 * false_seconds / non_seconds
                if non_seconds
                else None,
                display_p50=float(np.quantile(delays, 0.5)) if delays else None,
                display_p95=float(np.quantile(delays, 0.95)) if delays else None,
            )
        )
        if not tests:
            continue
        base_arm = tests[0]["immediate_comparator"]
        if base_arm in groups:
            lookup = {(r["person"], r["session"], r["target"]): r for r in groups[base_arm]}
            gained = common = changed = 0
            for r in tests:
                b = lookup.get((r["person"], r["session"], r["target"]))
                if not b:
                    continue
                gained += int(r["output"] is not None) - int(b["output"] is not None)
                if r["output"] is not None and b["output"] is not None:
                    common += 1
                    changed += int(r["output"] != b["output"])
            spent = sum(r["wait_spent"] for r in g)
            comparison.append(
                dict(
                    arm=arm,
                    base=base_arm,
                    common=common,
                    changed=changed,
                    gained=gained,
                    seconds_spent=spent,
                    gained_per_second=gained / spent if spent else None,
                )
            )
    return dict(
        arms=list(reg.values()),
        splits=ss,
        decisions=rows,
        summary=summ,
        details=dict(blocks=blocks, paired_policy=comparison),
        verification=dict(failures=[], actual_field_source=cfg["clock"], per_issue_cap=cfg["cap"]),
        disposition="inconclusive",
    )
