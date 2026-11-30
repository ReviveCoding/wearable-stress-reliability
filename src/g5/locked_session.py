"""Prospective inference with a selected, fold-locked representation and its calibration."""

import numpy as np

from g5 import arrival_pilot as pilot

from . import affect
from .assets import final_stage, kit_modules
from .representation import cnn_forward, pair_predict


def extractor(inputs, spec, needs_gate=False):
    rep = spec["representation"]
    if rep == "cnn" and not needs_gate:
        return lambda parts: {
            "p": cnn_forward(spec["encoder"], dict(zip(pilot.CHANNELS, parts)), 22)[0]
        }
    if rep == "frozen" and not spec.get("readiness"):
        return lambda parts: {}
    if "kit" not in inputs:
        if rep == "frozen":
            return lambda parts: {}
        raise ValueError("C/P feature extraction requires the verified feature implementation")
    with final_stage(inputs["kit"]) as root, kit_modules(root) as common:
        native = common.native_features
        variables = common.reference_variables
        encode = common.encode
        tabular = common.tabular
        base = common.model(1)
        center, scale = base["mean"], base["std"]

    def extract(parts):
        wr = encode(parts)
        features = native(parts)
        v = np.asarray(variables(parts, features))
        fields = dict(
            c=tabular([wr], center, scale)[0], native=features, trajectory=v, motion=wr.motion
        )
        if rep == "cnn":
            fields["p"] = cnn_forward(spec["encoder"], dict(zip(pilot.CHANNELS, parts)), 22)[0]
        return fields

    return extract


def evaluate(session, policy_rows, spec, rule, extract, fallback):
    history = {"baseline": [], "update": []}
    decision_rows = []
    for r in policy_rows:
        sample = None
        if r["probabilities"] is not None:
            fixed = r["clock"] == "fixed-delay replay"
            parts, _ = pilot.feature_window(
                session["signals"],
                None if fixed else session["times"],
                r["acquisition_start"],
                r["actual_issue"] - (0 if fixed else r["sync_bound"]),
            )
            if parts is None:
                raise ValueError("published mask cannot be reproduced")
            sample = {"p": r["probabilities"], **extract(parts)}
        if r["anchor"]:
            if sample is not None:
                history[r["block"]].append((r["actual_issue"], sample))
            continue
        anchors = {
            tag: [
                obs
                for time, obs in group
                if r["actual_issue"] is not None and time <= r["actual_issue"]
            ]
            for tag, group in history.items()
        }
        rep = spec["representation"]
        curve = {}

        def probability(obs):
            if rep in ("cnn", "frozen"):
                return obs["p"]
            if rep == "c":
                return pair_predict(spec["encoder"], {"c": np.nan_to_num(obs["c"])})
            if rep != "phys" or len(anchors["baseline"]) != 3:
                return None
            quiet = np.nanmedian([a["trajectory"] for a in anchors["baseline"]], axis=0)
            x = np.r_[obs["c"], obs["native"], obs["trajectory"] - quiet]
            return pair_predict(spec["encoder"], {"phys": np.nan_to_num(x)})

        refs = {}
        for tag, buf in anchors.items():
            name = "early" if tag == "baseline" else "recent"
            if len(buf) != 3:
                continue
            probs = [probability(a) for a in buf]
            if all(v is not None for v in probs):
                refs[name] = float(np.median([affect.margins(p)[0] for p in probs]))
            if all("trajectory" in a for a in buf):
                curve[name] = np.array(
                    [[a["motion"], 0, *np.nan_to_num(a["trajectory"])] for a in buf]
                )
        ref = (
            "recent"
            if "early" in refs and "recent" in refs
            else "early"
            if fallback and "early" in refs
            else None
        )
        if rule in ("quality", "trajectory"):
            if "recent" in refs and "recent" not in curve:
                raise ValueError("gate needs native trajectory features")
            ref = affect.choose_reference(
                {"curves": curve, "refs": refs}, rule, spec["readiness"], fallback
            )
        prob = probability(sample) if sample is not None else None
        output = None
        if ref is not None and prob is not None:
            cut_name = (
                "early"
                if ref == "early"
                else rule
                if rule in ("two_margin", "retuned", "conservative")
                else "recent"
            )
            val = spec["cuts"][cut_name]
            cut = np.inf if val == "no_alert" else val
            a, b, arg = affect.margins(prob)
            record = {"a": a, "b": b, "arg": arg, "p": prob, "refs": refs}
            mode = (
                "margin"
                if rule == "two_margin" and ref == "recent"
                else "soft"
                if rule == "softened" and ref == "recent"
                else "original"
            )
            output = int(affect.classify(record, ref, cut, mode, spec["d"]) == 2)
        reason = ""
        if output is None:
            if sample is None:
                reason = r["reason"] or "missing_test_signal"
            elif rule in ("quality", "trajectory") and {"early", "recent"} <= refs.keys():
                reason = rule + "_rejected"
            else:
                reason = "incomplete_enrollment"
        available = output is not None or reason in ("quality_rejected", "trajectory_rejected")
        decision_rows.append(
            {
                **r,
                "arm": "candidate",
                "output": output,
                "technical_available": available,
                "abstention": output is None and available,
                "reason": reason,
                "reference_source": ref,
                "reference_value": refs.get(ref),
                "probabilities": prob,
                "timely": output is not None and r["actual_issue"] <= r["scheduled_issue"],
                "extended": output is not None,
                "candidate_representation": rep,
                "candidate_rule": rule,
            }
        )
    return decision_rows
