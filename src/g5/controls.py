"""Read-only comparator adapters with explicit algorithm identity and clock provenance."""

import json
import math
from collections import defaultdict
from pathlib import Path

from .assets import read_csv
from .events import alerts, complement, metrics, rearm, screens
from .protocol import decision, digest, joined, mean, target, unique
from .transfer import tables

LEGACY = {
    "alignment": (
        "Experiment",
        "G5_HealthSense/out/alignment_decisions.csv.gz",
        "src/alignment.py::view/main",
    ),
    "leaf": (
        "Experiment",
        "G5_HealthSense/out/leaf_control_wesad.csv.gz",
        "src/leaf_control.py::main",
    ),
    "correction": (
        "Experiment",
        "G5_HealthSense/out/correction_wesad.csv.gz",
        "src/correction.py::application",
    ),
    "reserve": ("Followup", "out/reserved_wesad.csv.gz", "code/reserve_hard.py"),
    "selective": (
        "Selective_Alignment",
        "results/policy_events.csv.gz",
        "experiment/run_policy.py::route/build_policy",
    ),
}


def boolean(x):
    return x is True or str(x).lower() in ("true", "1")


def archived_records(kit):
    for family, (stage, name, source) in LEGACY.items():
        for r in tables(kit, stage, [name])[name]:
            if family == "alignment":
                arm = "_".join(r[k] for k in ("train", "route", "anchor"))
                val = int(r["pred"])
            elif family == "leaf":
                arm = f"triplicate_{r['repeat']}_leaf_{r['leaf']}"
                val = 2 if boolean(r["flag"]) else int(boolean(r["stress"]))
            elif family == "reserve":
                arm = r["arm"]
                val = int(boolean(r["flag"]))
            elif family == "correction":
                arm = r["arm"]
                val = 2 if boolean(r["flag"]) else int(boolean(r["stress"]))
            else:
                arm = f"{r['method']}_conformal_rot{r['rotation']}"
                mask = int(r["set_mask"])
                val = {1: 0, 2: 1, 4: 2}.get(mask)
            yield dict(
                family=family,
                source=source,
                arm=arm,
                person=r["subject"],
                session=r.get("session", "1"),
                end=float(r.get("end", r.get("target_end"))),
                label=(
                    int(float(r["label"]) == 2) if family == "reserve" else int(float(r["label"]))
                )
                if r.get("label") not in ("", None, "nan")
                else None,
                fold=int(r["fold"]),
                value=val,
                arrival_key=r.get("arrival_key"),
            )


def legacy(cfg, inputs):
    obs = (
        json.loads(Path(inputs["registry"]).read_text())["rows"]
        if cfg["adapter"] == "json"
        else archived_records(inputs["kit"])
    )
    rows = []
    ss = set()
    reg = {}
    timeline = defaultdict(list)
    identities = {}
    for r in obs:
        family = r["family"]
        arm = family + "_" + r["arm"]
        p = r["person"]
        s = r["session"]
        t = r["end"]
        f = r["fold"]
        ds = cfg["dataset"]
        row = target(
            ds,
            p,
            s,
            t,
            t - 30,
            acquisition_end=r.get("acquisition_end", t - 8),
            fold=f,
            clock=cfg["clock"],
            label=r["label"],
            source=r["source"],
            label_source="archived split",
            block=family,
        )
        if r.get("arrival_key"):
            k = (family, p, s, t, f)
            if identities.setdefault(k, r["arrival_key"]) != r["arrival_key"]:
                raise ValueError("control arrival key differs")
        rows.append(
            decision(
                row,
                arm,
                r["value"],
                reason="conformal_non_singleton" if r["value"] is None else "",
                arrival_key=r.get("arrival_key"),
            )
        )
        reg[arm] = r["source"]
        ss.add((p, s, f))
        if family == "correction" and r["arm"] == "C":
            timeline[p, s, f].append(dict(target=t, issue=t, score=1 if r["value"] == 2 else -1))
    for (p, s, f), events in timeline.items():
        notes = set(rearm(sorted(events, key=lambda r: r["issue"])))
        for r in events:
            t = r["issue"]
            name = "amusement_rearm_two_negatives"
            rows.append(
                decision(
                    target(
                        cfg["dataset"],
                        p,
                        s,
                        t,
                        t - 30,
                        acquisition_end=t - 8,
                        fold=f,
                        clock=cfg["clock"],
                        label_source="amusement notification",
                    ),
                    name,
                    int(t in notes),
                )
            )
            reg[name] = "original amusement notification"
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"]].append(r)
    return dict(
        arms=[
            dict(
                arm=k,
                rule=v,
                channels="original stage",
                comparator="stage control",
                reference="archived split",
                deadline="original",
            )
            for k, v in reg.items()
        ],
        splits=[
            dict(person=p, session=s, fold=f, role="test", dataset=cfg["dataset"])
            for p, s, f in sorted(ss)
        ],
        decisions=rows,
        summary=[
            dict(
                arm=k,
                metric="coverage",
                value=mean([r["output"] is not None for r in g]),
                answered_accuracy=mean(
                    [
                        r["output"] == r.get("label")
                        for r in g
                        if r["output"] is not None and r.get("label") is not None
                    ]
                ),
            )
            for k, g in groups.items()
        ],
        verification=dict(failures=[], arrival_keys=len(identities)),
        disposition="retain baseline",
    )


def versioned(inputs):
    spec = json.loads(Path(inputs["version"]).read_text())
    for k in ("source", "version", "clock", "artifacts"):
        if not spec.get(k):
            raise ValueError(f"missing comparator provenance {k}")
    for name, h in spec["artifacts"].items():
        path = Path(inputs["version"]).parent / name
        if Path(name).is_absolute() or ".." in Path(name).parts or digest(path) != h:
            raise ValueError("artifact mismatch")
    return spec


def spama(cfg, inputs):
    spec = versioned(inputs)
    arm = spec.get("algorithm")
    if cfg["arms"] != [arm] or (arm == "SpaMaPlus") == bool(spec.get("causally_modified")):
        raise ValueError(
            "algorithm identity or causal modification differs from the registered arm"
        )
    plan = []
    obs = []
    ss = set()
    errs = defaultdict(list)
    for r in read_csv(inputs["registry"]):
        p = r["person"]
        s = r["session"]
        t = float(r["end"])
        row = target(
            cfg["dataset"],
            p,
            s,
            t,
            float(r["start"]),
            fold=1,
            clock=cfg["clock"],
            label=float(r["ecg"]) if r.get("ecg") else None,
            label_source="ECG evaluation",
            source=spec["source"],
        )
        plan.append(row)
        ss.add((p, s))
    idx = unique(plan, ("person", "session", "target"))
    for r in read_csv(inputs["scores"]):
        t = float(r["end"])
        row = idx[(r["person"], r["session"], t)]
        if (
            float(r["support_end"]) != t
            or float(r["issue"]) != t
            or float(r["support_start"]) != row["acquisition_start"]
        ):
            obs.append(decision(row, arm, reason="unmatched_support_or_deadline"))
            continue
        bpm = float(r["bpm"])
        obs.append(
            decision(
                row,
                arm,
                bpm if math.isfinite(bpm) else None,
                reason="" if math.isfinite(bpm) else "invalid_bpm",
                issue=float(r["issue"]),
            )
        )
    rows = joined(plan, obs, [arm])
    for r in rows:
        if r["label"] is not None and r["output"] is not None:
            errs[r["person"]].append(abs(r["label"] - r["output"]))
    return dict(
        splits=[
            dict(person=p, session=s, fold=1, role="transfer", dataset=cfg["dataset"])
            for p, s in ss
        ],
        arms=[
            dict(
                arm=arm,
                rule=spec["version"],
                deadline="target end",
                reference="ECG evaluation",
                channels="wrist BVP/ACC",
                comparator="locked G5",
            )
        ],
        decisions=rows,
        summary=[
            dict(
                arm=arm,
                metric="matched MAE",
                value=mean([mean(v) for v in errs.values()]),
                pooled=mean([e for v in errs.values() for e in v]),
            )
        ],
        verification=dict(failures=[], source=spec),
        disposition="inconclusive",
    )


def raw_comparison(rows):
    from sklearn.metrics import f1_score

    by = defaultdict(list)
    for r in rows:
        if (
            r["arm"] in ("C1", "C2")
            and r["original_class"] is not None
            and r["raw_argmax"] is not None
        ):
            by[r["fold"], r["arm"]].append(r)
    out = []
    for fold in sorted({f for f, _ in by}):
        g = {
            arm: {(r["person"], r["session"], r["target"]): r for r in by[fold, arm]}
            for arm in ("C1", "C2")
        }
        keys = sorted(set(g["C1"]) & set(g["C2"]))
        if keys:
            scores = {
                arm: f1_score(
                    [g[arm][k]["original_class"] for k in keys],
                    [g[arm][k]["raw_argmax"] for k in keys],
                    labels=[0, 1, 2],
                    average="macro",
                    zero_division=0,
                )
                for arm in g
            }
            out.append(
                dict(fold=fold, common=len(keys), **scores, delta_C1_C2=scores["C1"] - scores["C2"])
            )
    return out


def rcp(cfg, inputs):
    spec = versioned(inputs)
    if not all(
        spec.get(k) in spec["artifacts"].values()
        for k in ("split_sha256", "configuration_sha256", "weights_sha256", "scores_sha256")
    ):
        raise ValueError("unverified original RCP splits, configuration, weights or score stream")
    if digest(inputs["registry"]) != spec["scores_sha256"]:
        raise ValueError("RCP score stream differs from lock")
    sessions = json.loads(Path(inputs["registry"]).read_text())["sessions"]
    ss = []
    dec = []
    ep = []
    stats = defaultdict(list)
    for s in sessions:
        ss.append(
            {k: s[k] for k in ("person", "session", "fold", "role")} | {"dataset": cfg["dataset"]}
        )
        if s["role"] != "test":
            continue
        for arm in cfg["arms"]:
            rows = []
            for r in s["issues"]:
                original = r["scores"].get(arm)
                prob = None
                if isinstance(original, list):
                    import numpy as np

                    prob = np.asarray(original, float)
                    if (
                        prob.shape != (3,)
                        or not np.isfinite(prob).all()
                        or min(prob) < 0
                        or not np.isclose(prob.sum(), 1)
                    ):
                        raise ValueError("invalid original RCP probabilities")
                    original = float(prob[spec.get("stress_class", 1)])
                rows.append({**r, "score": original, "prob": prob})
            pol = spec["policies"][arm]
            A, n = alerts({**s, "issues": rows}, pol)
            # The original RCP screen defines negatives as the complement of its stress markers.
            original_nonstress = complement(s["span"], s["stress"])
            m = metrics({**s, "nonstress": original_nonstress, "issues": rows}, A, n)
            ep.extend(
                dict(person=s["person"], session=s["session"], arm=arm, **e)
                for e in m.pop("episodes")
            )
            stats[arm].append(m)
            for r in rows:
                t = r["target"]
                v = r["score"]
                i = r["issue"]
                label = any(a <= t < b for a, b in s["stress"])
                dec.append(
                    decision(
                        target(
                            cfg["dataset"],
                            s["person"],
                            s["session"],
                            t,
                            t - s["hop"],
                            fold=s["fold"],
                            clock=spec["clock"],
                            label=label,
                            label_source="task",
                            source=spec["source"],
                        ),
                        arm,
                        int(any(a <= i < b for a, b in A))
                        if v is not None and i is not None
                        else None,
                        issue=i,
                        score=v,
                        raw_probabilities=r["prob"],
                        original_class=r.get("label"),
                        raw_argmax=int(r["prob"].argmax()) if r["prob"] is not None else None,
                    )
                )
    return dict(
        arms=[
            dict(
                arm=a,
                comparator="C1/C2",
                rule=spec["policies"][a],
                reference="original RCP",
                deadline=spec["clock"],
                channels="artifact contract",
            )
            for a in cfg["arms"]
        ],
        splits=ss,
        decisions=dec,
        summary=[
            dict(
                arm=a,
                metric="historical_three_screens",
                **screens(
                    [e for e in ep if e["arm"] == a],
                    sum(r["false_seconds"] for r in g),
                    sum(r["nonstress_seconds"] for r in g),
                ),
            )
            for a, g in stats.items()
        ],
        details=dict(episodes=ep, raw_probability_comparison=raw_comparison(dec)),
        verification=dict(
            failures=[], historical_disposition="HOLD_FOR_FAILURE_ANALYSIS", version=spec["version"]
        ),
        disposition="retain baseline",
    )


def run(cfg, inputs):
    return {"rcp-controls": rcp, "spama": spama, "legacy-controls": legacy}[cfg["task"]](
        cfg, inputs
    )
