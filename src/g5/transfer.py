"""External rest and film proxies on each publisher's own endpoint and denominator."""

import csv
import gzip
import json
import math
from collections import defaultdict
from io import BytesIO, TextIOWrapper
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from .assets import KIT_HASH
from .protocol import clean, decision, digest, mean, paired, target, unique


def tables(kit, stage, names):
    if digest(kit) != KIT_HASH:
        raise ValueError("unverified reproduction kit")
    with ZipFile(kit) as outer:
        suffix = "_" + stage + "_Evidence.zip"
        paths = [x for x in outer.namelist() if x.endswith(suffix)]
        if len(paths) != 1:
            raise ValueError("ambiguous kit stage")
        with ZipFile(BytesIO(outer.read(paths[0]))) as z:
            result = {}
            for name in names:
                with z.open(name) as raw:
                    stream = gzip.GzipFile(fileobj=raw) if name.endswith(".gz") else raw
                    with TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
                        result[name] = list(csv.DictReader(f))
            return result


def movie_inputs(kit):
    c = tables(
        kit, "External_Validation", ["records/ceap_predictions.csv.gz", "records/ceap_targets.csv"]
    )
    labels = unique(
        [{**r, "end": float(r["end"])} for r in c["records/ceap_targets.csv"]],
        ["subject", "clip", "end"],
    )
    out = []
    for r in c["records/ceap_predictions.csv.gz"]:
        k = (r["subject"], r["clip"], float(r["end"]))
        lab = labels[k]
        out.append(
            dict(
                study="CEAP",
                person=k[0],
                film=k[1],
                position=int(float(k[2])),
                block=k[1],
                fold=int(r["fold"]),
                rating=float(lab["valence"]),
                arousal=float(lab["arousal"]),
                score=float(r["log_odds"]),
            )
        )
    names = [
        "out/case_windows.csv.gz",
        "out/aveiro_predictions.csv",
        "out/aveiro_repeated_prefixes.csv",
        "out/aveiro_eligibility.csv",
    ]
    f = tables(kit, "Followup", names)
    valid = unique(f[names[3]], ["subject", "video"])
    shared = defaultdict(set)
    for r in f[names[2]]:
        if valid[(r["subject"], r["video"])]["included"].lower() == "true":
            shared[r["sha"]].add(r["subject"])
    dup = set().union(*(x for x in shared.values() if len(x) > 1))
    for r in f[names[0]]:
        out.append(
            dict(
                study="CASE",
                person=r["sub"],
                film=int(r["video"]),
                position=int(r["pos"]),
                block=int(r["block"]),
                fold=int(r["fold"]),
                score=float(r["score"]) if (r.get("score") or "").strip() else None,
                rating=float(r["valence"]),
            )
        )
    for r in f[names[1]]:
        out.append(
            dict(
                study="Aveiro",
                person=r["subject"],
                film=int(r["video"]),
                position=0,
                block=r["video"],
                fold=int(r["fold"]),
                score=float(r["score"]),
                shared=r["subject"] in dup,
                shared_any=r["subject"] in {x["subject"] for x in f[names[2]]},
            )
        )
    name = "G5_HealthSense/out/emo_videos.csv.gz"
    for r in tables(kit, "Experiment", [name])[name]:
        if r["arm"] == "C":
            out.append(
                dict(
                    study="EmoWear",
                    person=r["subject"],
                    film=r["film"],
                    position=int(r["position"]),
                    block=r["film"],
                    fold=int(r["fold"]),
                    rating=float(r["valence"]),
                    arousal=float(r["arousal"]),
                    score=float(r["score"]),
                )
            )
    return out


def movie_pairs(rows):
    groups = defaultdict(list)
    out = []
    for r in rows:
        groups[r["study"], r["person"], r["fold"], r["position"], r.get("variant", "")].append(r)
    for (ds, p, f, pos, variant), group in groups.items():

        def pair(a, b, tag, truth):
            delta = (
                a["score"] - b["score"]
                if all(x is not None and math.isfinite(x) for x in (a["score"], b["score"]))
                else None
            )
            return dict(
                dataset=ds,
                person=p,
                fold=f,
                position=pos,
                movie=a["film"],
                control=b["film"],
                block=a["block"],
                arm=(variant + "_" if variant else "") + tag,
                reason="missing_score" if delta is None else "",
                value=None
                if not truth or delta is None
                else float(0.5 if delta == 0 else delta * truth > 0),
            )

        if ds in ("CEAP", "EmoWear"):
            for a, b in combinations(group, 2):
                if a["film"] == b["film"] or a["rating"] == b["rating"]:
                    continue
                truth = a["rating"] - b["rating"]
                out.append(pair(a, b, "within_position", truth))
                if abs(a["arousal"] - b["arousal"]) <= 1:
                    out.append(pair(a, b, "arousal_matched", truth))
        elif ds == "Aveiro":
            for a in group:
                for b in group:
                    if a["film"] in (7, 10) and b["film"] in (1, 2, 17, 18):
                        out.append(pair(a, b, "all_" + str(a["film"]), 1))
                        if not a.get("shared"):
                            out.append(pair(a, b, "deduplicated_" + str(a["film"]), 1))
                        if not a.get("shared_any"):
                            out.append(pair(a, b, "exclude_all_shared_" + str(a["film"]), 1))
                        out.append(
                            pair(
                                a,
                                b,
                                ("early_control_" if b["film"] <= 2 else "late_control_")
                                + str(a["film"]),
                                1,
                            )
                        )
        elif ds == "CASE" and pos < 3:
            for a in group:
                if a["film"] not in (1, 2):
                    continue
                neighbors = {b["block"] - a["block"]: b for b in group if b["film"] == 11}
                sides = []
                for offset, side in ((-1, "before"), (1, "after")):
                    control = neighbors.get(offset)
                    row = pair(a, control or {"film": 11, "score": None}, side, 1)
                    if control is None:
                        row["reason"] = "missing_control_block"
                    sides.append(row)
                out.extend(sides)
                missing = [r["arm"] for r in sides if r["value"] is None]
                out.append(
                    {
                        **sides[0],
                        "arm": (variant + "_" if variant else "") + "symmetric_bracket",
                        "value": None if missing else (sides[0]["value"] + sides[1]["value"]) / 2,
                        "reason": "missing_" + "_and_".join(missing) if missing else "",
                    }
                )
    return out


def rest_inputs(kit):
    out = []
    for ds in ("phys", "emp", "emp_decimal", "emp_tminus15", "emp_tplus15"):
        name = f"G5_HealthSense/out/{ds}_decisions.csv.gz"
        manifest = (
            "G5_HealthSense/dependencies/prior/cache/phys_meta.csv"
            if ds == "phys"
            else f"G5_HealthSense/out/{ds}_manifest.csv"
        )
        d = tables(kit, "Experiment", [name, manifest])
        # Freeze eligibility from the input manifest before inspecting any archived decisions.
        meta = unique(
            [{**r, "end": float(r["end"])} for r in d[manifest]], ("subject", "phase", "end")
        )
        updates = defaultdict(list)
        for (person, phase, end), row in meta.items():
            if phase == "rest1" and (ds == "phys" or int(row["slot"]) < 3):
                updates[person].append(end)
        after = {p: sorted(ends)[2] for p, ends in updates.items() if len(ends) >= 3}
        arms = ("early", "C", "recent_fixed_early_cut")
        obs = unique(
            [
                {**r, "end": float(r["end"]), "fold": int(r["fold"])}
                for r in d[name]
                if r["rule"] in arms and r["phase"] != "rest1"
            ],
            ("subject", "phase", "end", "fold", "rule"),
        )
        for (person, phase, end), row in meta.items():
            if (
                person not in after
                or end <= after[person]
                or not phase.startswith("rest")
                or phase == "rest1"
            ):
                continue
            for fold in range(1, 6):
                for arm in arms:
                    value = obs.pop((person, phase, end, fold, arm), None)
                    out.append(
                        dict(
                            dataset=ds,
                            person=person,
                            phase=phase,
                            slot=float(row.get("slot", end)),
                            end=end,
                            fold=fold,
                            arm=arm,
                            flag=None
                            if value is None
                            else int(value["flag"].lower() in ("1", "true")),
                            reason="missing_archived_decision" if value is None else "",
                        )
                    )
        if obs:
            raise ValueError(f"{ds}: archived decision outside eligible later-rest registry")
    return out


def run(cfg, inputs):
    movie = cfg["task"] == "affect-films"
    raw = (
        json.loads(Path(inputs["registry"]).read_text())["rows"]
        if cfg["adapter"] == "json"
        else (movie_inputs if movie else rest_inputs)(inputs["kit"])
    )
    if inputs.get("lock"):
        from .external_candidate import apply, archived

        lock = json.loads(Path(inputs["lock"]).read_text())
        if lock.get("schema") != "g5-affect-v1":
            raise ValueError("unexpected source lock")
        if cfg["adapter"] != "json":
            from .protocol import verify_model_code

            verify_model_code(
                lock,
                [
                    "g5/affect.py",
                    "g5/representation.py",
                    "g5/external_candidate.py",
                    "g5/public_wrist.py",
                ],
                inputs["kit"],
            )
        rep = cfg.get("candidate_representation")
        rule = cfg.get("candidate_rule", "two_margin")
        fallback = cfg.get("candidate_fallback", False)
        if cfg["adapter"] == "json":
            recs = json.loads(Path(inputs["registry"]).read_text())["candidate_rows"]
            outputs = apply(recs, lock, rep, rule, fallback)
        else:
            outputs = archived(inputs, lock, rep, rule, fallback, movie)
        for r in outputs:
            if movie:
                raw.append({**r, "study": "EmoWear", "block": r["film"], "variant": r["arm"]})
            else:
                raw.append(r)
    dec = []
    details = []
    summary = []
    ss = set()
    if movie:
        detail = movie_pairs(raw)
        for r in detail:
            ds, p, f, a = (r[k] for k in ("dataset", "person", "fold", "arm"))
            ident = json.dumps([r["block"], r["movie"], r["control"], r["position"]], default=clean)
            row = target(
                ds,
                p,
                "1",
                ident,
                fold=f,
                scheduled_end=None,
                clock="retrospective film comparison",
                stimulus=r["movie"],
                block=r["block"],
                label_source="assigned film or continuous rating",
                source=cfg["adapter"],
            )
            row["acquisition_end"] = row["scheduled_issue"] = None
            dec.append(
                decision(
                    row,
                    a,
                    r["value"],
                    actual_issue=None,
                    reason=r["reason"],
                )
            )
            ss.add((ds, p, f))
            details.append(r)
        groups = defaultdict(list)
        for r in detail:
            groups[r["dataset"], r["fold"], r["arm"]].append(r)
        for (ds, f, a), g in groups.items():
            for film in [None, *sorted({v for r in g for v in (r["movie"], r["control"])})]:
                d = defaultdict(list)
                for r in g:
                    if film not in (r["movie"], r["control"]):
                        d[r["person"]].append(r["value"])
                stats = paired({p: mean(v) for p, v in d.items()}, cfg["draws"], cfg["seed"])
                summary.append(
                    dict(
                        dataset=ds,
                        fold=f,
                        arm=a,
                        excluded_film=film,
                        metric="concordance",
                        value=stats["delta"],
                        interval=stats,
                        valid_pairs=sum(x is not None for values in d.values() for x in values),
                    )
                )
    else:
        strict = {
            (r["person"], r["phase"], r["slot"], r["fold"], r["arm"])
            for r in raw
            if r["dataset"] == "emp" and r["phase"] != "rest1"
        }
        for r in raw:
            if r["phase"] == "rest1":
                continue
            ds, p, f, a = (r[k] for k in ("dataset", "person", "fold", "arm"))
            t = r["end"]
            row = target(
                ds,
                p,
                "1",
                t,
                t - 30,
                acquisition_end=t - 8,
                fold=f,
                block=r["phase"],
                clock=cfg["clock"],
                source=cfg["adapter"],
                label=0,
                label_source="verified later rest",
            )
            common = (p, r["phase"], r["slot"], f, a) in strict
            dec.append(
                decision(
                    row,
                    a,
                    r["flag"],
                    reason=r.get("reason", ""),
                    technical_available=r["flag"] is not None
                    or r.get("reason") in ("quality_rejected", "trajectory_rejected"),
                    abstention=r.get("reason") in ("quality_rejected", "trajectory_rejected"),
                    common_strict=common,
                    reference_source=r.get("reference_source"),
                )
            )
            ss.add((ds, p, f))
        groups = defaultdict(list)
        for r in dec:
            for sl in ["all", "strict_common"] if r["common_strict"] else ["all"]:
                groups[r["dataset"], r["fold"], r["arm"], sl].append(r)
        for (ds, f, a, sl), g in groups.items():
            people = defaultdict(list)
            for r in g:
                people[r["person"]].append(r["output"])
            summary.append(
                dict(
                    dataset=ds,
                    fold=f,
                    arm=a,
                    slice=sl,
                    metric="later_rest_flag",
                    value=mean([mean(v) for v in people.values()]),
                    pooled=mean([r["output"] for r in g]),
                    windows=len(g),
                    people=len(people),
                )
            )
    failures = []
    if not movie:
        baseline = {
            (r["dataset"], r["person"], r["target"], r["fold"]): r["output"]
            for r in dec
            if r["arm"] == "early"
        }
        for (ds, f, arm, sl), g in groups.items():
            diffs = defaultdict(list)
            for r in g:
                v = baseline.get((ds, r["person"], r["target"], f))
                if v is not None and r["output"] is not None:
                    diffs[r["person"]].append(r["output"] - v)
            summary.append(
                dict(
                    dataset=ds,
                    fold=f,
                    arm=arm,
                    slice=sl,
                    metric="paired_neutral_flag_delta",
                    **paired({p: mean(v) for p, v in diffs.items()}, cfg["draws"], cfg["seed"]),
                )
            )
        if cfg.get("historical"):
            for ds, n, early, recent in (("phys", 568, 122, 35), ("emp", 135, 43, 16)):
                for arm, expected in (("early", early), ("C", recent)):
                    vals = groups[(ds, 1, arm, "all")]
                    if (
                        len(vals),
                        sum(r["output"] is not None for r in vals),
                        sum(r["output"] == 1 for r in vals),
                    ) != (n, n, expected):
                        failures.append(ds + "_" + arm)
    return dict(
        splits=[
            dict(dataset=d, person=p, session="1", role="transfer", fold=f)
            for d, p, f in sorted(ss)
        ],
        arms=[
            dict(
                arm=a,
                channels="study-specific wrist mapping",
                comparator="archived",
                rule=a,
                reference="study baseline",
                deadline=cfg["clock"],
            )
            for a in sorted({r["arm"] for r in dec})
        ],
        decisions=dec,
        summary=summary,
        details=dict(pairs=details),
        verification=dict(failures=failures, historical_fold=1, repeated_folds="same people"),
        disposition="inconclusive",
    )
