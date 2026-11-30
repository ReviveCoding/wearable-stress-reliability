import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import affect as a
from .assets import final_stage, kit_modules
from .protocol import decision, mean, paired, target, unique, validate_splits
from .representation import cnn_forward, fit_cnn, fit_pair, motion_pairs, pair_predict

CELLS = ("early_early", "early_recent", "recent_early", "recent_recent")


def archived(cfg, inputs):
    with final_stage(inputs["kit"]) as root, kit_modules(root) as common:
        import correction
        import external_eval

        m, z = common.load("wesad")
        m, _, anchors = common.setup(m, z, True)
        _, specs, early = external_eval.frozen()
        waves = {}
        clock = {}
        if cfg["task"] == "stress-episodes":
            manifest = json.loads(
                (common.EVID / "inputs/Replay/final/source_manifest.json").read_bytes()
            )
            origins = {r["subject"]: r["chest_origin_index"] for r in manifest}
            if len(origins) != len(manifest) or set(origins) != set(m.subject):
                raise ValueError(
                    "WESAD chest origins must cover each feature-table participant exactly once"
                )
            if any(type(origin) is not int or origin < 0 for origin in origins.values()):
                raise ValueError("Invalid raw chest origin sample")
            clock["chest_origin_samples"] = origins
        if cfg["task"] == "affect-cnn":
            import hashlib
            from tempfile import TemporaryDirectory

            from alignment import read_channels

            from .representation import RATES

            meta = json.loads(
                (common.EVID / "inputs/Replay/final/source_manifest.json").read_text()
            )
            with TemporaryDirectory() as tmp, ZipFile(inputs["public_zip"]) as zpub:
                for rec in meta:
                    p = rec["subject"]
                    names = [n for n in zpub.namelist() if Path(n).name == p + "_E4_Data.zip"]
                    if len(names) != 1:
                        raise ValueError("missing or ambiguous raw E4 member")
                    raw = zpub.read(names[0])
                    if hashlib.sha256(raw).hexdigest() != rec["_E4_Data.zip_sha256"]:
                        raise ValueError("E4 source mismatch")
                    path = Path(tmp) / "e4.zip"
                    path.write_bytes(raw)
                    arr = read_channels(path)
                    for i in m.index[m.subject == p]:
                        start = round(rec["header_delta_s"] + m.at[i, "end"] - 30)
                        waves[i] = {
                            ch: ar[start * hz : (start + 22) * hz]
                            for (ch, hz), ar in zip(RATES.items(), arr)
                        }
        for f, roles in enumerate(common.ROLES, 1):
            if [len(set(roles[k])) for k in ("train", "calibration", "test")] != [9, 3, 3]:
                raise ValueError("invalid archived 9/3/3 fold")
            if len(set().union(*(set(roles[k]) for k in ("train", "calibration", "test")))) != 15:
                raise ValueError("archived participant roles overlap")
            mod = common.model(f)
            pr = common.prob(mod, z)
            cp = common.matrix(z, mod["mean"], mod["std"])
            source = pr.copy()
            fit_ids = {}
            inner_features = {}
            if cfg["task"] in ("affect-rules", "affect-representation", "affect-cnn"):
                for person in roles["train"]:
                    members = [p for p in roles["train"] if p != person]
                    inner = common.learn(m, z, members, mod["C"])
                    if cfg["task"] == "affect-representation":
                        inner_features[person] = common.matrix(z, inner["mean"], inner["std"])
                    ix = m.subject == person
                    source[ix] = common.prob(inner, z)[ix]
                    fit_ids[person] = members
            signed = {}
            if cfg["task"] == "affect-rules":
                for arm in ("signed", "combined"):
                    signed[arm] = correction.application(m, z, anchors, pr, specs[f - 1], arm)[0]
            rows = []
            for p, (ix, first, last, orig) in anchors.items():
                role = next(k for k, v in roles.items() if p in v)
                for i in ix:
                    phase = (
                        "early"
                        if i in first
                        else "recent"
                        if i in last
                        else "test"
                        if m.at[i, "post"]
                        else "unused"
                    )
                    if phase == "unused":
                        continue
                    r = dict(
                        source_index=i,
                        person=p,
                        session="1",
                        end=float(m.at[i, "end"]),
                        label=int(m.at[i, "label"]),
                        phase=phase,
                        p=source[i] if role == "train" else pr[i],
                        role=role,
                        model_fit_ids=fit_ids.get(p, roles["train"]),
                        motion=float(z["motion"][i]),
                        trajectory=np.nan_to_num(z["variables"][i]).tolist(),
                        missing=0,
                        c=np.nan_to_num(cp[0][i]).tolist(),
                        phys=np.nan_to_num(cp[1][i]).tolist(),
                        legacy={arm: bool(v[i]) for arm, v in signed.items()},
                    )
                    if waves:
                        r["wave"] = waves[i]
                    rows.append(r)
            from .assets import read_csv

            diag = root / "out/split_diagnosis.csv"
            yield dict(
                **clock,
                fold=f,
                rows=rows,
                inner_features=inner_features,
                cuts=dict(early=early[f], recent=specs[f - 1]["cuts"]["C"]),
                archived_split_diagnosis=read_csv(diag)
                if f == 1 and diag.is_file() and cfg["task"] == "affect-cells"
                else [],
            )


def input_folds(cfg, inputs):
    if cfg["adapter"] == "json":
        yield from json.loads(Path(inputs["registry"]).read_text())["folds"]
    else:
        yield from archived(cfg, inputs)


def train_rep(rows, kind, seed):
    fit = [r for r in rows if r["phase"] == "test" and r.get("label") is not None]
    if kind == "cnn":
        return fit_cnn(fit, seed)
    return fit_pair(fit, kind)


def rep_probs(model, r):
    return (
        cnn_forward(model, r["wave"], r.get("cutoff", 22))[0]
        if model["kind"] == "causal_multirate"
        else pair_predict(model, r)
    )


def scoring_stats(decisions):
    out = []
    table = {}
    groups = defaultdict(list)
    for r in decisions:
        groups[r["arm"]].append(r)
    for arm, g in groups.items():
        persons = {r["person"] for r in g}
        issued = [r for r in g if r["output"] is not None]
        tp = sum(r["label"] == 2 and r["output"] == 2 for r in g)
        alerts = sum(r["output"] == 2 and r["label"] is not None for r in g)
        reach = sum(
            any(r["output"] == r["label"] == 2 for r in g if r["person"] == p) for p in persons
        )
        mat = np.zeros((3, 3))
        for r in issued:
            if r["label"] in (0, 1, 2):
                mat[r["label"], r["output"]] += 1
        denom = mat.sum(0) + mat.sum(1)
        for cls in range(3):
            v = {
                p: mean([r["output"] == 2 for r in g if r["person"] == p and r["label"] == cls])
                for p in persons
            }
            table[(arm, cls)] = v
            out.append(
                dict(
                    arm=arm,
                    metric=["neutral_flag", "stress_flag", "amusement_system_recall"][cls],
                    value=mean(v.values()),
                    pooled=mean([r["output"] == 2 for r in g if r["label"] == cls]),
                    n=sum(r["label"] == cls for r in g),
                    flags=sum(r["label"] == cls and r["output"] == 2 for r in g),
                )
            )
        out.append(
            dict(
                arm=arm,
                metric="issued_macro_f1",
                value=np.mean(np.divide(2 * np.diag(mat), denom, out=np.zeros(3), where=denom > 0))
                if mat.sum()
                else None,
                precision=tp / alerts if alerts else None,
                unknown_label_alerts=sum(r["output"] == 2 and r["label"] is None for r in g),
                reach=reach,
                planned=len(g),
                issued=len(issued),
            )
        )
    return out, table


def run(cfg, inputs):
    task = cfg["task"]
    decisions = []
    splits = []
    locks = []
    rotation = []
    oracle = []
    checks = []
    reg = {}
    split_history = []
    time_checks = []
    matched_rank = []
    for fold in input_folds(cfg, inputs):
        split_history.extend(fold.get("archived_split_diagnosis", []))
        f = fold["fold"]
        rows = fold["rows"]
        unique(rows, ("person", "session", "end"))
        if cfg.get("held_films"):
            held = set(cfg.get("test_films", []))
            if not held or any(not r.get("stimulus") for r in rows if r["phase"] == "test"):
                raise ValueError("held-film analysis needs independently registered film IDs")
            rows = [
                r
                for r in rows
                if r["phase"] != "test"
                or (r["stimulus"] in held) == (r["role"] in ("test", "confirmation"))
            ]
            validate_splits([{**r, "fold": f} for r in rows if r["phase"] == "test"], True)
        ss = [
            dict(dataset=cfg["dataset"], fold=f, **dict(zip(("person", "session", "role"), key)))
            for key in sorted({(r["person"], r["session"], r["role"]) for r in rows})
        ]
        validate_splits([{**r, "fold": f} for r in rows])
        validate_splits(ss)
        splits.extend(ss)
        representations = ["frozen"] + (
            ["c", "phys"]
            if task == "affect-representation"
            else ["cnn"]
            if task == "affect-cnn"
            else []
        )
        for rep in representations:
            rs = rows
            encoder = None
            if rep != "frozen":
                source = [r for r in rows if r["role"] == "train"]
                encoder = train_rep(source, rep, cfg["seed"])
                oof_probs = {}
                training_people = sorted({r["person"] for r in source})
                for p in training_people:
                    local = source
                    if rep in ("c", "phys") and p in fold.get("inner_features", {}):
                        matrix = fold["inner_features"][p][int(rep == "phys")]
                        local = [
                            {**r, rep: np.nan_to_num(matrix[r["source_index"]])} for r in source
                        ]
                    inner_encoder = train_rep(
                        [r for r in local if r["person"] != p], rep, cfg["seed"]
                    )
                    for r in local:
                        if r["person"] == p:
                            oof_probs[p, r["session"], r["end"]] = rep_probs(inner_encoder, r)
                rs = [
                    {
                        **r,
                        "p": oof_probs[r["person"], r["session"], r["end"]]
                        if r["role"] == "train"
                        else rep_probs(encoder, r),
                        "model_fit_ids": [
                            p for p in training_people if r["role"] != "train" or p != r["person"]
                        ],
                    }
                    for r in rows
                ]
            enrolled = a.enroll(rs)
            train, cal, test = (
                [r for r in enrolled if r["role"] == k] for k in ("train", "calibration", "test")
            )
            if not cal or not test:
                raise ValueError("separate calibration and test registries required")
            fixed = fold.get("cuts") if rep == "frozen" else None
            if task == "affect-cells":
                cuts = {
                    ref: a.threshold(cal, ref, "original", 0, {0: [0.1, 0.1]})
                    for ref in ("early", "recent")
                }
                cuts.update(fixed or {})
                rot = {
                    p: a.threshold(
                        [r for r in cal if r["person"] != p],
                        "recent",
                        "original",
                        0,
                        {0: [0.1, 0.1]},
                    )
                    for p in {r["person"] for r in cal}
                }
                d = 0
                degenerate = False
            else:
                cuts, d, rot, degenerate = a.calibrate(train, cal, fixed)
            ready = a.readiness(train, cal)
            spec = {k: (*k.split("_"), "original") for k in CELLS}
            if task != "affect-cells":
                spec.update(
                    retuned=("recent", "retuned", "original"),
                    softened=("recent", "recent", "soft"),
                    no_veto=("recent", "recent", "none"),
                    two_margin=("recent", "two_margin", "margin"),
                    conservative=("recent", "conservative", "original"),
                )
                for mode in ("quality", "trajectory"):
                    for fb in (False, True):
                        spec[mode + ("_fallback" if fb else "_strict")] = (
                            mode,
                            "recent",
                            "original",
                        )
                if any(r.get("legacy") for r in test) and rep == "frozen":
                    spec.update(
                        signed=("recent", "recent", "signed"),
                        combined=("recent", "recent", "combined"),
                    )
            for p, c in sorted(rot.items()):
                fl = a.flags(test, "recent", c)
                orig = a.flags(test, "recent", cuts["recent"])
                rotation.append(
                    dict(
                        fold=f,
                        representation=rep,
                        deleted=p,
                        cut=c,
                        changed=sum(x != y for x, y in zip(fl, orig)),
                        reached=len(
                            {r["person"] for r, v in zip(test, fl) if v and r["label"] == 2}
                        ),
                    )
                )
            for r in test:
                row = target(
                    cfg["dataset"],
                    r["person"],
                    r["session"],
                    r["end"],
                    r["end"] - 30,
                    acquisition_end=r["end"] - 30 + (r.get("cutoff", 22) if rep == "cnn" else 22),
                    acquisition_limit=r["end"] - 8,
                    label=r.get("label"),
                    label_source="protocol",
                    fold=f,
                    device="wrist",
                    clock=cfg["clock"],
                    block=r.get("block", "test"),
                    stimulus=r.get("stimulus"),
                    source=cfg["adapter"],
                )
                for arm, (ref, cut, mode) in spec.items():
                    used = (
                        a.choose_reference(r, ref, ready, arm.endswith("_fallback"))
                        if ref in ("quality", "trajectory")
                        else ref
                    )
                    threshold = (
                        cuts["early"]
                        if used == "early" and ref in ("trajectory", "quality")
                        else cuts[cut]
                    )
                    val = a.classify(r, used, threshold, mode, d)
                    if mode in ("signed", "combined") and val is not None:
                        val = 2 if r["legacy"][mode] else 1 if r["arg"] == 1 else 0
                    name = arm if rep == "frozen" else rep + "_" + arm
                    reg[name] = dict(
                        arm=name,
                        channels="BVP EDA TEMP ACC",
                        comparator="recent_recent",
                        reference=ref,
                        rule=mode,
                        deadline="target end; first 22 s",
                    )
                    reason = ""
                    if val is None:
                        if "a" not in r:
                            reason = "missing_test_signal"
                        elif (
                            ref in ("quality", "trajectory")
                            and {"early", "recent"} <= r["refs"].keys()
                        ):
                            reason = ref + "_rejected"
                        else:
                            reason = "incomplete_enrollment"
                    decisions.append(
                        decision(
                            row,
                            name,
                            val,
                            reason=reason,
                            technical_available=reason
                            not in ("missing_test_signal", "incomplete_enrollment"),
                            abstention=reason in ("quality_rejected", "trajectory_rejected"),
                            reference_source=used,
                            cutoff=threshold,
                            stress_margin=r.get("b"),
                            fallback=used == "early" and ref in ("quality", "trajectory"),
                            readiness_prefix=a.prefix_readiness(r["curves"], ready)
                            if ref == "trajectory"
                            else None,
                            anchor_duration_s=90,
                            used_windows=3 if used in r["refs"] else 0,
                            enrolled_native_samples_per_anchor={
                                "BVP": 4224,
                                "EDA": 264,
                                "TEMP": 264,
                                "ACC": 2112,
                            }
                            if used in r["refs"]
                            else {},
                        )
                    )
            from .affect_diagnostics import diagnostics, time_diagnostic

            if rep == "frozen" and task == "affect-representation":
                time_checks.extend(dict(fold=f, **v) for v in time_diagnostic(train, test))
            if task in ("affect-representation", "affect-cnn"):
                for other in (0, 1):
                    for blocked in (False, True):
                        pairs = motion_pairs(test, other, match_time=blocked)
                        concord = defaultdict(list)
                        for u, v, _ in pairs:
                            score = "b" if other == 1 else "a"
                            if score in u and score in v:
                                concord[u["person"]].append(
                                    float(u[score] > v[score]) + 0.5 * (u[score] == v[score])
                                )
                        matched_rank.append(
                            dict(
                                fold=f,
                                representation=rep,
                                comparison=other,
                                blocked=blocked,
                                n=len(pairs),
                                person_concordance=mean([mean(vals) for vals in concord.values()]),
                            )
                        )
            oracle.extend(
                dict(fold=f, representation=rep, **r) for r in diagnostics(test, cuts["recent"])
            )
            locks.append(
                dict(
                    fold=f,
                    representation=rep,
                    encoder=encoder,
                    train_ids=sorted({r["person"] for r in train}),
                    source_ids=sorted({r["person"] for r in rows}),
                    calibration_ids=sorted({r["person"] for r in cal}),
                    cuts={k: float(v) if np.isfinite(v) else "no_alert" for k, v in cuts.items()},
                    d=d,
                    readiness=ready,
                    degenerate=degenerate,
                )
            )
    summary, table = scoring_stats(decisions)
    for cls in (0, 1, 2):
        for name, coeff in (
            ("reference_at_early", [(-1, "early_early"), (1, "recent_early")]),
            ("cutoff_at_recent", [(-1, "recent_early"), (1, "recent_recent")]),
            (
                "interaction",
                [
                    (1, "recent_recent"),
                    (-1, "recent_early"),
                    (-1, "early_recent"),
                    (1, "early_early"),
                ],
            ),
        ):
            values = {}
            for p in table.get(("recent_recent", cls), {}):
                terms = [table[(k, cls)][p] for _, k in coeff]
                if None not in terms:
                    values[p] = sum(b * v for (b, _), v in zip(coeff, terms))
            summary.append(
                dict(
                    arm=name,
                    metric="class_" + str(cls),
                    **paired(values, cfg["draws"], cfg["seed"]),
                )
            )
    if cfg.get("historical"):
        scores = [
            (r["n"], r["flags"]) for r in summary if r["arm"] == "recent_recent" and "flags" in r
        ]
        if scores != [(439, 28), (321, 28), (172, 52)]:
            checks.append("recent C frozen counts")
    return dict(
        splits=splits,
        decisions=decisions,
        arms=list(reg.values()),
        summary=summary,
        details=dict(
            calibration_rotation=rotation,
            held_label_ceiling=oracle,
            historical_split_diagnosis=split_history,
            time_only=time_checks,
            matched_rank=matched_rank,
        ),
        verification=dict(
            failures=checks, split_roles="disjoint", refit_sensitivity="calibration_rotation.csv"
        ),
        lock=dict(schema="g5-affect-v1", dataset=cfg["dataset"], folds=locks),
        disposition="inconclusive" if checks else "retain baseline",
    )
