"""Apply the selected fold-specific encoder, reference and rule on external wrist data."""

from collections import defaultdict
from contextlib import nullcontext

import numpy as np

from . import affect
from .assets import final_stage, kit_modules
from .protocol import unique
from .representation import cnn_forward, pair_predict

RULES = ("recent", "retuned", "conservative", "softened", "two_margin", "quality", "trajectory")


def selection(lock, representation, rule):
    available = {s["representation"] for s in lock["folds"]}
    if representation is None:
        if len(available) != 1:
            raise ValueError("select one representation from the multi-encoder lock")
        representation = next(iter(available))
    if representation not in available or rule not in RULES:
        raise ValueError("unsupported external representation or rule")
    chosen = unique([s for s in lock["folds"] if s["representation"] == representation], ("fold",))
    if (1,) not in chosen:
        raise ValueError("external evaluation requires the locked primary fold 1")
    return chosen


def probability(row, spec):
    rep = spec["representation"]
    if rep == "frozen":
        return row.get("p")
    if rep == "cnn" and row.get("wave") is not None:
        return cnn_forward(spec["encoder"], row["wave"], 22)[0]
    if rep in ("c", "phys") and row.get(rep) is not None:
        return pair_predict(spec["encoder"], row)
    return None


def apply_group(rows, spec, rule, fallback):
    rep = spec["representation"]
    arm = ("fallback_" if fallback else "") + ("" if rep == "frozen" else rep + "_") + rule
    refs, curves = {}, {}
    last = None
    for tag in ("early", "recent"):
        anchors = sorted(
            (r for r in rows if r.get("early_anchor" if tag == "early" else "anchor")),
            key=lambda r: r["end"],
        )
        if len(anchors) != 3 or any(
            not np.isclose(b["end"] - a["end"], 30, rtol=0, atol=1e-6)
            for a, b in zip(anchors, anchors[1:])
        ):
            continue
        last = max(last or anchors[-1]["end"], anchors[-1]["end"])
        probs = [probability(r, spec) for r in anchors]
        if all(v is not None for v in probs):
            refs[tag] = float(np.median([affect.margins(p)[0] for p in probs]))
        if all(r.get("trajectory") is not None and r.get("motion") is not None for r in anchors):
            curves[tag] = np.array(
                [[r["motion"], r.get("missing", 0), *r["trajectory"]] for r in anchors]
            )
    early_required = any("early_anchor" in r for r in rows)
    ref = (
        "recent"
        if "recent" in refs and ("early" in refs or not early_required)
        else "early"
        if fallback and "early" in refs
        else None
    )
    if rule in ("quality", "trajectory"):
        gate_refs = {k: v for k, v in refs.items() if k in curves}
        ref = affect.choose_reference(
            {"curves": curves, "refs": gate_refs}, rule, spec["readiness"], fallback
        )
    for r in rows:
        if r["anchor"] or r["phase"] in ("baseline", "rest1"):
            continue
        p = probability(r, spec)
        score = flag = None
        if last is not None and r["end"] - 30 < last - 1e-6:
            reason = "overlaps_enrollment"
        elif p is None:
            reason = "missing_locked_representation_input"
        elif ref is None:
            reason = (
                rule + "_rejected"
                if rule in ("quality", "trajectory") and {"early", "recent"} <= refs.keys()
                else "incomplete_enrollment"
            )
        else:
            reason = ""
            cut_name = (
                "early"
                if ref == "early"
                else rule
                if rule in ("retuned", "two_margin", "conservative")
                else "recent"
            )
            cut = spec["cuts"][cut_name]
            cut = np.inf if cut == "no_alert" else cut
            a, b, arg = affect.margins(p)
            mode = (
                "margin"
                if ref == "recent" and rule == "two_margin"
                else "soft"
                if ref == "recent" and rule == "softened"
                else "original"
            )
            rec = dict(a=a, b=b, arg=arg, p=p, refs=refs)
            flag = int(affect.classify(rec, ref, cut, mode, spec["d"]) == 2)
            score = min(a - refs[ref] - cut, b - spec["d"]) if mode == "margin" else a - refs[ref]
            if not np.isfinite(score):
                score = None
        fields = {k: v for k, v in r.items() if k not in ("wave", "c", "phys", "p", "trajectory")}
        yield {
            **fields,
            "arm": arm,
            "flag": flag,
            "score": score,
            "reason": reason,
            "reference_source": ref,
            "representation": rep,
            "rule": rule,
        }


def apply(records, lock, representation=None, rule="two_margin", fallback=False):
    specs = selection(lock, representation, rule)
    groups = defaultdict(list)
    for r in records:
        groups[r["dataset"], r["person"], r["session"], r["fold"]].append(r)
    for (*_, fold), rows in groups.items():
        yield from apply_group(rows, specs[(fold,)], rule, fallback)


def archived(inputs, lock, representation, rule, fallback, film=False):
    from .public_wrist import publisher, session

    specs = selection(lock, representation, rule)
    rep = next(iter(specs.values()))["representation"]
    with final_stage(inputs["kit"]) as root, kit_modules(root) as c:
        from external_eval import read_external

        for ds in (
            ["emo"] if film else ["phys", "emp", "emp_decimal", "emp_tminus15", "emp_tplus15"]
        ):
            m, z = c.load(ds) if ds == "phys" else read_external(ds)
            if ds == "phys":
                m, _, anchors = c.setup(m, z, False)
            native = rep == "cnn" or (rep == "phys" and ds != "phys")
            source = "emp" if ds.startswith("emp") else ds
            if native and source + "_zip" not in inputs:
                raise ValueError("selected encoder requires the publisher input " + source + "_zip")
            opened = publisher(inputs[source + "_zip"], source) if native else nullcontext(None)
            with opened as archive:
                for p, ix in m.groupby("subject", sort=False).groups.items():
                    ix = list(ix)
                    early = set(
                        anchors[p][1]
                        if ds == "phys"
                        else [i for i in ix if m.at[i, "phase"] == "baseline"][:3]
                    )
                    recent = set(
                        anchors[p][2]
                        if ds == "phys"
                        else early
                        if film
                        else [i for i in ix if m.at[i, "phase"] == "rest1" and m.at[i, "slot"] < 3]
                    )
                    ids = [
                        i
                        for i in ix
                        if i in early
                        or i in recent
                        or (
                            m.at[i, "phase"] not in ("rest1", "baseline")
                            and (ds != "phys" or (m.at[i, "post"] and m.at[i, "family"] == "rest"))
                        )
                    ]
                    prefix = session(archive, ds, p) if native else None
                    waves = {i: prefix(m.at[i, "end"]) for i in ids} if native else {}
                    quiet = (
                        np.nanmedian(z["variables"][sorted(early)], axis=0)
                        if len(early) == 3
                        else None
                    )
                    for (fold,), spec in specs.items():
                        mod = c.model(fold)
                        features = c.tabular([z["rows"][i] for i in ids], mod["mean"], mod["std"])
                        probs = (
                            mod["C"].predict_proba(features).astype("f4")
                            if rep == "frozen"
                            else None
                        )
                        rows = []
                        for j, i in enumerate(ids):
                            v = m.iloc[i]
                            feat = np.nan_to_num(features[j])
                            full = None
                            if rep == "phys":
                                if ds == "phys":
                                    full = np.r_[feat, z["nat"][i], z["dev"][i]]
                                elif waves[i] is not None and quiet is not None:
                                    full = np.r_[
                                        feat,
                                        c.native_features(list(waves[i].values())),
                                        z["variables"][i] - quiet,
                                    ]
                            rows.append(
                                dict(
                                    dataset=ds,
                                    person=p,
                                    session="1",
                                    fold=fold,
                                    end=v.end,
                                    phase=v.phase,
                                    slot=v.get("slot", v.end),
                                    early_anchor=i in early,
                                    anchor=i in recent,
                                    p=probs[j] if probs is not None else None,
                                    c=feat,
                                    phys=np.nan_to_num(full) if full is not None else None,
                                    wave=waves.get(i),
                                    trajectory=np.nan_to_num(z["variables"][i]),
                                    motion=z["motion"][i],
                                    film=v.get("film"),
                                    arousal=v.get("arousal"),
                                    rating=v.get("valence"),
                                    position=v.get("position"),
                                )
                            )
                        yield from apply_group(rows, spec, rule, fallback)
