"""Affect calibration and abstention. No held-person labels are arguments to predict."""

import math
from collections import defaultdict

import numpy as np

from .protocol import mean

D_GRID = np.log([0.5, 1 / 1.5, 1, 1.5, 2])


def margins(prob):
    p = np.asarray(prob, float)
    if (
        p.shape != (3,)
        or (p <= 0).any()
        or not np.isfinite(p).all()
        or not np.isclose(p.sum(), 1, atol=1e-5)
    ):
        raise ValueError("invalid neutral/stress/amusement probabilities")
    return float(np.log(p[2]) - np.log(p[0])), float(np.log(p[2]) - np.log(p[1])), int(p.argmax())


def enroll(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["person"], r["session"]].append(r)
    enriched = []
    for group in groups.values():
        refs = {}
        ends = {}
        curves = {}
        for phase in ("early", "recent"):
            own = sorted((r for r in group if r["phase"] == phase), key=lambda r: r["end"])
            if (
                len(own) == 3
                and all(b["end"] - a["end"] == 30 for a, b in zip(own, own[1:]))
                and all(r.get("p") is not None for r in own)
            ):
                refs[phase] = np.median([margins(r["p"])[0] for r in own])
                ends[phase] = own[-1]["end"]
                curves[phase] = np.array(
                    [[r["motion"], r.get("missing", 0), *r.get("trajectory", [])] for r in own]
                )
        for r in group:
            if r["phase"] != "test":
                continue
            if any(r["end"] - 30 < t for t in ends.values()):
                raise ValueError("target overlaps enrollment")
            if r.get("p") is None:
                enriched.append(
                    {**r, "missing_reason": "unavailable", "refs": refs, "curves": curves}
                )
                continue
            a, b, arg = margins(r["p"])
            enriched.append({**r, "a": a, "b": b, "arg": arg, "refs": refs, "curves": curves})
    return enriched


def rates(rows, flag, cls):
    per = defaultdict(list)
    for r, f in zip(rows, flag, strict=True):
        if r["label"] == cls:
            per[r["person"]].append(int(f))
    return (mean([v for g in per.values() for v in g]), mean([mean(g) for g in per.values()]))


def eligible(r, mode, d):
    if mode == "none":
        return True
    if mode == "margin":
        return r["b"] > d
    if mode == "soft":
        return np.log(r["p"][1] / max(r["p"][0], r["p"][2])) <= np.log(1.5)
    return r["arg"] != 1


def flags(rows, ref, cut, mode="original", d=0):
    return [
        ref in r["refs"] and "a" in r and eligible(r, mode, d) and r["a"] - r["refs"][ref] > cut
        for r in rows
    ]


def threshold(rows, ref, mode, d, budget):
    """Threshold at the first feasible strict order statistic, including no alerts."""
    score = sorted(
        {
            r["a"] - r["refs"][ref]
            for r in rows
            if ref in r["refs"] and "a" in r and eligible(r, mode, d)
        }
    )
    if not score:
        return math.inf

    def ok(c):
        ff = flags(rows, ref, c, mode, d)
        for cls, limits in budget.items():
            if any(v is None or v > cap + 1e-12 for v, cap in zip(rates(rows, ff, cls), limits)):
                return False
        return True

    seq = [float(np.nextafter(score[0], -np.inf)), *score]
    lo = 0
    hi = len(seq)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(seq[mid]):
            hi = mid
        else:
            lo = mid + 1
    return seq[lo] if lo < len(seq) else math.inf


def budgets(rows, base):
    caps = {}
    for cls in (0, 1):
        p, q = rates(rows, base, cls)
        caps[cls] = [min(0.1, p or 0), min(0.1, q or 0)] if cls == 0 else [p or 0, q or 0]
    return caps


def choose_d(oof):
    if not oof or any(
        r.get("model_fit_ids") is None or r["person"] in r["model_fit_ids"] for r in oof
    ):
        raise ValueError("training margins must be predicted out of person")
    c0 = threshold(oof, "recent", "original", 0, {0: [0.1, 0.1]})
    budget = budgets(oof, flags(oof, "recent", c0))
    options = []
    for d in D_GRID:
        cut = threshold(oof, "recent", "margin", d, budget)
        ff = flags(oof, "recent", cut, "margin", d)
        rates_by = [rates(oof, ff, c)[1] for c in (2, 1, 0)]
        if any(v is None for v in rates_by):
            raise ValueError("selection needs all classes")
        joy, stress, neutral = rates_by
        options.append(((-joy, stress, neutral, round(abs(d), 12), -d), d))
    return float(min(options)[1])


def calibrate(train, cal, frozen=None):
    cuts = {r: threshold(cal, r, "original", 0, {0: [0.1, 0.1]}) for r in ("early", "recent")}
    if frozen:
        cuts.update(frozen)
    base = flags(cal, "recent", cuts["recent"])
    budget = budgets(cal, base)
    all_training_classes = {r["label"] for r in train} >= {0, 1, 2}
    d = choose_d(train) if all_training_classes else 0.0
    cuts["retuned"] = threshold(cal, "recent", "original", 0, budget)
    cuts["two_margin"] = (
        threshold(cal, "recent", "margin", d, budget) if all_training_classes else math.inf
    )
    rotation = {}
    for p in sorted({r["person"] for r in cal}):
        sub = [r for r in cal if r["person"] != p]
        rotation[p] = threshold(sub, "recent", "original", 0, {0: [0.1, 0.1]})
    cuts["conservative"] = max([cuts["recent"], *rotation.values()])
    return cuts, d, rotation, not any(flags(cal, "recent", cuts["two_margin"], "margin", d))


def readiness(train, cal):
    def curves(rows):
        by = {}
        for r in rows:
            c = r["curves"]
            if "early" in c and "recent" in c:
                by[(r["person"], r["session"])] = c["recent"] - c["early"].mean(axis=0)
        return list(by.values())

    ts = curves(train)
    if not ts:
        return None
    center = np.median(ts, axis=0)
    scale = np.maximum(np.median(abs(np.asarray(ts) - center), axis=0), 0.1)
    cs = curves(cal)
    limits = [
        float(
            np.quantile(
                [np.sqrt(np.mean(((c[:k] - center[:k]) / scale[:k]) ** 2)) for c in cs], 0.9
            )
        )
        if cs
        else 0
        for k in (1, 2, 3)
    ]
    return dict(
        center=center.tolist(), scale=scale.tolist(), limit=limits[-1], prefix_limits=limits
    )


def prefix_readiness(curves, ready):
    if ready is None or "early" not in curves or "recent" not in curves:
        return []
    trajectory = curves["recent"] - curves["early"].mean(0)
    out = []
    for k, limit in enumerate(ready["prefix_limits"], 1):
        value = float(
            np.sqrt(np.mean(((trajectory[:k] - ready["center"][:k]) / ready["scale"][:k]) ** 2))
        )
        out.append(dict(elapsed_s=30 * k, score=value, accepted=value <= limit))
    return out


def choose_reference(row, rule, ready, fallback):
    ref = row["refs"]
    curves = row["curves"]
    accept = "early" in ref and "recent" in ref
    if accept and rule == "quality":
        accept = bool(
            np.all(curves["recent"][:, 0] <= 0.5) and np.all(curves["recent"][:, 1] <= 0.05)
        )
    if accept and rule == "trajectory":
        accept = ready is not None and "early" in curves
        if accept:
            curve = curves["recent"] - curves["early"].mean(0)
            accept = (
                np.sqrt(np.mean(((curve - ready["center"]) / ready["scale"]) ** 2))
                <= ready["limit"]
            )
    if accept:
        return "recent"
    return "early" if fallback and "early" in ref else None


def classify(r, ref, cut, mode="original", d=0):
    if not ref or ref not in r["refs"] or "a" not in r:
        return None
    if eligible(r, mode, d) and r["a"] - r["refs"][ref] > cut:
        return 2
    return 1 if r["arg"] == 1 else 0
