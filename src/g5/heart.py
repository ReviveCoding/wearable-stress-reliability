"""Causal wrist estimators, person-weighted offsets, peak tracking and band controls."""

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.signal import detrend, find_peaks

from .protocol import mean, unique

FREQ = np.fft.rfftfreq(2048, 1 / 64)
BIASES = ("past_mean", "quality")
BASE = ("single8", "past_mean", "past_median", "single12", "past_mean_bias")
EXTRA = (
    "quality",
    "quality_bias",
    "quality_shuffled",
    "top1",
    "top3_fixed",
    "top3_bvp",
    "top3_acc",
    "global_shift",
    "directional",
    "expanded_point",
    "expanded_corrected",
    "persistence",
    "recovery",
    "direct_residual",
    "recovery_residual",
)
BANDS = ("symmetric", "translated", "fraction", "adaptive", "shrunk")
SELECTABLE = (*BASE, *(a for a in EXTRA if a not in {"quality_shuffled", "global_shift", "top1"}))


def bpm(value):
    if value is None or value == "":
        return None
    value = float(value)
    return value if np.isfinite(value) and value > 0 else None


def join_controls(pulse, controls):
    # Legacy single-wearing archives omit session on both tables. Never infer a
    # match between a labeled visit and a record with no visit identifier.
    has_session = {}

    def index(records):
        for row in records:
            person = row["subject"]
            if has_session.setdefault(person, "session" in row) != ("session" in row):
                raise ValueError("inconsistent session identifiers in HR tables")
            session = row.get("session", "1")
            if session is None or not str(session).strip():
                raise ValueError("missing HR session identifier")
            yield {**row, "session": session, "target_end_s": float(row["target_end_s"])}

    cols = ("subject", "session", "target_end_s")
    native = unique(index(pulse), cols)
    raw_control = unique(index(controls), cols)
    for key in {k[:2] for k in native}:
        original = sorted(t for p, s, t in native if (p, s) == key)
        recorded = sorted(t for p, s, t in raw_control if (p, s) == key)
        if (
            len(original) == len(recorded)
            and original != recorded
            and len({b - a for a, b in zip(original, recorded)}) == 1
        ):
            raise ValueError("12 s source registry has a systematic offset before relabeling")
    for (_, _, t), r in raw_control.items():
        if r.get("support_end") is not None and float(r["support_end"]) != t + 2:
            raise ValueError("12 s support/key mismatch")
    shifted = {(p, s, t + 2): r for (p, s, t), r in raw_control.items()}
    rows = []
    for (person, session, sec), r in native.items():
        control = shifted.get((person, session, sec))
        rows.append(
            dict(
                person=person,
                session=session,
                end=sec,
                y=bpm(r.get("ecg_hr")),
                rapid=float(r["change_bpm_4s"]) >= 5,
                estimates=[bpm(r.get("offset_" + str(i))) for i in (-4, -2, 0)],
                future=[float(r["offset_2"]), float(r["offset_4"])],
                single12=bpm(control.get("center_full12")) if control else None,
                control_source_end=sec - 2 if control else None,
            )
        )
    return rows, [
        dict(person=p, session=s, end=t, reason="control_only")
        for p, s, t in shifted
        if (p, s, t) not in native
    ]


def weights(ids):
    counts = Counter(ids)
    return np.array([1 / counts[p] for p in ids]) / len(counts)


def wmedian(x, w):
    ix = np.argsort(x, kind="stable")
    return float(np.asarray(x)[ix][np.searchsorted(np.cumsum(w[ix]), sum(w) / 2)])


def peaks(signal, hz=64):
    x = np.asarray(signal, float).reshape(-1)
    valid = np.isfinite(x)
    if valid.sum() < len(x) * 0.8 or len(x) < hz * 4:
        return [], [0, 0, valid.mean() if len(x) else 0]
    x = np.interp(np.arange(len(x)), np.flatnonzero(valid), x[valid])
    p = abs(np.fft.rfft(detrend(x) * np.hanning(len(x)), n=2048)) ** 2
    grid = np.fft.rfftfreq(2048, 1 / hz)
    band = (grid >= 0.7) & (grid <= 3.3)
    freq, p = grid[band], p[band]
    if p.max() <= 1e-16:
        return [], [0, 0, valid.mean()]
    loc = find_peaks(p)[0].tolist()
    if p[0] >= p[1]:
        loc.append(0)
    if p[-1] >= p[-2]:
        loc.append(len(p) - 1)
    selected = []
    for j in sorted(loc, key=lambda i: (-p[i], i)):
        if all(abs(freq[j] - freq[k]) >= 0.125 for k in selected):
            selected.append(j)
        if len(selected) == 3:
            break
    result = [
        dict(
            bpm=float(freq[j] * 60),
            power=float(p[j] / p.max()),
            boundary=(j == 0 or j == len(p) - 1),
        )
        for j in selected
    ]
    runner = result[1]["power"] if len(result) > 1 else 0
    return result, [1 - runner, float(p.max() / p.sum()), float(valid.mean())]


def ecg_reference(signal, hz=700):
    """Retrospective scoring only. Reject implausible R-R intervals and noisy beat trains."""
    x = np.asarray(signal, float).ravel()
    if len(x) < 4 * hz or not np.isfinite(x).all():
        return None
    a = detrend(x)
    a = a if np.max(a) >= -np.min(a) else -a
    idx = find_peaks(
        a, distance=int(0.28 * hz), prominence=max(1e-9, 4 * np.median(abs(a - np.median(a))))
    )[0]
    rr = np.diff(idx) / hz
    if len(rr) < 3 or min(rr) < 0.30 or max(rr) > 1.65 or np.std(rr) / np.mean(rr) > 0.25:
        return None
    return float(60 / np.median(rr))


def raw_rows(person, session, bvp, acc, ends):
    bvp = np.asarray(bvp).reshape(-1)
    acc = np.asarray(acc) if acc is not None else None
    history = {}
    last = None
    rest = []
    prev_motion = None
    recovering = False
    for end in sorted(ends):
        if last is None or end - last != 2:
            history = {}
            rest = []
            recovering = False
            prev_motion = None
        last = end
        bins = []
        for t in (end - 4, end - 2, end):
            if t not in history:
                seg = bvp[int((t - 8) * 64) : int(t * 64)] if t >= 8 and t * 64 <= len(bvp) else []
                history[t] = peaks(seg)
            bins.append(history[t])
        history = {t: v for t, v in history.items() if t >= end - 4}
        a = acc[int((end - 8) * 32) : int(end * 32)] if acc is not None and end >= 8 else []
        amp = np.linalg.norm(a, axis=1) if len(a) else []
        acc_available = len(amp) == 8 * 32 and bool(np.isfinite(amp).all())
        motion = float(np.std(amp)) if acc_available else None
        motion_peaks = peaks(amp, 32)[0] if motion is not None else []
        cands = [
            dict(
                p,
                acc=max(
                    (q["power"] * math.exp(-abs(q["bpm"] - p["bpm"]) / 5) for q in motion_peaks),
                    default=0,
                ),
            )
            for p in bins[-1][0]
        ]
        h = [b[0][0]["bpm"] for b in bins if b[0]]
        full = (
            peaks(bvp[int((end - 12) * 64) : int(end * 64)])[0]
            if end >= 12 and end * 64 <= len(bvp)
            else []
        )
        if motion is not None and prev_motion is not None and prev_motion >= 4 > motion:
            recovering = True
        if motion is not None and motion >= 4:
            recovering = False
        yield dict(
            person=person,
            session=session,
            end=end,
            single8=bins[-1][0][0]["bpm"] if bins[-1][0] else None,
            estimates=h if len(h) == 3 else [],
            single12=full[0]["bpm"] if full else None,
            quality=[b[1] for b in bins],
            candidates=cands,
            acc_available=acc_available,
            motion=motion,
            rest=mean(rest[-30:]),
            recovery=recovering,
        )
        if not bins[-1][0]:
            rest = []
            recovering = False
            prev_motion = None
            continue
        if motion is not None and motion < 2 and h and not recovering:
            rest.append(h[-1])
        prev_motion = motion


def quality_mean(h, q, coef):
    if np.all(q == q[:, 0:1, :], axis=(1, 2)).all():
        return h.mean(1)
    z = q @ coef
    e = np.exp(z - z.max(1, keepdims=True))
    out = 0.5 * h.mean(1) + 0.5 * (e * h).sum(1) / e.sum(1)
    return np.where(np.all(q == q[:, 0:1, :], axis=(1, 2)), h.mean(1), out)


def features(r):
    h = np.asarray(r["estimates"])
    avg = h.mean()
    offsets = [p["bpm"] - avg for p in r.get("candidates", [])]
    q = np.asarray(r.get("quality", [[0, 0, 0]] * 3))
    return [
        1,
        h.std(),
        h[-1] - h[0],
        min([0, *offsets]),
        max([0, *offsets]),
        q[-1, 0],
        r.get("motion") or 0,
    ]


def ridge(X, y, w, penalty=1):
    X = np.asarray(X)
    base = np.eye(X.shape[1]) * penalty
    base[0, 0] = 1e-8
    return np.linalg.solve((X.T * w) @ X + base, (X.T * w) @ y)


def gate_band(h, width, fraction):
    return min(h) - width * fraction, max(h) + width * (1 - fraction)


def peak_features(p, previous):
    return [1, p["power"], abs(p["bpm"] - previous) / 20, p.get("acc", 0)]


def union_bands(intervals):
    from .events import union

    parts = union(intervals)
    return dict(
        parts=parts,
        total_width=sum(upper - lower for lower, upper in parts),
        envelope=(parts[0][0], parts[-1][1]) if parts else None,
    )


def coverage_width(miss, w, desired):
    """Training-person weighted width required to attain a prespecified empirical coverage."""
    order = np.argsort(miss, kind="stable")
    k = min(len(order) - 1, np.searchsorted(np.cumsum(w[order]), desired * w.sum()))
    return float(np.asarray(miss)[order[k]])


def fit(rows, rich=False, seed=517, penalty=1):
    rows = [
        r
        for r in rows
        if r.get("single12") is not None
        and np.isfinite(r["single12"])
        and len(r.get("estimates", [])) == 3
        and np.isfinite(np.asarray(r["estimates"], float)).all()
        and r.get("y") is not None
        and (not rich or np.shape(r.get("quality")) == (3, 3))
    ]
    if not rows:
        raise ValueError("no eligible HR training targets")
    h = np.array([r["estimates"] for r in rows])
    y = np.array([r["y"] for r in rows])
    w = weights([r["person"] for r in rows])
    avg = h.mean(1)
    resid = y - avg
    model = dict(
        bias=wmedian(resid, w), train_ids=sorted({r["person"] for r in rows}), fractions={}
    )
    for width in (10, 20, 30):

        def rank(f):
            covered = (h.min(1) - width * f <= y) & (y <= h.max(1) + width * (1 - f))
            return (-round(float(w @ covered), 12), abs(f - 0.5), f)

        model["fractions"][str(width)] = min([0, 0.25, 0.5, 0.75, 1], key=rank)
    # Select widths on training people; retain achieved coverage on held-out people.
    model["matched_coverage"] = {}
    for name, frac in (
        ("symmetric", 0.5),
        ("translated", 0.25),
        ("fraction", model["fractions"]["20"]),
    ):
        low = np.maximum(h.min(1) - y, 0)
        high = np.maximum(y - h.max(1), 0)
        needed = np.maximum(
            low / frac if frac else np.where(low > 0, np.inf, 0),
            high / (1 - frac) if frac != 1 else np.where(high > 0, np.inf, 0),
        )
        width = coverage_width(needed, w, 0.8)
        if np.isfinite(width):
            model["matched_coverage"][name] = [width, frac]
    if not rich:
        return model
    q = np.array([r["quality"] for r in rows])

    def quality_fit(vec):
        def fun(b):
            return float(w @ abs(y - quality_mean(h, vec, b)) + 0.01 * (b @ b))

        return minimize(fun, np.zeros(3), method="Powell", options={"maxiter": 30}).x

    qb = quality_fit(q)
    shuffled = q.copy()
    rng = np.random.default_rng(seed)
    blocks = defaultdict(list)
    for i, r in enumerate(rows):
        blocks[(r["person"], r["session"], int(r["end"] // 60))].append(i)
    for ids in blocks.values():
        shuffled[ids] = q[rng.permutation(ids)]
    model.update(
        quality=qb.tolist(),
        shuffle_quality=quality_fit(shuffled).tolist(),
        quality_bias=wmedian(y - quality_mean(h, q, qb), w),
    )
    X = np.array([features(r) for r in rows])
    for name, labels in (
        ("direct", resid),
        ("lower", np.maximum(h.min(1) - y, 0)),
        ("upper", np.maximum(y - h.max(1), 0)),
    ):
        model[name] = ridge(X, labels, w, penalty).tolist()
    lows = np.maximum(0, np.minimum(-X[:, 3], X @ model["lower"]))
    highs = np.maximum(0, np.minimum(X[:, 4], X @ model["upper"]))

    def interval_loss(s):
        lo = h.min(1) - s * lows
        hi = h.max(1) + s * highs
        return w @ (hi - lo + 10 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)))

    model["shrink"] = min((0, 0.25, 0.5, 0.75, 1), key=interval_loss)
    mid = avg + model["shrink"] * (highs - lows) / 2
    model["after_expand"] = ridge(X, y - mid, w, penalty).tolist()
    for name, shrink in (("adaptive", 1), ("shrunk", model["shrink"])):
        miss = np.maximum.reduce(
            [h.min(1) - shrink * lows - y, y - (h.max(1) + shrink * highs), np.zeros(len(y))]
        )
        model["matched_coverage"][name] = [coverage_width(miss, w, 0.8), None]
    # Previous issued wrist estimate is reset across a gap or a new wearing.
    prev = np.array([r.get("previous", avg[i]) for i, r in enumerate(rows)])
    eligible = np.array(
        [
            r.get("recovery") and r.get("rest") is not None and r.get("previous") is not None
            for r in rows
        ],
        bool,
    )
    rest = np.array([r.get("rest") or 0 for r in rows])

    def path(tau):
        return np.where(eligible, rest + (prev - rest) * np.exp(-2 / tau), avg + model["bias"])

    tau = min((10, 30, 60, 120), key=lambda t: w @ abs(y - path(t)))
    model.update(tau=tau, recovery_coef=ridge(X, y - path(tau), w, penalty).tolist())
    selectors = {}
    for name, dim in (("top3_bvp", 3), ("top3_acc", 4)):
        A = []
        b = []
        pw = []
        for i, r in enumerate(rows):
            if name == "top3_acc" and not has_acc(r):
                continue
            ps = r.get("candidates", [])
            for p in ps:
                A.append(peak_features(p, prev[i])[:dim])
                b.append(-abs(p["bpm"] - y[i]))
                pw.append(w[i] / len(ps))
        selectors[name] = ridge(A, b, np.array(pw), penalty).tolist() if A else None
    model["selectors"] = selectors
    return model


def has_acc(row):
    return row.get(
        "acc_available",
        row.get("motion") is not None and all("acc" in p for p in row.get("candidates", [])),
    )


def current_bpm(row):
    if "single8" in row:
        return bpm(row["single8"])
    history = row.get("estimates", [])
    if len(history) == 3 and bpm(history[-1]) is not None:
        return bpm(history[-1])
    peaks = row.get("candidates", [])
    return bpm(peaks[0]["bpm"]) if peaks else None


def predict(model, r, previous=None):
    estimates = r.get("estimates", [])
    h = np.asarray(estimates, dtype=float)
    triple = len(h) == 3 and np.isfinite(h).all()
    out = {}
    for name, value in (("single8", current_bpm(r)), ("single12", bpm(r.get("single12")))):
        if value is not None and np.isfinite(value):
            out[name] = value
    detail = {}
    avg = float(h.mean()) if triple else None
    prev = previous if previous is not None else avg
    ps = r.get("candidates", [])
    if ps and "quality" in model:
        detail["candidates"] = ps
        if prev is None:
            prev = ps[0]["bpm"]
        out["top1"] = ps[0]["bpm"]
        out["top3_fixed"] = max(ps, key=lambda p: p["power"] - 0.25 * abs(p["bpm"] - prev) / 20)[
            "bpm"
        ]
        for arm, b in model["selectors"].items():
            if b is not None and (arm != "top3_acc" or has_acc(r)):
                scores = [np.dot(peak_features(p, prev)[: len(b)], b) for p in ps]
                detail[arm + "_scores"] = scores
                out[arm] = ps[int(np.argmax(scores))]["bpm"]
    if "quality" in model and previous is not None:
        out["persistence"] = previous
    if not triple:
        return out, detail
    base = avg + model["bias"]
    out.update(past_mean=avg, past_median=float(np.median(h)), past_mean_bias=base)
    detail.update(lo=min(h), hi=max(h))
    for width in (10, 20, 30):
        for name, f in (
            ("symmetric", 0.5),
            ("translated", 0.25),
            ("fraction", model["fractions"][str(width)]),
        ):
            detail[f"{name}_{width}"] = gate_band(h, width, f)
    for name, (width, fraction) in model["matched_coverage"].items():
        if fraction is not None:
            detail[name + "_coverage80"] = gate_band(h, width, fraction)
    if "quality" not in model:
        return out, detail
    out.update(global_shift=base, persistence=prev)
    if np.shape(r.get("quality")) != (3, 3):
        return out, detail
    q = np.array([r["quality"]])
    detail["quality"] = q[0]
    detail["acc_available"] = has_acc(r)
    quality = quality_mean(h[None], q, model["quality"])[0]
    X = np.asarray(features(r))
    prev = avg if previous is None else previous
    recovering = r.get("recovery") and r.get("rest") is not None and previous is not None
    path = r["rest"] + (prev - r["rest"]) * np.exp(-2 / model["tau"]) if recovering else base
    out.update(
        quality=quality,
        quality_bias=quality + model["quality_bias"],
        quality_shuffled=quality_mean(h[None], q, model["shuffle_quality"])[0],
        persistence=prev,
        recovery=path,
        direct_residual=avg + X @ model["direct"],
        recovery_residual=path + X @ model["recovery_coef"] if recovering else base,
        global_shift=base,
        directional=avg + X @ model["direct"],
    )
    detail.update(recovery_eligible=bool(recovering), fallback=not recovering)
    lo = max(0, min(-X[3], X @ model["lower"]))
    hi = max(0, min(X[4], X @ model["upper"]))
    for name, s in (("adaptive", 1), ("shrunk", model["shrink"])):
        lower, upper = min(h) - lo * s, max(h) + hi * s
        detail[name] = (lower, upper)
        extra = model["matched_coverage"][name][0]
        detail[name + "_coverage80"] = (lower - extra, upper + extra)
    out["expanded_point"] = avg + (hi - lo) / 2
    out["expanded_corrected"] = avg + model["shrink"] * (hi - lo) / 2 + X @ model["after_expand"]
    detail["peak_union"] = union_bands([(p["bpm"] - 5, p["bpm"] + 5) for p in ps])
    return out, detail
