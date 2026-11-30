"""Small person-balanced pairwise ranker and causal four-rate convolution model."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

RATES = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}


def motion_pairs(rows, other, match_time=False):
    pairs = []
    for p in sorted({r["person"] for r in rows}):
        src = [r for r in rows if r["person"] == p and r.get("phase") == "test"]
        pos = [r for r in src if r["label"] == 2]
        neg = [r for r in src if r["label"] == other]
        matches = []
        for a in pos:
            options = [
                b
                for b in neg
                if b["session"] == a["session"]
                and (not match_time or abs(b["end"] - a["end"]) <= 300)
            ]
            if options:
                matches.append((a, min(options, key=lambda b: abs(b["motion"] - a["motion"]))))
        pairs.extend((a, b, 1 / len(matches)) for a, b in matches)
    return pairs


def fit_pair(rows, field):
    models = []
    for c in (0, 1):
        pairs = motion_pairs(rows, c)
        if not pairs:
            raise ValueError(f"missing motion-matched class {c}")
        X = np.array([np.array(a[field]) - np.array(b[field]) for a, b, _ in pairs])
        w = np.array([v for _, _, v in pairs])
        w /= w.sum()
        scale = np.maximum(np.sqrt(w @ (X * X)), 0.001)
        Z = X / scale

        def objective(beta):
            margin = Z @ beta
            return w @ np.logaddexp(0, -margin) + 0.05 * (beta @ beta), -(
                Z.T @ (w * expit(-margin))
            ) + 0.1 * beta

        res = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
        if not res.success:
            raise ValueError(res.message)
        models.append((res.x / scale).tolist())
    return dict(kind="pair", field=field, coefs=models)


def pair_predict(model, row):
    a, b = np.asarray(model["coefs"]) @ np.asarray(row[model["field"]])
    return softmax([-a, -b, 0])


def patches(wave, cutoff):
    if not 0 < cutoff <= 22:
        raise ValueError("invalid causal waveform prefix")
    all_p = []
    for ch, hz in RATES.items():
        dim = 3 if ch == "ACC" else 1
        x = np.asarray(wave[ch], float).reshape(-1, dim)[: int(cutoff * hz)]
        if not len(x) or len(x) != int(cutoff * hz):
            raise ValueError("missing causal branch support")
        # Native-rate kernels, per-axis values and original availability mask.
        mask = np.isfinite(x)
        x = np.column_stack((np.where(mask, x, 0), mask.astype(float)))
        k = 5
        padded = np.pad(x, ((k - 1, 0), (0, 0)))
        all_p.append(
            np.stack([padded[i : i + len(x)] for i in range(k)], axis=1).reshape(len(x), -1)
        )
    return all_p


def init_cnn(seed=517):
    rng = np.random.default_rng(seed)
    return dict(
        kind="causal_multirate",
        filters=[rng.normal(0, 0.06, (5 * (6 if c == "ACC" else 2), 4)).tolist() for c in RATES],
        head=rng.normal(0, 0.08, (16, 3)).tolist(),
        bias=[0.0, 0.0, 0.0],
    )


def cnn_forward(model, wave, cutoff=22):
    P = patches(wave, cutoff)
    activ = [np.tanh(a @ b) for a, b in zip(P, model["filters"], strict=True)]
    feat = np.concatenate([a.mean(0) for a in activ])
    return softmax(feat @ model["head"] + model["bias"]), feat, P, activ


def fit_cnn(rows, seed=517, epochs=1):
    m = init_cnn(seed)
    for _ in range(epochs):
        grouped = {}
        for row in rows:
            grouped.setdefault(row["person"], []).append(row)
        for person, group in sorted(grouped.items()):
            for r in group:
                prob, f, patch, act = cnn_forward(m, r["wave"], r.get("cutoff", 22))
                d = prob.copy()
                d[int(r["label"])] -= 1
                step = 0.05 / len(group)
                grad = np.asarray(m["head"]) @ d
                m["head"] = (np.asarray(m["head"]) - step * np.outer(f, d)).tolist()
                m["bias"] = (np.asarray(m["bias"]) - step * d).tolist()
                for i, (x, a) in enumerate(zip(patch, act, strict=True)):
                    dw = x.T @ ((1 - a * a) * grad[4 * i : 4 * i + 4] / len(a))
                    m["filters"][i] = (np.asarray(m["filters"][i]) - step * dw).tolist()
    return m
