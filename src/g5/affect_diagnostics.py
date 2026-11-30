"""Label-assisted ceilings and endpoint diagnostics. Never imported by model selection."""

import numpy as np

from .affect import flags
from .protocol import mean


def time_diagnostic(train, test):
    from sklearn.tree import DecisionTreeClassifier

    known = [r for r in train if r.get("label") in (0, 1, 2)]
    if not known:
        return []
    # Diagnostic only; time and stimulus never enter C/P, margin or pairwise models.
    model = DecisionTreeClassifier(max_depth=3, random_state=517).fit(
        [[r["end"]] for r in known], [r["label"] for r in known]
    )
    return (
        [
            dict(person=r["person"], end=r["end"], label=r.get("label"), prediction=int(y))
            for r, y in zip(test, model.predict([[r["end"]] for r in test]))
        ]
        if test
        else []
    )


def diagnostics(rows, cut):
    result = []
    for person in sorted({r["person"] for r in rows}):
        rr = [r for r in rows if r["person"] == person and "a" in r and "recent" in r["refs"]]
        if not rr:
            continue
        truth = np.array([r["label"] for r in rr])
        base = np.array(flags(rr, "recent", cut))
        a = np.array([r["a"] - r["refs"]["recent"] for r in rr])
        b = np.array([r["b"] for r in rr])
        gate = np.array([r["arg"] != 1 for r in rr])
        budget = [sum(base & (truth == i)) for i in (0, 1)]

        def ceiling(gates):
            best = 0
            for g in gates:
                for c in np.r_[-np.inf, np.unique(a)]:
                    ff = g & (a > c)
                    if all(sum(ff & (truth == i)) <= budget[i] for i in (0, 1)):
                        best = max(best, sum(ff & (truth == 2)))
            return int(best)

        def auc(sc, other):
            pos = sc[truth == 2]
            neg = sc[truth == other]
            return (
                mean([float(np.mean((v > neg) + 0.5 * (v == neg))) for v in pos])
                if len(neg)
                else None
            )

        result.append(
            dict(
                person=person,
                veto_misses=int(sum((truth == 2) & ~gate)),
                ranking_misses=int(sum((truth == 2) & gate & ~base)),
                single_oracle=ceiling([gate]),
                two_oracle=ceiling([b > d for d in np.r_[-np.inf, np.unique(b)]]),
                auc_a_neutral=auc(a, 0),
                auc_a_stress=auc(a, 1),
                auc_b_stress=auc(b, 1),
            )
        )
    return result
