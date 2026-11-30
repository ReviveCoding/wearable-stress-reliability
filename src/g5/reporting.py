"""Summaries are derived from all scheduled rows; absence of a score stays observable."""

from collections import defaultdict

from .protocol import counts, mean


def participants(rows, splits=(), arms=()):
    base = counts(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["dataset"], r["arm"], r["person"]].append(r)
    for rec in base:
        g = groups[rec["dataset"], rec["arm"], rec["person"]]
        tests = [r for r in g if not r.get("anchor")]
        rec.update(
            planned_tests=len(tests),
            issued_tests=sum(r["output"] is not None for r in tests),
            missing_labels=sum(r.get("label") is None for r in tests),
            algorithmic_abstentions=sum(
                r["abstention"] and r["technical_available"] for r in tests
            ),
            unavailable=sum(not r["technical_available"] for r in tests),
        )
        if all(r.get("clock") == "retrospective film comparison" for r in g):
            rec["valid_pairs"] = rec["issued_tests"]
            rec["concordance"] = mean(r["output"] for r in tests)
        if any(r.get("unit") == "bpm" for r in g):
            rec["own_coverage"] = rec["issued_tests"] / len(tests) if tests else None
            rec["mae"] = mean(
                [
                    abs(r["output"] - r["label"])
                    for r in tests
                    if r["output"] is not None and r.get("label") is not None
                ]
            )
        for cls in (0, 1, 2):
            known = [r for r in tests if r.get("label") == cls]
            if known and not any(r.get("unit") == "bpm" for r in known):
                rec["class_" + str(cls) + "_issued"] = sum(r["output"] is not None for r in known)
                rec["class_" + str(cls) + "_planned"] = len(known)
    planned = {
        (r["dataset"], r["person"])
        for r in splits
        if r["role"] in ("transfer", "test", "confirmation")
    }
    by_dataset = defaultdict(set)
    for ds, arm, _ in groups:
        by_dataset[ds].add(arm)
    multiple = len({d for d, _ in planned}) > 1
    for ds, p in sorted(planned):
        applicable = [
            arm["arm"]
            for arm in arms
            if arm.get("dataset", ds) == ds
            and (not multiple or "dataset" in arm or arm["arm"] in by_dataset[ds])
        ]
        for a in applicable or [None]:
            if (ds, a, p) not in groups:
                base.append(
                    dict(
                        dataset=ds,
                        arm=a,
                        person=p,
                        planned=0,
                        eligible=0,
                        issued=0,
                        planned_tests=0,
                        registered_person=True,
                        reason="no_scheduled_window",
                    )
                )
    return base
