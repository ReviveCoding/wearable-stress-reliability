"""Reconcile a preregistered target/arm list independently of acquired prediction rows."""

from .protocol import decision, unique, validate_splits


def reconcile(result, registry, positive_value=None):
    key_fields = ("dataset", "person", "session", "target", "arm", "fold")
    planned = unique(registry["targets"], key_fields)
    seen = unique(result["decisions"], key_fields)
    extra = seen.keys() - planned.keys()
    if extra:
        raise ValueError(f"{len(extra)} observations outside registered target list")
    rows = []
    for k, row in planned.items():
        candidate = seen.get(k)
        if candidate:
            merged = {**row, **candidate}
            for field in (
                "scheduled_issue",
                "stimulus",
                "device",
                "block",
                "label",
                "confirmed_positive",
                "positive_value",
            ):
                if (
                    row.get(field) is not None
                    and candidate.get(field) is not None
                    and row[field] != candidate[field]
                ):
                    raise ValueError(f"registry mismatch {field}")
                if row.get(field) is not None:
                    merged[field] = row[field]
            rows.append(merged)
        else:
            rows.append(
                decision(
                    row, row["arm"], reason=row.get("disposition", "unavailable_registered_target")
                )
            )
    result["decisions"] = rows
    from collections import defaultdict

    from .protocol import mean

    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["arm"]].append(row)
    for (ds, arm), g in groups.items():
        positive = [
            r
            for r in g
            if r.get(
                "confirmed_positive",
                r.get("label") == positive_value if positive_value is not None else False,
            )
            is True
        ]
        result["summary"].append(
            dict(
                dataset=ds,
                arm=arm,
                metric="registered_timely_coverage",
                value=mean(
                    [
                        r["output"] is not None
                        and r.get("actual_issue") is not None
                        and r.get("scheduled_issue") is not None
                        and r["actual_issue"] <= r["scheduled_issue"]
                        for r in g
                    ]
                ),
                confirmed_positive_system_recall=mean(
                    [
                        r["output"]
                        == r.get("positive_value", 1 if positive_value is None else positive_value)
                        for r in positive
                    ]
                ),
                confirmed_positive_targets=len(positive),
                missing_labels=sum(r.get("label") is None for r in g),
                planned=len(g),
            )
        )
    validate_splits(registry["splits"])
    roles = {
        (r["dataset"], r["person"], r["session"], r["fold"]): r["role"] for r in registry["splits"]
    }
    for r in result["splits"]:
        if roles.get((r["dataset"], r["person"], r["session"], r["fold"])) != r["role"]:
            raise ValueError("unregistered split role")
    if any((r["dataset"], r["person"], r["session"], r["fold"]) not in roles for r in rows):
        raise ValueError("registered target outside registered splits")
    result["splits"] = registry["splits"]
    changed_basis = any(
        k not in seen or (seen[k].get("label") is None and row.get("label") is not None)
        for k, row in planned.items()
    )
    if changed_basis:
        result["verification"]["endpoint_basis"] = (
            "track statistics precede schedule reconciliation"
        )
        for summary in result["summary"]:
            if summary.get("metric") != "registered_timely_coverage":
                summary["population_basis"] = "before_schedule_reconciliation"
        result["disposition"] = "inconclusive"
        if result.get("lock", {}).get("schema") == "g5-hr-v1":
            result["lock"]["development"]["disposition"] = result["disposition"]
        result["rationale"] = (
            "Registered denominators changed. Track-specific estimates are conditional on the original input. Reconcile the source schedule before promotion."
        )
    result["verification"].update(
        planned_target_arms=len(planned), unavailable_registry_rows=len(planned) - len(seen)
    )
    return result
