"""Scheduled-target accounting, inference roles and person-cluster inference."""

import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROLES = {"train", "calibration", "policy", "test", "confirmation", "transfer"}
KEY = ("dataset", "person", "session", "target")
BASE_FIELDS = (
    "dataset person session device stimulus block target acquisition_start acquisition_end "
    "source unit rates label label_source arm fold clock scheduled_issue actual_issue display_s "
    "reference_source technical_available abstention output reason"
).split()


def key(row):
    return tuple(row[k] for k in KEY)


def unique(rows, fields):
    table = {}
    for row in rows:
        k = tuple(row[f] for f in fields)
        if k in table:
            raise ValueError(f"duplicate key {fields}: {k}")
        table[k] = row
    return table


def validate_splits(rows, held_films=False):
    ownership = {}
    for r in rows:
        role = r["role"]
        if role not in ROLES:
            raise ValueError(f"unknown split role {role}")
        identities = [("person", (r.get("dataset"), r["person"]))]
        if r.get("person_group"):
            identities.append(("person_group", r["person_group"]))
        if r.get("wearing_uid"):
            identities.append(("wearing", r["wearing_uid"]))
        if r.get("device_group"):
            identities.append(("device", r["device_group"]))
        if held_films and r.get("stimulus"):
            identities.append(("film", r["stimulus"]))
        for kind, value in identities:
            k = (r["fold"], kind, value)
            if ownership.setdefault(k, role) != role:
                raise ValueError(f"{kind} role leakage in fold {r['fold']}")
    return rows


def target(dataset, person, session, end, start=None, *, acquisition_end=None, **kw):
    return dict(
        dataset=dataset,
        person=person,
        session=session,
        target=end,
        scheduled_issue=end,
        acquisition_start=start,
        acquisition_end=end if acquisition_end is None else acquisition_end,
        **kw,
    )


def decision(row, arm, value=None, reason="", issue=None, **fields):
    t = {**row, "arm": arm, "output": value, "reason": reason, **fields}
    t.setdefault(
        "actual_issue",
        issue if issue is not None else row["scheduled_issue"] if value is not None else None,
    )
    t.setdefault("technical_available", value is not None)
    t.setdefault("abstention", value is None)
    return t


def mean(xs):
    vals = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(vals)) if vals else None


def paired(values, draws=10000, seed=517, alpha=0.05, *, lower_is_better=False):
    vals = {k: float(v) for k, v in values.items() if v is not None and np.isfinite(v)}
    if not vals:
        return dict(
            delta=None, lower=None, upper=None, n=0, influence={}, improved=0, tied=0, worse=0
        )
    vals = dict(sorted(vals.items()))
    x = np.array(list(vals.values()))
    direction = -x if lower_is_better else x
    lo = hi = None
    if len(x) >= 2:
        rng = np.random.default_rng(seed)
        boots = []
        for begin in range(0, draws, 256):
            boots.extend(x[rng.integers(len(x), size=(min(256, draws - begin), len(x)))].mean(1))
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(
        delta=x.mean(),
        lower=lo,
        upper=hi,
        n=len(x),
        influence={
            k: (x.sum() - v) / (len(x) - 1) if len(x) > 1 else None for k, v in vals.items()
        },
        improved=int(sum(direction > 0)),
        tied=int(sum(x == 0)),
        worse=int(sum(direction < 0)),
    )


def joined(plan, observed, arms):
    planned = unique(plan, KEY)
    actual = unique(observed, [*KEY, "arm"])
    if any(k[:-1] not in planned or k[-1] not in arms for k in actual):
        raise ValueError("observation outside declared plan/arms")
    return [
        actual.get((*k, arm), decision(row, arm, reason=row.get("disposition", "missing")))
        for k, row in planned.items()
        for arm in arms
    ]


def counts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["arm"], row["person"])].append(row)
    persons = []
    for (ds, arm, who), group in groups.items():
        issued = [r for r in group if r["output"] is not None]
        persons.append(
            dict(
                dataset=ds,
                arm=arm,
                person=who,
                planned=len(group),
                eligible=sum(r.get("label") is not None for r in group),
                issued=len(issued),
                timely=sum(
                    r["actual_issue"] <= r["scheduled_issue"]
                    for r in issued
                    if r.get("actual_issue") is not None and r.get("scheduled_issue") is not None
                ),
                unknown_issue_time=sum(r.get("actual_issue") is None for r in issued),
                reasons=dict(Counter(r["reason"] for r in group if r["reason"])),
            )
        )
    return persons


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_model_code(lock, sources, kit=None):
    provenance = lock.get("provenance", {})
    code = provenance.get("code", {})
    root = Path(__file__).resolve().parents[1]
    for source in sources:
        if code.get(source) != digest(root / source):
            raise ValueError(f"locked inference code mismatch: {source}")
    if kit is not None and provenance.get("inputs", {}).get("kit") != digest(kit):
        raise ValueError("locked feature/model kit mismatch")


def write_csv(path, rows, required=()):
    fields = dict.fromkeys(required)
    for row in rows:
        fields.update(dict.fromkeys(row))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(clean(v), ensure_ascii=False)
                    if isinstance(v, (list, dict, tuple, np.ndarray))
                    else clean(v)
                    for k, v in row.items()
                }
            )


def dump(path, obj):
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def evidence():
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    if package.parent.name != "src" or not (root / ".git").exists():
        from healthsense import __version__

        fingerprint = hashlib.sha256()
        for path in sorted([*package.glob("*.py"), *(package / "configs").glob("*.json")]):
            fingerprint.update(path.relative_to(package).as_posix().encode() + b"\0")
            fingerprint.update(bytes.fromhex(digest(path)))
        return dict(
            revision=f"healthsense-rcp/{__version__}",
            branch=None,
            working_patch_sha256=None,
            package_sha256=fingerprint.hexdigest(),
        )

    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args])

    h = hashlib.sha256(git("diff", "--binary", "HEAD"))
    for name in sorted(
        filter(None, git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"))
    ):
        h.update(name.encode() + b"\0" + bytes.fromhex(digest(root / name)))
    return dict(
        revision=git("rev-parse", "HEAD").decode().strip(),
        branch=git("branch", "--show-current").decode().strip(),
        working_patch_sha256=h.hexdigest(),
    )


def emit(out, cfg, result, hashes):
    validate_splits(result["splits"], cfg.get("held_films", False))
    rows = result["decisions"]
    unique(rows, [*KEY, "arm", "fold"] if rows and "fold" in rows[0] else [*KEY, "arm"])
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        meta = dict(
            **evidence(),
            question=cfg["task"],
            parameters=cfg,
            inputs=hashes,
            seed=cfg["seed"],
            model_rule=result["arms"],
            splits="splits.csv",
            timing_mode=cfg["clock"],
            date=datetime.now(timezone.utc).isoformat(),
            environment={"python": platform.python_version(), "numpy": np.__version__},
            hardware=platform.uname()._asdict(),
            threads={
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
            status="reference_mismatch"
            if result.get("verification", {}).get("failures")
            else "complete",
        )
        from importlib.metadata import version

        meta["environment"]["packages"] = {
            k: version(k)
            for k in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl")
        }
        cpu = Path("/proc/cpuinfo")
        mem = Path("/proc/meminfo")
        if cpu.is_file():
            meta["hardware"]["cpu_model"] = next(
                (
                    v.split(":", 1)[1].strip()
                    for v in cpu.read_text().splitlines()
                    if v.startswith("model name")
                ),
                None,
            )
        if mem.is_file():
            meta["hardware"]["ram"] = next(
                (v for v in mem.read_text().splitlines() if v.startswith("MemTotal")), None
            )
        meta["hardware"]["compute"] = "CPU"
        dump(stage / "run.json", meta)
        write_csv(stage / "decisions.csv.gz", rows, BASE_FIELDS)
        write_csv(
            stage / "splits.csv", result["splits"], ["person", "session", "fold", "role", "dataset"]
        )
        write_csv(
            stage / "arms.csv",
            result["arms"],
            ["arm", "comparator", "channels", "reference", "rule", "deadline"],
        )
        from .reporting import participants

        write_csv(
            stage / "participants.csv",
            result.get("participants") or participants(rows, result["splits"], result["arms"]),
            ["person", "arm", "planned", "eligible", "issued"],
        )
        write_csv(stage / "summary.csv", result["summary"], ["arm", "metric", "value"])
        for name, items in result.get("details", {}).items():
            write_csv(stage / (name + ".csv"), items)
        dump(
            stage / "verification.json",
            {**result["verification"], "disposition": result["disposition"]},
        )
        if "lock" in result:
            code = Path(__file__).parent
            sources = sorted(code.glob("*.py"))
            model = {
                **result["lock"],
                "provenance": dict(
                    inputs=hashes,
                    code={p.relative_to(code.parent).as_posix(): digest(p) for p in sources},
                    revision=meta["revision"],
                    patch=meta["working_patch_sha256"],
                    seed=cfg["seed"],
                    clock=cfg["clock"],
                ),
            }
            dump(stage / "model.json", model)
            meta["model_artifact_sha256"] = digest(stage / "model.json")
            dump(stage / "run.json", meta)
        issued = sum(r.get("output") is not None for r in rows)
        reason = result.get(
            "rationale",
            "Review the registered endpoint, person-level effects and service coverage before selecting an arm.",
        )
        notes = [
            result["disposition"],
            "",
            reason,
            "",
            f"{issued} of {len(rows)} registered arm-target rows issued outputs.",
            "Inspect summary.csv, participants.csv and verification.json for this run.",
        ]
        mismatch = result["verification"].get("failures", [])
        if mismatch:
            notes.append("Reference checks requiring investigation: " + ", ".join(mismatch))
        (stage / "decision.md").write_text("\n".join(notes) + "\n")
        # mkdir is the exclusive claim; readers identify completion by run.json installed last.
        out.mkdir()
        try:
            for p in sorted(stage.iterdir(), key=lambda x: x.name == "run.json"):
                p.rename(out / p.name)
        except BaseException:
            for p in out.iterdir():
                p.unlink()
            out.rmdir()
            raise
