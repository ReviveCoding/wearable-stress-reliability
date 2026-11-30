"""G5 experiment entry point. Planning imports only the Python standard library."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "configs/integrated.json"
ROLE_TIME = {
    "hr": "outer leave-one-person-out, inner held-person; test at target end, delayed arms at +2/+4 s",
    "affect": "archived 9/3/3; three early/recent anchors, wrist prefix [end-30,end-8)",
    "stress": "held-person G5; policy development separate, full task-marker timeline",
    "confirmation": "registered independent two-wearing cohort; fixed artifact and actual issue clock",
    "packet": "planned receiver sessions; fixed prefix, own anchor deadline, bounded grace",
    "rcp": "historical folds, original score streams and issue times",
    "legacy": "original stage-specific split and registered arrival keys",
    "spama": "versioned locked external comparator, matched person, support and issue time",
}


def configuration(task, config=None):
    registry = json.loads(CATALOG.read_text())
    if task not in registry["tasks"]:
        raise ValueError("unknown task")
    c = {
        **registry["defaults"],
        **registry["tasks"][task],
        "task": task,
        "preregistered_protocol": json.loads((ROOT / "configs/protocol.json").read_text()),
    }
    if config:
        overrides = json.loads(Path(config).read_text())
        if overrides.get("task", task) != task:
            raise ValueError("task/config mismatch")
        if (
            "arms" in overrides
            and overrides["arms"] != c["arms"]
            and task not in ("rcp-controls", "spama")
        ):
            raise ValueError(
                "arm manifest must match the implemented task; select packet policies or an external candidate through their task options"
            )
        c.update(overrides)
    c["trusted_paths_sha256"] = {str(Path(p)): h for p, h in c["trusted_paths_sha256"].items()}
    if (
        type(c["draws"]) is not int
        or c["draws"] < 1
        or type(c["threads"]) is not int
        or c["threads"] < 1
    ):
        raise ValueError("invalid statistical or resource configuration")
    if not c["arms"] or not c["inputs"] or not c["dataset"] or not c["clock"]:
        raise ValueError("incomplete execution contract")
    if task == "packet-policies" and (
        min(c["budgets"]) < 0
        or c["cap"] < 0
        or c["sync_error"] < 0
        or set(c["policies"])
        - {"fixed8", "observed", "immediate", "uniform", "anchor_first", "test_first"}
    ):
        raise ValueError("invalid wait policy or resource budget")
    if task == "stress-episodes" and type(c["include_meditation_as_nonstress"]) is not bool:
        raise ValueError("meditation inclusion must be a boolean")
    if task == "stress-episodes" and (not c["release_grid"] or max(c["release_grid"]) > c["entry"]):
        raise ValueError("release threshold exceeds entry")
    return c


def plan(cfg, out=None):
    missing = []
    if cfg["task"] == "affect-cnn" and "activation" not in cfg["inputs"]:
        missing.append(dict(input="activation", reason="missing conditional development evidence"))
    for name, p in cfg["inputs"].items():
        ok = Path(p).is_dir() if name == "raw" else Path(p).is_file()
        if not ok:
            missing.append(
                dict(input=name, reason="missing directory" if name == "raw" else "missing file")
            )
    if out and out.exists():
        missing.append(dict(input="output", reason="destination exists"))
    specific = {
        "hr-transfer": "PPG-DaLiA artifact locked before WESAD; wrist at target end, chest ECG only for evaluation",
        "affect-rest": "fold 1 primary; same external people under five frozen fits, entire update rest excluded",
        "affect-films": "within-person film proxy; study-specific arousal, position, bracketing and duplicate rules",
    }
    arms = list(cfg["arms"])
    if cfg["task"] == "packet-policies":
        arms = list(cfg["policies"])
    if cfg["task"] in ("affect-rest", "affect-films") and cfg["inputs"].get("lock"):
        arms.append(
            dict(
                representation=cfg.get("candidate_representation")
                or "single encoder in supplied lock",
                rule=cfg.get("candidate_rule", "two_margin"),
                fallback=cfg.get("candidate_fallback", False),
            )
        )
    return dict(
        arms=arms,
        required_inputs=cfg["inputs"],
        roles_time=specific.get(cfg["task"], ROLE_TIME[cfg["task"].split("-")[0]])
        + (
            "; candidate family additionally requires --input lock=PATH"
            if cfg["task"] == "confirmation"
            else ""
        ),
        output=str(out or Path(cfg["output_root"]) / ("<UTC>_" + cfg["task"])),
        missing=missing,
    )


def execute(cfg, out):
    import os

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(cfg["threads"])
    from .protocol import digest, emit

    task = cfg["task"]
    inputs = cfg["inputs"]
    if task == "affect-cnn":
        gate = json.loads(Path(inputs["activation"]).read_text())
        if not gate.get("remaining_held_person_errors") or gate.get("development_only") is not True:
            raise ValueError("missing preregistered conditional waveform indication")
    if task.startswith("hr-"):
        from .hr_run import run
    elif task in ("affect-rest", "affect-films"):
        from .transfer import run
    elif task.startswith("affect-"):
        from .affect_run import run
    elif task == "stress-episodes":
        from .events import run
    elif task == "packet-policies":
        from .timing import run
    elif task == "confirmation":
        from .confirmation import run
    else:
        from .controls import run
    hashes = {}
    for k, p in inputs.items():
        path = Path(p)
        hashes[k] = (
            digest(path)
            if path.is_file()
            else {
                f.relative_to(path).as_posix(): digest(f)
                for ext in ("*.npz", "*.receipts.csv", "*.clock.json")
                for f in sorted(path.glob(ext))
            }
        )
        expected = cfg.get("trusted_paths_sha256", {}).get(str(path))
        if expected and hashes[k] != expected:
            raise ValueError(f"unverified source {k}")
    registry = None
    if inputs.get("schedule"):
        from .registry import reconcile
        from .protocol import validate_splits

        registry = json.loads(Path(inputs["schedule"]).read_text())
        validate_splits(registry["splits"], cfg.get("held_films", False))
    result = run(cfg, inputs)
    if registry is not None:
        positive = (
            1
            if task in ("packet-policies", "confirmation")
            else 2
            if task in ("affect-cells", "affect-rules", "affect-representation", "affect-cnn")
            else None
        )
        result = reconcile(result, registry, positive)
    emit(out, cfg, result, hashes)
    return 2 if result.get("verification", {}).get("failures") else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "preflight", "run"])
    ap.add_argument("task", choices=list(json.loads(CATALOG.read_text())["tasks"]))
    ap.add_argument("--config", type=Path, help="JSON overrides for one task")
    ap.add_argument("--output", type=Path, help="new run directory")
    ap.add_argument(
        "--representation",
        choices=["frozen", "c", "phys", "cnn"],
        help="locked external wrist representation",
    )
    ap.add_argument(
        "--rule",
        choices=[
            "recent",
            "retuned",
            "two_margin",
            "conservative",
            "softened",
            "trajectory",
            "quality",
        ],
        help="locked external decision rule",
    )
    ap.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="override a declared input or add a schedule/lock",
    )
    args = ap.parse_args(argv)
    try:
        cfg = configuration(args.task, args.config)
        if (args.representation or args.rule) and args.task not in ("affect-rest", "affect-films"):
            raise ValueError("external rule selection requires affect-rest or affect-films")
        if args.representation:
            cfg["candidate_representation"] = args.representation
        if args.rule:
            cfg["candidate_rule"] = args.rule
        if (
            cfg.get("candidate_representation") in ("cnn", "phys")
            and cfg["adapter"] == "archive_transfer"
        ):
            sources = (
                {"emp_zip": "EmpaticaE4Stress/EmpaticaE4Stress_v2.zip"}
                if args.task == "affect-rest"
                else {"emo_zip": "EmoWear/csv.zip"}
            )
            if args.task == "affect-rest" and cfg["candidate_representation"] == "cnn":
                sources["phys_zip"] = "PhysioNet-Wearable/wearable-device-dataset-1.0.1.zip"
            for key, name in sources.items():
                cfg["inputs"].setdefault(key, str(Path("data/public") / name))
        for assignment in args.input:
            name, separator, path = assignment.partition("=")
            if not separator or not path or name not in set(cfg["inputs"]) | {"schedule", "lock"}:
                raise ValueError("invalid input override")
            registered = cfg.get("trusted_paths_sha256", {})
            previous = str(Path(cfg["inputs"][name])) if name in cfg["inputs"] else None
            if previous in registered:
                registered[str(Path(path))] = registered[previous]
            cfg["inputs"][name] = path
        if (
            (cfg.get("candidate_representation") or cfg.get("candidate_rule"))
            and args.task in ("affect-rest", "affect-films")
            and "lock" not in cfg["inputs"]
        ):
            raise ValueError("external candidate needs --input lock=PATH")
        info = plan(cfg, args.output)
        if args.action != "run":
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 2 if args.action == "preflight" and info["missing"] else 0
        if info["missing"]:
            raise ValueError(info["missing"])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = args.output or Path(cfg["output_root"]) / (stamp + "_" + args.task)
        code = execute(cfg, out)
        print(out)
        return code
    except (OSError, ValueError, KeyError) as e:
        ap.exit(2, f"G5: {e}\n")


if __name__ == "__main__":
    raise SystemExit(main())
