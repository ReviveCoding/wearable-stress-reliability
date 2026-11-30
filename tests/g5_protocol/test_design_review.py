"""Regressions for the independent design review. All measurements are generated here."""

import contextlib
import csv
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import integrated_fixtures as fx
import numpy as np

from g5 import affect, cli, confirmation, events, hr_run, protocol, registry, reporting, timing
from g5.external_candidate import apply
from g5.representation import RATES


class DesignReview(unittest.TestCase):
    def test_cnn_preflight_requires_development_indication_after_input_override(self):
        cfg = cli.configuration("affect-cnn")
        cfg["inputs"] = {"registry": __file__}
        self.assertEqual([r["input"] for r in cli.plan(cfg)["missing"]], ["activation"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_hr_all_candidates_match_exact_support(self):
        train = [dict(person=p, session="a", end=t, y=60) for p in ["P", "Q"] for t in [2, 4, 6]]

        def predictions(model, rows):
            for r in rows:
                t = r["end"]
                own = {"past_mean_bias": 63, "expanded_corrected": 61} if t in (2, 4) else {}
                if t in (4, 6):
                    own["quality_bias"] = 60
                yield r, own, {}

        with (
            patch.object(hr_run.h, "fit", return_value={}),
            patch.object(hr_run, "predictions", predictions),
        ):
            (name, _), scores = hr_run.select(train, 517)
        self.assertEqual(name, "expanded_corrected")
        self.assertNotIn(("quality_bias", 0.1), scores)

    def test_actual_issue_and_unpublished_anchor(self):
        paths, _ = fx.packets(self.root)
        s = next(
            x for x in timing.load_sessions(paths) if x["person"] == "P0" and x["session"] == "two"
        )
        s["clock_info"]["issues"] = {
            str(float(t + 30)): dict(issued_s=t + 31) for t, _, _ in s["slots"]
        }
        pred = timing.predictor(paths)

        def run():
            return {
                r["target"]: r
                for r in timing.session_policy(
                    s, pred, "observed", 0, 4, 0, False, "synthetic", "G5"
                )
            }

        r = run()[60]
        self.assertIsNotNone(r["output"])
        self.assertFalse(r["timely"])
        self.assertTrue(r["extended"])
        s["clock_info"]["issues"]["210.0"]["issued_s"] = 248
        self.assertEqual(run()[240]["reason"], "incomplete_enrollment")

    def test_stable_bound_scenarios_and_matched_immediate(self):
        inp, _ = fx.packets(self.root)
        for name, b in [("P0_one", 0.025), ("P0_two", 0.125)]:
            fx.save(self.root / (name + ".clock.json"), dict(markers=[[0, 0]], bound_s=b))
        cfg = cli.configuration("packet-policies")
        cfg.update(clock="synthetic", policies=["immediate", "uniform"], budgets=[1], draws=4)
        result = timing.run(cfg, inp)
        branch = [
            r for r in result["decisions"] if r["arm"] == "synthetic_uniform_w1_conservative_recent"
        ]
        self.assertEqual({r["sync_bound"] for r in branch}, {0, 0.025, 0.125})
        for rec in result["details"]["paired_policy"]:
            self.assertEqual(rec["arm"].split("_")[-2:], rec["base"].split("_")[-2:])
        self.assertEqual(
            {r["planned"] for r in result["summary"] if r["metric"] == "timely_coverage"}, {16}
        )

    def test_masks_distinguish_nonfinite_sample_from_late_receipt(self):
        from g5.arrival_pilot import feature_window

        sig = {k: np.ones((22 * f, 3 if k == "ACC" else 1)) for k, f in RATES.items()}
        stamps = {k: np.zeros(len(v)) for k, v in sig.items()}
        sig["BVP"][2] = np.nan
        stamps["EDA"][2] = 31
        parts, ms = feature_window(sig, stamps, 0, 30)
        self.assertIsNone(parts)
        self.assertEqual(ms["EDA"]["acquired_finite"] - ms["EDA"]["received_by_cutoff"], 1)
        self.assertEqual(ms["BVP"]["received_by_cutoff"] - ms["BVP"]["acquired_finite"], 1)
        native = {k: np.ones((23 * f, 3 if k == "ACC" else 1)) for k, f in RATES.items()}
        partial, masks = feature_window(native, None, 0.25, 30.25)
        self.assertIsNone(partial)
        self.assertEqual(masks["BVP"]["expected_native"] - masks["BVP"]["received_by_cutoff"], 16)
        self.assertIsNotNone(feature_window(native, None, 0.25, 31)[0])

    def test_candidate_deadline_abstention_stress_and_registered_primary(self):
        rows = []
        for t, (label, value, comp) in enumerate(
            [(1, 1, 0), (1, None, 1), (0, 0, 0), (2, 1, 0)], 1
        ):
            for arm, val in (("recent", comp), ("candidate", value)):
                rows.append(
                    protocol.decision(protocol.target("X", "p", "s", t, label=label), arm, val)
                )
        cfg = dict(draws=5, seed=517)
        before = confirmation.pair_report(rows, "candidate", "recent", {"p"}, cfg)
        self.assertEqual(before["value"], 1)
        self.assertIsNone(before["paired"]["lower"])
        self.assertFalse(before["passes"])
        reg = dict(participants={"p": {}})
        after = confirmation.candidate_endpoint(rows, reg, cfg)
        self.assertEqual(after["value"], 0)
        self.assertFalse(after["passes"])
        self.assertFalse(after["coverage_passes"])
        self.assertEqual(after["stress_status"], "fail")
        next(r for r in rows if r["arm"] == "candidate" and r["target"] == 1)["actual_issue"] = 2
        self.assertEqual(confirmation.candidate_endpoint(rows, reg, cfg)["value"], -0.5)

    def test_confirmation_join_and_original_only_cli(self):
        paths, reg = fx.packets(self.root)
        path = self.root / "registration.json"
        cfg = self.root / "cfg.json"
        fx.save(cfg, dict(inputs={**paths, "registration": str(path)}, clock="synthetic", draws=3))
        reg["participants"]["P1"]["two"]["targets"][0]["label"] = 1
        fx.save(path, reg)
        out = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli.main(["run", "confirmation", "--config", str(cfg), "--output", str(out)]), 0
            )
        with gzip.open(out / "decisions.csv.gz", "rt") as f:
            missing = [
                r
                for r in csv.DictReader(f)
                if r["person"] == "P1" and r["session"] == "two" and r["target"] == "240.0"
            ]
        self.assertTrue(missing)
        self.assertTrue(all(r["label"] == "1" and not r["output"] for r in missing))
        self.assertNotIn("lock", cli.configuration("confirmation")["inputs"])
        reg["participants"]["P0"]["one"]["targets"][0]["stimulus"] = "another_stimulus"
        fx.save(path, reg)
        with self.assertRaisesRegex(ValueError, "stimulus or role"):
            confirmation.run(
                dict(clock="synthetic", draws=3, seed=517, dataset="X", adapter="json"),
                {**paths, "registration": str(path)},
            )

    def test_external_cli_uses_selected_encoder_and_rule(self):
        base = dict(fold=1, representation="frozen", cuts={"two_margin": "no_alert"}, d=0)
        other = dict(
            fold=1,
            representation="c",
            encoder=dict(field="c", coefs=[[1], [1]]),
            cuts=dict(retuned=0.2, two_margin="no_alert"),
            d=0,
        )
        lock = dict(schema="g5-affect-v1", folds=[base, other])
        records = [
            dict(
                dataset="emp",
                person="X",
                session="1",
                fold=1,
                end=t,
                phase="rest1" if t <= 120 else "rest2",
                slot=i,
                anchor=t <= 90,
                c=None if t == 180 else [float(t > 120)],
                p=[0.4, 0.2, 0.4],
            )
            for i, t in enumerate((30, 60, 90, 120, 150, 180))
        ]
        with self.assertRaisesRegex(ValueError, "select one"):
            list(apply(records, lock))
        lock_path = fx.save(self.root / "lock.json", lock)
        registry_path = fx.save(self.root / "in.json", dict(rows=[], candidate_rows=records))
        cfg = fx.save(
            self.root / "cfg.json",
            dict(
                inputs=dict(registry=registry_path, lock=lock_path),
                adapter="json",
                historical=False,
                draws=5,
            ),
        )
        dest = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli.main(
                    [
                        "run",
                        "affect-rest",
                        "--representation",
                        "c",
                        "--rule",
                        "retuned",
                        "--config",
                        cfg,
                        "--output",
                        str(dest),
                    ]
                ),
                0,
            )
        with gzip.open(dest / "decisions.csv.gz", "rt") as f:
            vals = list(csv.DictReader(f))
        self.assertEqual(
            [(v["arm"], v["output"]) for v in vals], [("c_retuned", "1"), ("c_retuned", "")]
        )
        self.assertEqual(vals[1]["reason"], "missing_locked_representation_input")

    def test_registry_and_participant_summaries(self):
        sp = dict(dataset="X", person="p", session="1", role="test", fold=1)
        targets = [protocol.target("X", "p", "1", t, fold=1, label=2, arm="A") for t in (1, 2)]

        def result(label):
            return dict(
                decisions=[protocol.decision({**targets[0], "label": label}, "A", 2)],
                splits=[sp],
                summary=[],
                verification={},
                disposition="advance",
            )

        schedule = dict(targets=targets, splits=[sp])
        fixed = registry.reconcile(result(None), schedule, 2)
        self.assertEqual(fixed["summary"][-1]["confirmed_positive_system_recall"], 0.5)
        self.assertEqual(fixed["decisions"][0]["label"], 2)
        self.assertEqual(fixed["disposition"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "label"):
            registry.reconcile(result(0), schedule)
        other = protocol.decision({**targets[0], "dataset": "Y"}, "B", 0)
        people = reporting.participants(
            [*fixed["decisions"], other],
            [sp, {**sp, "dataset": "Y"}, {**sp, "dataset": "Z"}],
            [dict(arm="A"), dict(arm="B")],
        )
        self.assertEqual(
            {(r["dataset"], r["arm"]) for r in people}, {("X", "A"), ("Y", "B"), ("Z", None)}
        )
        with self.assertRaisesRegex(ValueError, "person"):
            protocol.validate_splits(
                [{**sp, "person_group": "a"}, {**sp, "person_group": "b", "role": "train"}]
            )

    def test_order_independent_bootstrap_strict_reference_and_preexisting_alert(self):
        self.assertEqual(
            protocol.paired({"x": 0, "y": 1, "z": 4}, 19),
            protocol.paired({"z": 4, "x": 0, "y": 1}, 19),
        )
        self.assertIsNone(
            affect.choose_reference(
                dict(refs={"recent": 0}, curves={"recent": np.zeros((3, 2))}),
                "quality",
                None,
                False,
            )
        )
        metrics = events.metrics(dict(span=[0, 100], stress=[[20, 60]], issues=[]), [(5, 50)], [5])
        e = metrics["episodes"][0]
        self.assertTrue(e["detected"])
        self.assertEqual(e["delay"], 0)
        self.assertFalse(events.screens([{**e, "person": "S5"}], 0, 60)["within_60"])

    def test_publisher_native_schemas_and_waveform_lock(self):
        from g5.assets import kit_modules
        from g5.public_wrist import publisher, session
        from g5.representation import fit_cnn
        from test_source_adapters import fake_stages

        fake_stages(self.root)
        inner = io.BytesIO()
        with (
            ZipFile(self.root / "phys.zip", "w") as phys,
            ZipFile(inner, "w") as emp,
            ZipFile(self.root / "emo.zip", "w") as emo,
        ):
            for ch, hz in RATES.items():
                width = 3 if ch == "ACC" else 1
                line = ",".join(["1"] * width)
                hz_line = ",".join([str(hz)] * width)
                phys.writestr(
                    f"v1/STRESS/S01/{ch}.csv",
                    "origin\n" + hz_line + "\n" + (line + "\n") * (22 * hz),
                )
                body = [line] * (22 * hz)
                if ch == "EDA":
                    body[3] = "001.002.003"
                emp.writestr(f"Subjects/subject_01/{ch}.csv", "\n".join(body) + "\n")
                alias = {"BVP": "bvp", "ACC": "acc", "TEMP": "skt", "EDA": "eda"}[ch]
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(["time", *range(width)])
                for i in range(hz * 22):
                    w.writerow([i / hz, *([1000 if ch == "ACC" else 1] * width)])
                emo.writestr(f"csv/01-example/signals-e4-{alias}.csv", buf.getvalue())
        with ZipFile(self.root / "emp.zip", "w") as emp:
            emp.writestr("EmpaticaE4Stress/Data_29_subjects.zip", inner.getvalue())
        with kit_modules(self.root / "stage"):
            for ds, name, p in (
                ("emp", "emp", "E01"),
                ("emp_decimal", "emp", "E01"),
                ("phys", "phys", "S01"),
                ("emo", "emo", "01-example"),
            ):
                with self.subTest(ds=ds), publisher(self.root / (name + ".zip"), name) as ar:
                    parts = session(ar, ds, p)(30)
                    if ds == "emp":
                        self.assertIsNone(parts)
                        continue
                    self.assertEqual(parts["BVP"].shape, (22 * 64, 1))
                    if ds == "emo":
                        self.assertEqual(parts["ACC"][0, 0], 64)
                    if ds == "emp_decimal":
                        self.assertAlmostEqual(parts["EDA"][3, 0], 1.002003, places=5)
        model = fit_cnn([dict(person="a", wave=parts, cutoff=22, label=1)], epochs=1)
        lock = dict(
            folds=[dict(fold=1, representation="cnn", encoder=model, cuts={"two_margin": 0}, d=0)]
        )
        rows = [
            dict(
                dataset="emo",
                person="X",
                session="1",
                fold=1,
                end=t,
                phase="video" if t > 90 else "baseline",
                early_anchor=t <= 90,
                anchor=t <= 90,
                wave=parts,
            )
            for t in (30, 60, 90, 120)
        ]
        outputs = list(apply(rows, lock, "cnn"))
        self.assertEqual([(r["arm"], r["flag"]) for r in outputs], [("cnn_two_margin", 0)])

    def test_film_cli_serializes_numpy_pair_identifiers(self):
        source = self.root / "fixture"
        source.write_bytes(b"synthetic movie adapter input")
        cfg = fx.save(self.root / "cfg.json", dict(inputs={"kit": str(source)}, draws=5))
        rows = [
            dict(
                study="EmoWear",
                person="P",
                fold=1,
                film=np.int64(film),
                block=np.int64(film),
                position=np.int64(0),
                score=value,
                rating=value,
                arousal=2,
                variant="recent",
            )
            for film, value in [(7, 1), (8, 2)]
        ]
        out = self.root / "out"
        with (
            patch("g5.transfer.movie_inputs", return_value=rows),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                cli.main(["run", "affect-films", "--config", cfg, "--output", str(out)]), 0
            )
        with gzip.open(out / "decisions.csv.gz", "rt") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(
            {r["arm"] for r in pairs}, {"recent_within_position", "recent_arousal_matched"}
        )
        for row in pairs:
            self.assertEqual(json.loads(row["target"]), [7, 7, 8, 0])
            self.assertEqual(float(row["output"]), 1.0)

    def test_archive_transfer_from_synthetic_kit_via_cli(self):
        from g5 import assets
        from test_source_adapters import fake_stages

        fake_stages(self.root)
        stage = self.root / "stage"
        cache = stage / "dependencies/prior/cache"
        work = stage / "work"
        work.mkdir(exist_ok=True)
        phases = ["baseline"] * 3 + ["rest1"] * 4 + ["rest2"] * 2
        n = len(phases)
        rng = np.random.default_rng(44)
        for ds in ["phys", "emp", "emp_decimal", "emp_tminus15", "emp_tplus15"]:
            is_phys = ds == "phys"
            meta = cache / "phys_meta.csv" if is_phys else stage / "out" / (ds + "_manifest.csv")
            with meta.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["subject", "phase", "slot", "end", "onboarding", "family"])
                for i, ph in enumerate(phases):
                    w.writerow(
                        [
                            "X",
                            ph,
                            i - phases.index(ph),
                            30 * (i + 1),
                            i < 3,
                            "baseline" if ph == "baseline" else "rest",
                        ]
                    )
            np.savez(
                (cache if is_phys else work) / (ds + "_features.npz"),
                seq=rng.normal(size=(n, 60, 6)).astype("f4"),
                quality=np.ones((n, 4), dtype="f4"),
                motion=np.zeros(n),
                variables=np.ones((n, 4)),
            )
            with gzip.open(stage / "out" / (ds + "_decisions.csv.gz"), "wt", newline="") as f:
                w = csv.writer(f)
                w.writerow(["subject", "phase", "end", "fold", "rule", "flag"])
                for i in range(7, 9):
                    w.writerow(["X", phases[i], 30 * (i + 1), 1, "C", 0])
        nested = io.BytesIO()
        with ZipFile(nested, "w") as z:
            for file in stage.rglob("*"):
                if file.is_file():
                    z.write(file, "G5_HealthSense/" + str(file.relative_to(stage)))
        archive = self.root / "assembled.zip"
        name = "Synthetic_Experiment_Evidence.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("Kit/archives.json", json.dumps({"06_final": {"file": name}}))
            z.writestr("Kit/archives/" + name, nested.getvalue())
        sha = protocol.digest(archive)
        sources = [
            "g5/affect.py",
            "g5/representation.py",
            "g5/external_candidate.py",
            "g5/public_wrist.py",
        ]
        repo = Path(protocol.__file__).resolve().parents[1]
        lock = dict(
            schema="g5-affect-v1",
            provenance=dict(
                inputs={"kit": sha}, code={s: protocol.digest(repo / s) for s in sources}
            ),
            folds=[
                dict(
                    fold=1,
                    representation="c",
                    encoder=dict(field="c", coefs=np.ones((2, 43)).tolist()),
                    cuts=dict(retuned=10),
                    d=0,
                )
            ],
        )
        config = fx.save(
            self.root / "cfg.json",
            dict(
                inputs=dict(kit=str(archive), lock=fx.save(self.root / "lock.json", lock)),
                historical=False,
                draws=2,
            ),
        )
        out = self.root / "run"
        with (
            patch("g5.transfer.KIT_HASH", sha),
            patch(
                "g5.external_candidate.final_stage",
                lambda path: assets.final_stage(path, expected=sha),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                cli.main(
                    [
                        "run",
                        "affect-rest",
                        "--config",
                        config,
                        "--rule",
                        "retuned",
                        "--representation",
                        "c",
                        "--output",
                        str(out),
                    ]
                ),
                0,
            )
        with gzip.open(out / "decisions.csv.gz", "rt") as f:
            decisions = [r for r in csv.DictReader(f) if r["arm"] == "c_retuned"]
        self.assertEqual(len(decisions), 10)
        self.assertTrue(all(r["block"] == "rest2" and r["output"] in ("0", "1") for r in decisions))

    def test_missing_acc_and_modified_comparator_support(self):
        from g5 import controls, heart

        t = np.arange(14 * 64) / 64
        rows = list(heart.raw_rows("P", "s", np.sin(8 * t), np.ones((10, 3)), [12, 14]))
        self.assertTrue(all(not r["acc_available"] for r in rows))
        reg = self.root / "targets.csv"
        reg.write_text(
            "person,session,start,end,ecg\na,s,0,12,60\nb,s,0,12,60\nb,s,2,14,60\nb,s,4,16,60\n"
        )
        scores = self.root / "scores.csv"
        scores.write_text(
            "person,session,support_start,support_end,end,issue,bpm\na,s,0,12,12,12,90\nb,s,0,12,12,12,60\nb,s,2,14,14,14,60\nb,s,4,15,16,16,60\n"
        )
        ver = fx.save(
            self.root / "version.json",
            dict(
                source="synthetic",
                clock="replay",
                version="1",
                algorithm="fixture-causal",
                causally_modified=True,
                artifacts={"scores.csv": protocol.digest(scores)},
            ),
        )
        paths = dict(registry=str(reg), scores=str(scores), version=ver)
        cfg = cli.configuration("spama")
        with self.assertRaisesRegex(ValueError, "registered arm"):
            controls.spama(cfg, paths)
        result = controls.spama({**cfg, "arms": ["fixture-causal"]}, paths)
        self.assertEqual(result["summary"][0]["value"], 15)
        self.assertEqual(result["summary"][0]["pooled"], 10)
        self.assertEqual(result["decisions"][-1]["reason"], "unmatched_support_or_deadline")

    def test_cli_inference_ignores_held_labels(self):
        def execute(task, registry, tag, **settings):
            config = fx.save(
                self.root / (tag + ".json"),
                dict(
                    adapter="json",
                    historical=False,
                    draws=4,
                    inputs={
                        "registry": fx.save(self.root / (tag + "_input.json"), registry),
                        **settings.pop("inputs", {}),
                    },
                    **settings,
                ),
            )
            out = self.root / tag
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli.main(["run", task, "--config", config, "--output", str(out)]), 0
                )
            with gzip.open(out / "decisions.csv.gz", "rt") as file:
                values = sorted(
                    tuple(row[k] for k in ("person", "session", "fold", "target", "arm", "output"))
                    for row in csv.DictReader(file)
                )
            return out, values

        hr = fx.advancing_hr()
        lock, _ = execute("hr-development", hr, "hr_fit", dataset="PPG-DaLiA")
        for row in hr["rows"]:
            row["person"] = "external_" + row["person"]
        opts = {"lock": str(lock / "model.json")}
        _, baseline = execute("hr-transfer", hr, "hr_orig", inputs=opts)
        for row in hr["rows"]:
            row["y"] = None if row["end"] <= 14 else 200
        _, changed = execute("hr-transfer", hr, "hr_changed", inputs=opts)
        self.assertEqual(baseline, changed)

        inputs = fx.affect_rows()
        first, baseline = execute("affect-representation", inputs, "labels_orig")
        for fold in inputs["folds"]:
            for row in fold["rows"]:
                if row["role"] == "test":
                    row["label"] = (row["label"] + 1) % 3
        second, changed = execute("affect-representation", inputs, "labels_changed")
        self.assertEqual(baseline, changed)
        self.assertEqual(
            json.loads((first / "model.json").read_text())["folds"],
            json.loads((second / "model.json").read_text())["folds"],
        )
