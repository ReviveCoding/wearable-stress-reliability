import contextlib
import csv
import gzip
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import integrated_fixtures as fixtures
import numpy as np

from g5 import affect, cli, events, heart, protocol
from g5.representation import cnn_forward, fit_cnn


class Integrated(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_task(self, task, obj=None, inputs=None, **extra):
        if inputs is None:
            inputs = {"registry": fixtures.save(self.root / (task + "_input.json"), obj)}
        if task == "affect-cnn":
            inputs["activation"] = fixtures.save(
                self.root / "synthetic_activation.json",
                {
                    "development_only": True,
                    "remaining_held_person_errors": ["synthetic held-person stress confusion"],
                },
            )
        cfg = {
            "task": task,
            "inputs": inputs,
            "adapter": "json",
            "historical": False,
            "draws": 12,
            **extra,
        }
        path = self.root / (task + "_config.json")
        fixtures.save(path, cfg)
        out = self.root / (task + "_out")
        args = [
            sys.executable,
            "-B",
            "-m",
            "g5.cli",
            "run",
            task,
            "--config",
            str(path),
            "--output",
            str(out),
        ]
        p = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(0, p.returncode, p.stderr)
        required = {
            "run.json",
            "arms.csv",
            "splits.csv",
            "decisions.csv.gz",
            "participants.csv",
            "summary.csv",
            "verification.json",
            "decision.md",
        }
        self.assertTrue(required.issubset({f.name for f in out.iterdir()}))
        self.assertFalse(json.loads((out / "verification.json").read_text())["failures"])
        with gzip.open(out / "decisions.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows)
        self.assertTrue(all(k in rows[0] for k in protocol.BASE_FIELDS))
        return out, rows

    def test_planning_and_help_no_side_effects(self):
        fake = self.root / "data"
        fake.write_bytes(b"planning must not open this input")

        def deny_input_open(opener):
            def check(path, *args, **kwargs):
                if isinstance(path, (str, os.PathLike)) and Path(path) == fake:
                    raise AssertionError("planning opened a data file")
                return opener(path, *args, **kwargs)

            return check

        cfg = self.root / "config.json"
        fixtures.save(cfg, {"inputs": {"registry": str(fake)}})
        out = self.root / "never" / "created"
        with (
            patch("io.open", deny_input_open(io.open)),
            patch("builtins.open", deny_input_open(open)),
            patch("g5.cli.execute", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                cli.main(["plan", "hr-bias", "--config", str(cfg), "--output", str(out)]), 0
            )
            preflight = ["preflight", "hr-bias", "--config", str(cfg), "--output", str(out)]
            self.assertEqual(cli.main(preflight), 0)
            fake.unlink()
            self.assertEqual(cli.main(preflight), 2)
        self.assertFalse(out.parent.exists())
        script = "import sys,runpy;sys.argv=['g5','plan','hr-bias'];\ntry: runpy.run_module('g5.cli',run_name='__main__')\nexcept SystemExit: pass\nassert not {'numpy','torch','g5.assets','g5.protocol','sklearn'}&sys.modules.keys()"
        subprocess.run([sys.executable, "-B", "-c", script], check=True, capture_output=True)

    def test_configured_checksum_paths_follow_host_path_conventions(self):
        config = self.root / "config.json"
        expected = "a" * 64
        fixtures.save(config, {"trusted_paths_sha256": {"./data/recording.zip": expected}})
        resolved = cli.configuration("hr-bias", config)
        self.assertEqual(
            resolved["trusted_paths_sha256"], {str(Path("data/recording.zip")): expected}
        )

    def test_roles_scheduled_denominator(self):
        rows = [
            dict(person="a", session=s, role=r, fold=1) for s, r in (("1", "train"), ("2", "test"))
        ]
        with self.assertRaisesRegex(ValueError, "person"):
            protocol.validate_splits(rows)
        rows[1]["person"] = "b"
        for field in ("wearing_uid", "device_group", "stimulus"):
            copy = [{**r, field: "same"} for r in rows]
            with self.assertRaises(ValueError):
                protocol.validate_splits(copy, True)
        plan = [protocol.target("X", "a", "s", t) for t in (1, 2)]
        paired = protocol.joined(plan, [protocol.decision(plan[0], "C", 0)], ["C"])
        self.assertEqual(["", "missing"], [r["reason"] for r in paired])
        self.assertEqual(protocol.paired({})["lower"], None)
        self.assertAlmostEqual(protocol.paired({"a": 2, "b": 4}, 20)["delta"], 3)

    def test_hr_bias_and_clock_counterexamples(self):
        obj = fixtures.hr_table()
        _, rows = self.run_task("hr-bias", obj)
        self.assertTrue(
            all(
                r["output"] == ""
                for r in rows
                if r["arm"] == "single12" and float(r["target"]) == 12
            )
        )
        self.assertTrue(
            all(
                float(r["actual_issue"]) == float(r["target"]) + 4
                for r in rows
                if r["arm"] == "future4"
            )
        )
        with self.assertRaises(ValueError):
            heart.join_controls(obj["pulse"], obj["controls"] + [obj["controls"][0]])
        raw, extra = heart.join_controls(obj["pulse"], obj["controls"])
        self.assertEqual(raw[1]["control_source_end"], raw[1]["end"] - 2)
        self.assertEqual(len(extra), 4)
        w = heart.weights(["a"] * 9 + ["b", "c"])
        self.assertEqual(heart.wmedian([0] * 9 + [8, 9], w), 8)
        h = np.array([[40.0, 55.0, 80.0]])
        self.assertEqual(heart.quality_mean(h, np.ones((1, 3, 3)), np.arange(3))[0], h.mean())
        band = np.array(heart.gate_band(h[0], 20, 0.5))
        np.testing.assert_array_equal(band + 5, heart.gate_band(h[0], 20, 0.25))

    def test_hr_fit_transfer_label_invariance(self):
        obj = fixtures.advancing_hr()
        out, _ = self.run_task("hr-development", obj, dataset="PPG-DaLiA")
        lock = out / "model.json"
        params = json.loads(lock.read_text())
        self.assertIn(params["winner"], heart.EXTRA + heart.BASE)
        for row in obj["rows"]:
            row["person"] = "external_" + row["person"]
        registry = fixtures.save(self.root / "hr_ext.json", obj)
        _, r = self.run_task("hr-transfer", inputs=dict(registry=registry, lock=str(lock)))
        self.assertTrue(any(v["arm"] == "locked_winner" and v["output"] for v in r))
        from g5.hr_run import predictions

        def predict(rows):
            return [o for _, o, _ in predictions(params["model"], rows)]

        self.assertEqual(predict(obj["rows"]), predict([{**v, "y": 999} for v in obj["rows"]]))

    def test_affect_four_cells_and_variants(self):
        obj = fixtures.affect_rows()
        for task in ("affect-cells", "affect-rules", "affect-representation", "affect-cnn"):
            with self.subTest(task=task):
                out, r = self.run_task(task, obj)
                self.assertTrue(
                    {"early_early", "recent_early", "early_recent", "recent_recent"}.issubset(
                        {v["arm"] for v in r}
                    )
                )
                self.assertTrue((out / "held_label_ceiling.csv").exists())
                spec = json.loads((out / "model.json").read_text())["folds"][0]
                self.assertNotIn("E0", spec["train_ids"])
        rr = affect.enroll(obj["folds"][0]["rows"])
        r = next(v for v in rr if v["role"] == "test")
        cut = r["a"] - r["refs"]["recent"]
        self.assertNotEqual(affect.classify(r, "recent", cut, "none"), 2)
        self.assertEqual(
            affect.classify(r, "recent", cut - 0.1, "none"),
            affect.classify({**r, "label": 100}, "recent", cut - 0.1, "none"),
        )
        self.assertEqual(affect.threshold([], "recent", "margin", 0, {0: [0.1, 0.1]}), float("inf"))

    def test_cnn_future_and_weight_reload(self):
        r = fixtures.affect_rows()["folds"][0]["rows"][0]
        model = fit_cnn([r])
        before = cnn_forward(model, r["wave"], 0.5)[0]
        model = json.loads(json.dumps(model))
        np.testing.assert_array_equal(before, cnn_forward(model, r["wave"], 0.5)[0])
        cutoff = 0.5
        prob = cnn_forward(model, r["wave"], cutoff)[0]
        altered = {k: np.array(v, copy=True) for k, v in r["wave"].items()}
        from g5.representation import RATES

        for k, v in altered.items():
            v[int(cutoff * RATES[k]) :] = 999
        np.testing.assert_array_equal(prob, cnn_forward(model, altered, cutoff)[0])

    def test_episode_clock_gaps_abstention(self):
        s = fixtures.sessions()[1]
        self.assertEqual(events.union([(0, 15), (10, 20), (20, 25)]), [(0, 25)])
        m = events.metrics(s, [(10, 40), (30, 50)], [])
        self.assertEqual(m["false_seconds"], 15)
        none = events.metrics(s, [], [])
        self.assertIsNone(none["precision"])
        self.assertTrue(all(e["censored"] for e in none["episodes"]))
        self.assertEqual(none["recall"], 0)
        gap = {
            **s,
            "issues": [dict(target=5, issue=5, score=1), dict(target=30, issue=31, score=1)],
        }
        self.assertEqual(events.alerts(gap, (2, 1, 0, 0))[0], [])
        self.run_task("stress-episodes", dict(sessions=fixtures.sessions()))

    def test_timing_and_confirmation(self):
        inputs, reg = fixtures.packets(self.root)
        _, rr = self.run_task(
            "packet-policies",
            inputs=inputs,
            clock="synthetic",
            sync_error=0.05,
            cap=4,
            budgets=[1, 2],
        )
        self.assertTrue(any(r["reason"] == "incomplete_enrollment" for r in rr))
        self.assertTrue(any(r["reason"] == "missing_file" for r in rr))
        self.assertTrue(
            all(float(r["remaining"]) >= -1e-8 and float(r["wait_spent"]) <= 4 for r in rr)
        )
        spec = dict(
            folds=[
                dict(
                    fold=1,
                    representation="frozen",
                    encoder=None,
                    train_ids=["D"],
                    cuts=dict(two_margin=0),
                    d=0,
                )
            ]
        )
        lock = fixtures.save(self.root / "locked.json", spec)
        reg.update(
            candidate="two_margin",
            model_sha256=protocol.digest(lock),
            family=["recent_vs_early", "candidate_vs_recent"],
        )
        register = fixtures.save(self.root / "registration.json", reg)
        out, confirm = self.run_task(
            "confirmation",
            inputs={**inputs, "registration": register, "lock": lock},
            clock="synthetic",
        )
        self.assertEqual(len(confirm), 2 * 2 * 4 * 4)
        self.assertEqual(json.loads((out / "verification.json").read_text())["planned_people"], 2)

    def test_locked_waveform_confirmation_cli(self):
        inputs, reg = fixtures.packets(self.root)
        train = fixtures.affect_rows()["folds"][0]["rows"][:3]
        model = fit_cnn(train)
        spec = dict(
            fold=1,
            representation="cnn",
            encoder=model,
            train_ids=["D"],
            cuts={"two_margin": -0.1, "early": 0.1},
            d=0,
        )
        lock = fixtures.save(self.root / "cnn-lock.json", dict(folds=[spec]))
        reg.update(
            candidate="two_margin",
            representation="cnn",
            model_sha256=protocol.digest(lock),
            family=["recent_vs_early", "candidate_vs_recent"],
        )
        _, rows = self.run_task(
            "confirmation",
            inputs={
                **inputs,
                "registration": fixtures.save(self.root / "registered.json", reg),
                "lock": lock,
            },
            clock="synthetic",
        )
        self.assertTrue(
            any(
                r["arm"] == "candidate" and r["output"] and r["candidate_representation"] == "cnn"
                for r in rows
            )
        )

    def test_transfer_and_legacy(self):
        self.run_task("affect-films", dict(rows=fixtures.film_rows()))
        rows = [
            dict(
                dataset=d,
                person="A",
                phase=ph,
                slot=1,
                end=90 if ph == "rest1" else 120,
                fold=1,
                arm="C",
                flag=1,
            )
            for d in ("emp", "emp_decimal", "phys")
            for ph in ("rest1", "rest2")
        ]
        _, rest = self.run_task("affect-rest", dict(rows=rows))
        self.assertTrue(all(r["block"] == "rest2" for r in rest))
        self.run_task(
            "legacy-controls",
            dict(
                rows=[
                    dict(
                        family="correction",
                        source="synthetic",
                        arm="C",
                        person="Q",
                        session="one",
                        end=t,
                        fold=1,
                        label=2,
                        value=v,
                    )
                    for t, v in [(30, 2), (60, 0), (90, 0), (120, 2)]
                ]
            ),
        )

    def test_versioned_comparators(self):
        proof = fixtures.save(self.root / "proof.json", {"synthetic": True})
        version = dict(
            source="synthetic",
            version="0.fixture",
            clock="replay",
            artifacts={"proof.json": protocol.digest(proof)},
        )
        reg = self.root / "targets.csv"
        reg.write_text("person,session,start,end,ecg\nH,x,0,12,60\nH,x,2,14,61\n")
        est = self.root / "estimate.csv"
        est.write_text(
            "person,session,support_start,support_end,end,issue,bpm\nH,x,0,12,12,12,60\n"
        )
        ver = fixtures.save(self.root / "spama.json", {**version, "algorithm": "SpaMaPlus"})
        _, rows = self.run_task(
            "spama", inputs=dict(registry=str(reg), scores=str(est), version=ver)
        )
        self.assertEqual(len(rows), 2)
        s = fixtures.sessions()[1]
        arms = [f"C{i}" for i in range(6)]
        s["issues"] = [{**r, "scores": dict.fromkeys(arms, r["score"])} for r in s["issues"]]
        stream = fixtures.save(self.root / "rcp.json", dict(sessions=[s]))
        marker = protocol.digest(proof)
        scores = protocol.digest(stream)
        spec = {
            **version,
            "split_sha256": marker,
            "configuration_sha256": marker,
            "weights_sha256": marker,
            "scores_sha256": scores,
            "artifacts": {**version["artifacts"], "rcp.json": scores},
            "policies": dict.fromkeys(arms, [1, 1, 0, 0]),
        }
        self.run_task(
            "rcp-controls",
            inputs=dict(
                registry=stream, version=fixtures.save(self.root / "rcp_version.json", spec)
            ),
        )
