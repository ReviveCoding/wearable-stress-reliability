"""Counterexamples on invented participants, with normal CLI artifacts in temporary directories."""

import contextlib
import copy
import csv
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import integrated_fixtures as fx
import numpy as np

from g5 import cli, confirmation, events, heart, hr_run, protocol
from g5 import arrival_pilot as pilot


def table(out, name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(out / name, "rt", newline="") as f:
        return list(csv.DictReader(f))


def one(rows, **match):
    [result] = [r for r in rows if all(r[k] == v for k, v in match.items())]
    return result


def write_blocks(path, blocks):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(blocks[0]))
        writer.writeheader()
        writer.writerows(blocks)


class AuditFixes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def task(self, task, name, data=None, paths=None, **options):
        paths = dict(paths or {})
        if data is not None:
            paths["registry"] = fx.save(self.root / (name + "_data.json"), protocol.clean(data))
        cfg = fx.save(
            self.root / (name + ".json"),
            dict(inputs=paths, adapter="json", historical=False, draws=40, **options),
        )
        out = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["run", task, "--config", cfg, "--output", str(out)]), 0)
        verification = json.loads((out / "verification.json").read_text())
        self.assertEqual(verification["failures"], [])
        self.assertEqual(
            verification["disposition"], (out / "decision.md").read_text().splitlines()[0]
        )
        return out

    def test_mae_direction_and_own_support(self):
        obj = fx.hr_table()
        for r in obj["pulse"]:
            for offset in (-4, -2, 0, 2, 4):
                r["offset_" + str(offset)] = r["ecg_hr"] - 3
        out = self.task("hr-bias", "bias", obj)
        summary = table(out, "summary.csv")
        mae = one(summary, arm="single8", metric="MAE", slice="all")
        pair = json.loads(mae["paired_candidate_minus_bias"])
        counts = one(summary, arm="single8", metric="person_outcomes_vs_bias", slice="all")
        for k, expected in dict(improved=0, tied=0, worse=4, n=4).items():
            self.assertEqual(pair[k], expected)
            self.assertEqual(int(counts[k]), expected)
        self.assertEqual(pair["delta"], 3)
        recall = protocol.paired(dict(pos=1, tie=0, neg=-0.5))
        self.assertEqual([recall[k] for k in ("improved", "tied", "worse")], [1, 1, 1])
        self.assertEqual(int(mae["matched"]), 16)
        self.assertEqual(one(summary, arm="future4", metric="MAE", slice="all")["issued"], "20")
        self.assertEqual(one(summary, arm="single8", metric="own_coverage")["issued"], "20")

        rows, _ = heart.join_controls(obj["pulse"], obj["controls"])
        wave = np.sin(2 * np.pi * 1.5 * np.arange(20 * 64) / 64)
        wave[8 * 64 : 12 * 64] = np.nan
        signal = next(heart.raw_rows("H0", "partial", wave, None, [20]))
        self.assertEqual(
            (signal["single8"], signal["single12"], signal["estimates"]), (90, None, [])
        )
        legacy = dict(signal)
        del legacy["single8"]
        self.assertEqual(heart.predict({}, legacy)[0]["single8"], 90)
        rows.extend([{**signal, "y": 90}, dict(person="H0", session="absent", end=20, y=None)])
        out = self.task("hr-bias", "partial", dict(rows=rows))
        decisions = table(out, "decisions.csv.gz")
        partial = [r for r in decisions if r["session"] == "partial"]
        self.assertEqual(float(one(partial, arm="single8")["output"]), 90)
        self.assertEqual(one(partial, arm="single8")["acquisition_start"], "12")
        self.assertEqual(
            one(partial, arm="past_mean")["reason"], "missing_three_estimates_or_features"
        )
        self.assertEqual(one(partial, arm="single12")["reason"], "missing_12s_estimate")
        self.assertFalse(one(decisions, session="absent", arm="single8")["output"])
        summary = table(out, "summary.csv")
        cov = one(summary, arm="single8", metric="own_coverage")
        self.assertEqual((cov["issued"], cov["planned"]), ("21", "22"))
        self.assertEqual(one(summary, arm="single8", metric="MAE", slice="all")["matched"], "16")

    def test_stress_marker_time_and_policy_frontier(self):
        codes = np.repeat([0, 1, 2, 3, 4, 5, 6, 7], 700)
        for meditation, non in ((False, [(1, 2), (3, 4)]), (True, [(1, 2), (3, 5)])):
            with (
                patch("g5.events.publisher_sessions", return_value=[("S5", {"label": codes})]),
                patch(
                    "g5.affect_run.archived",
                    return_value=[
                        dict(
                            fold=1,
                            chest_origin_samples={"S5": 57 * 700 + 350},
                            rows=[dict(person="S5", role="test", phase="unused")],
                        )
                    ],
                ),
            ):
                [s] = events.real_sessions(
                    dict(include_meditation_as_nonstress=meditation), dict(public_zip="synthetic")
                )
            self.assertEqual(s["nonstress"], [(57.5 + a, 57.5 + b) for a, b in non])
            self.assertEqual(s["stress"], [(59.5, 60.5)])
            self.assertEqual(s["span"], [57.5, 65.5])
            self.assertEqual(s["issues"], [dict(target=60, issue=None, score=None)])
        for extra in (0, 240):
            base = dict(
                span=[0, 90 + extra],
                stress=[[60, 90]],
                nonstress=[[0, 40], [25, 60]],
                issues=[dict(target=t, issue=t, score=v) for t, v in [(0, 1), (30, -1), (60, 1)]],
                session="s",
                fold=1,
                hop=30,
            )
            if extra:
                base["issues"].append(dict(target=120, issue=120, score=1))
            sessions = [
                dict(base, person=p, role=role) for p, role in (("P", "policy"), ("S5", "test"))
            ]
            out = self.task("stress-episodes", "stress" + str(extra), dict(sessions=sessions))
            r = one(table(out, "session_metrics.csv"), arm="independent")
            self.assertEqual(
                [
                    float(r[k])
                    for k in (
                        "wear_seconds",
                        "stress_seconds",
                        "nonstress_seconds",
                        "unknown_seconds",
                    )
                ],
                [90 + extra, 30, 60, extra],
            )
            self.assertEqual(
                [
                    float(r[k])
                    for k in (
                        "false_seconds",
                        "false_minutes_per_hour",
                        "unknown_alarm_seconds",
                        "unknown_only_alerts",
                    )
                ],
                [30, 30, 30 if extra else 0, int(bool(extra))],
            )
            summary = one(table(out, "summary.csv"), arm="independent", metric="duration_recall")
            self.assertEqual(
                (float(summary["false_minutes_per_nonstress_hour"]), summary["at_most_8"]),
                (30, "False"),
            )
            policies = table(out, "policy_frontier.csv")
            self.assertEqual(float(one(policies, policy="[1, 1, 0, 0]")["burden"]), 30)
            if extra:
                d = one(table(out, "decisions.csv.gz"), arm="independent", target="120")
                self.assertEqual((d["label"], d["output"]), ("", "True"))
        zero = events.metrics(dict(span=[0, 5], stress=[], nonstress=[], issues=[]), [(0, 5)], [])
        self.assertIsNone(zero["false_minutes_per_hour"])
        self.assertEqual(zero["unknown_only_alerts"], 1)
        self.assertFalse(events.screens([], 0, 0)["pass_all"])

    def test_affect_prefix_and_quality_abstention(self):
        obj = fx.affect_rows()
        # E0 has both anchors but fails the quality gate. E1 loses a reference and a test signal.
        for r in obj["folds"][0]["rows"]:
            if r["person"] == "E0" and r["phase"] == "recent":
                r["motion"] = 20
            if r["person"] == "E1" and r["end"] in (180, 210):
                r["p"] = None
        out = self.task("affect-rules", "quality", obj)
        dec = table(out, "decisions.csv.gz")
        parts = table(out, "participants.csv")
        for arm, issued, abstain in [
            ("recent_recent", 6, 0),
            ("quality_strict", 0, 6),
            ("quality_fallback", 6, 0),
        ]:
            r = one(parts, arm=arm, person="E0")
            self.assertEqual(
                [
                    int(r[k])
                    for k in (
                        "planned_tests",
                        "issued_tests",
                        "algorithmic_abstentions",
                        "unavailable",
                    )
                ],
                [6, issued, abstain, 0],
            )
        row = one(dec, arm="recent_recent", person="E0", target="210")
        self.assertEqual(
            [
                float(row[k])
                for k in (
                    "acquisition_start",
                    "acquisition_end",
                    "target",
                    "scheduled_issue",
                    "actual_issue",
                )
            ],
            [180, 202, 210, 210, 210],
        )
        self.assertEqual(
            one(dec, arm="quality_strict", person="E0", target="210")["reason"], "quality_rejected"
        )
        self.assertEqual(
            one(dec, arm="quality_fallback", person="E0", target="210")["reference_source"], "early"
        )
        r = one(dec, arm="quality_strict", person="E1", target="210")
        self.assertEqual((r["reason"], r["technical_available"]), ("missing_test_signal", "False"))
        self.assertEqual(
            one(dec, arm="quality_strict", person="E1", target="240")["reason"],
            "incomplete_enrollment",
        )
        self.assertEqual(
            one(dec, arm="quality_fallback", person="E1", target="240")["reference_source"], "early"
        )

    def test_affect_cnn_cli_ignores_samples_from_202(self):
        from g5.representation import RATES, cnn_forward

        obj = fx.affect_rows()
        row = next(r for r in obj["folds"][0]["rows"] if r["person"] == "E0" and r["end"] == 210)
        row["cutoff"] = 22
        wave = {
            ch: np.resize(row["wave"][ch], (30 * hz, 3 if ch == "ACC" else 1))
            for ch, hz in RATES.items()
        }
        row["wave"] = wave
        paths = {
            "activation": fx.save(
                self.root / "activation.json",
                dict(development_only=True, remaining_held_person_errors=["synthetic"]),
            )
        }
        records = []
        features = []
        for tag in ("original", "changed"):
            if tag == "changed":
                for ch, hz in RATES.items():
                    wave[ch][22 * hz :] = -777
            out = self.task("affect-cnn", "cnn_" + tag, obj, paths)
            dec = one(
                table(out, "decisions.csv.gz"), arm="cnn_recent_recent", person="E0", target="210"
            )
            self.assertEqual(
                [float(dec[k]) for k in ("acquisition_end", "actual_issue")], [202, 210]
            )
            records.append(dec)
            model = next(
                f["encoder"]
                for f in json.loads((out / "model.json").read_text())["folds"]
                if f["representation"] == "cnn"
            )
            features.append(cnn_forward(model, wave, 22)[1])
        self.assertEqual(*records)
        np.testing.assert_array_equal(*features)

    def test_development_lock_is_required_before_scoring(self):
        development = fx.raw_hr()
        out = self.task("hr-development", "no_rapid", development)
        lock = json.loads((out / "model.json").read_text())
        self.assertEqual(
            (lock["winner"], lock["development"]["disposition"]),
            ("direct_residual", "inconclusive"),
        )
        self.assertIsNone(lock["development"]["candidate"]["rapid_delta"])
        self.assertEqual(
            lock["development"], json.loads((out / "verification.json").read_text())["development"]
        )
        registry = fx.save(
            self.root / "external_counterexample.json",
            {"rows": [{**r, "person": "external_" + r["person"]} for r in development["rows"]]},
        )
        settings = fx.save(
            self.root / "blocked.json",
            dict(adapter="json", inputs=dict(registry=registry, lock=str(out / "model.json"))),
        )
        dest = self.root / "blocked_transfer"
        with (
            self.assertRaises(SystemExit) as error,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            cli.main(["run", "hr-transfer", "--config", settings, "--output", str(dest)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("development advance", stderr.getvalue())
        self.assertFalse(dest.exists())
        retained = fx.advancing_hr()
        for r in retained["rows"]:
            r["y"] = float(np.mean(r["estimates"]))
        retained_out = self.task("hr-development", "retain", retained)
        retained_model = json.loads((retained_out / "model.json").read_text())
        self.assertEqual(retained_model["development"]["disposition"], "retain baseline")
        external = fx.advancing_hr()
        out = self.task("hr-development", "has_rapid", external)
        valid = json.loads((out / "model.json").read_text())
        self.assertEqual(
            (valid["winner"], valid["development"]["disposition"]), ("single12", "advance")
        )
        self.assertEqual(
            protocol.digest(out / "model.json"),
            json.loads((out / "run.json").read_text())["model_artifact_sha256"],
        )
        for r in external["rows"]:
            r["person"] = "external_" + r["person"]
        paths = dict(lock=str(out / "model.json"))
        passed = self.task("hr-transfer", "external", external, paths)
        self.assertEqual((passed / "decision.md").read_text().splitlines()[0], "advance")
        self.assertEqual(
            one(table(passed, "summary.csv"), arm="locked_winner", metric="MAE", slice="all")[
                "matched"
            ],
            "20",
        )
        for r in external["rows"]:
            r["y"] = None
        failed = self.task("hr-transfer", "unscored", external, paths)
        self.assertEqual((failed / "decision.md").read_text().splitlines()[0], "inconclusive")
        for mutation in (
            "no_rapid",
            "retain baseline",
            "legacy",
            "different_candidate",
            "different_model",
            "changed_code",
            "missing_evidence",
        ):
            bad = copy.deepcopy(lock if mutation == "no_rapid" else valid)
            if mutation == "retain baseline":
                bad = retained_model
            elif mutation == "legacy":
                del bad["development"]
            elif mutation == "different_candidate":
                bad["development"]["candidate"]["arm"] = "past_mean"
            elif mutation == "different_model":
                bad["model"]["bias"] += 1
            elif mutation == "changed_code":
                bad["provenance"]["code"]["g5/heart.py"] = "0" * 64
            elif mutation == "missing_evidence":
                bad["development"]["candidate"]["rapid_delta"] = None
            paths = dict(lock=fx.save(self.root / "invalid_lock.json", bad))
            with (
                self.subTest(mutation=mutation),
                patch("g5.hr_run.data", side_effect=AssertionError("external loader reached")),
                self.assertRaisesRegex(ValueError, "advance|code mismatch"),
            ):
                hr_run.run(cli.configuration("hr-transfer"), paths)
        with (
            patch("g5.hr_run.predictions", side_effect=AssertionError("external scoring reached")),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            hr_run.run(
                dict(cli.configuration("hr-transfer"), adapter="json"),
                dict(
                    lock=str(out / "model.json"),
                    registry=fx.save(self.root / "overlap.json", development),
                ),
            )

    def test_case_bracket_preserves_each_side(self):
        rows = []
        for person, scores in [
            ("left", [0, 1, None]),
            ("right", [None, 1, 0]),
            ("both", [0, 1, 2]),
            ("absent", [0, 1]),
        ]:
            for r, score in zip((v for v in fx.film_rows() if v["study"] == "CASE"), scores):
                rows.append({**r, "person": person, "score": score})
        out = self.task("affect-films", "case", dict(rows=rows))
        dec = table(out, "decisions.csv.gz")
        for p, values in [
            ("left", ["1.0", "", ""]),
            ("right", ["", "1.0", ""]),
            ("both", ["1.0", "0.0", "0.5"]),
            ("absent", ["1.0", "", ""]),
        ]:
            self.assertEqual(
                [
                    one(dec, person=p, arm=a)["output"]
                    for a in ("before", "after", "symmetric_bracket")
                ],
                values,
            )
        self.assertEqual(one(dec, person="absent", arm="after")["reason"], "missing_control_block")
        r = one(table(out, "summary.csv"), arm="symmetric_bracket", excluded_film="")
        self.assertEqual((r["valid_pairs"], r["value"]), ("1", "0.5"))
        p = one(table(out, "participants.csv"), arm="symmetric_bracket", person="left")
        self.assertEqual(
            (p["planned"], p["issued"], p["valid_pairs"], p["concordance"]), ("1", "0", "0", "")
        )

    def test_packet_policy_is_invariant_to_self_report(self):
        paths, _ = fx.packets(self.root)
        manifest = Path(paths["manifest"])
        blocks = [
            r
            for r in table(self.root, "blocks.csv")
            if r["subject"] == "P0" and r["session"] == "one"
        ]
        outputs = []
        for state in ("valid", "blank", "ambiguous"):
            for r in blocks:
                if state != "valid" and r["role"] in ("amusement", "neutral"):
                    r["self_amusement"] = r["self_neutrality"] = "" if state == "blank" else "4"
            write_blocks(manifest, blocks)
            out = self.task(
                "packet-policies",
                "packet_" + state,
                paths=paths,
                clock="synthetic",
                policies=["fixed8", "uniform"],
                budgets=[2],
            )
            dec = table(out, "decisions.csv.gz")
            snap = []
            for arm in (
                "synthetic_fixed8_w0_fixed_recent",
                "synthetic_uniform_w2_conservative_recent",
            ):
                tests = [r for r in dec if r["arm"] == arm and r["anchor"] == "False"]
                self.assertEqual(len(tests), 4)
                self.assertTrue(all(r["output"] and r["feature_hash"] for r in tests))
                self.assertEqual(sum(bool(r["label"]) for r in tests), 4 if state == "valid" else 0)
                self.assertEqual(one(table(out, "participants.csv"), arm=arm)["issued_tests"], "4")
                if "uniform" in arm:
                    self.assertGreater(sum(float(r["wait_spent"]) for r in tests), 0)
                snap.extend(
                    tuple(
                        r[k]
                        for k in (
                            "target",
                            "output",
                            "feature_hash",
                            "actual_issue",
                            "wait_spent",
                            "remaining",
                            "reference_value",
                        )
                    )
                    for r in dec
                    if r["arm"] == arm
                )
            outputs.append(snap)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[1], outputs[2])
        # For target 210 the exclusive sample stop is 202*hz in each channel.
        arrays = pipeline_arrays(self.root / "P0_one.npz")
        before, _ = pilot.feature_window(arrays, None, 180, 210)
        from g5.timing import predictor

        pred = predictor(paths)
        probs, feature_hash = pred(before)
        for ch, (hz, _, _) in pilot.CHANNELS.items():
            arrays[ch][202 * hz :] = 123
        after, _ = pilot.feature_window(arrays, None, 180, 210)
        self.assertEqual(feature_hash, pred(after)[1])
        np.testing.assert_array_equal(probs, pred(after)[0])
        blocks[-1]["disposition"] = "withdrawn"
        blocks[-2]["stimulus"] = ""
        write_blocks(manifest, blocks)
        _, _, states = pilot.plan(blocks)
        self.assertEqual((states["withdrawn"], states["missing_stimulus"]), (1, 1))

    def test_confirmation_label_join_and_single_person_interval(self):
        paths, reg = fx.packets(self.root)
        manifest = Path(paths["manifest"])
        blocks = [r for r in table(self.root, "blocks.csv") if r["subject"] == "P0"]
        reg["participants"].pop("P1")
        reg["policy"] = "fixed8"
        coef = np.zeros((6, 3))
        coef[0, 2] = 1
        fx.save(
            Path(paths["model"]),
            dict(coef=coef.tolist(), bias=[0, -2, 0], cuts=dict(early=0.5, recent=0.5)),
        )
        for visit in reg["participants"]["P0"]:
            path = self.root / ("P0_" + visit + ".npz")
            arrays = pipeline_arrays(path)
            for b in blocks:
                if b["session"] == visit:
                    lo, hi = int(b["start_s"]) * 64, int(b["stop_s"]) * 64
                    arrays["BVP"][lo:hi] = {
                        "baseline": 2,
                        "update": 0,
                        "amusement": 1,
                        "neutral": 0,
                    }[b["role"]]
            np.savez(path, **arrays)
        snapshots = []
        for src in ("block", "unknown", "registry", "missing_visit"):
            if src == "unknown":
                for b in blocks:
                    b["self_amusement"] = b["self_neutrality"] = ""
            if src == "registry":
                for plan in reg["participants"]["P0"].values():
                    for t in plan["targets"]:
                        t["label"] = int(t["role"] == "amusement")
            write_blocks(
                manifest, [r for r in blocks if src != "missing_visit" or r["session"] == "one"]
            )
            paths["registration"] = fx.save(self.root / "registration.json", reg)
            out = self.task("confirmation", "confirm_" + src, paths=paths)
            v = json.loads((out / "verification.json").read_text())
            primary = one(
                table(out, "summary.csv"), arm="recent", metric="participant_recall_delta"
            )
            paired = json.loads(primary["paired"])
            self.assertEqual(v["disposition"], "inconclusive")
            self.assertEqual(
                (primary["passes"], paired["lower"], paired["upper"]), ("False", None, None)
            )
            dec = table(out, "decisions.csv.gz")
            self.assertEqual(len([r for r in dec if r["arm"] == "fallback"]), 8)
            if src in ("block", "registry"):
                self.assertEqual(
                    (v["eligible_people"], paired["delta"], primary["pooled_neutral"]),
                    (1, 1, "0.0"),
                )
                snapshots.append(
                    (
                        [
                            tuple(r[k] for k in ("arm", "session", "target", "output", "label"))
                            for r in dec
                        ],
                        table(out, "visit_conditions.csv"),
                        primary,
                    )
                )
            else:
                self.assertEqual((v["eligible_people"], paired["n"], paired["delta"]), (0, 0, None))
                if src == "missing_visit":
                    self.assertEqual(sum(r["reason"] == "absent_scheduled_target" for r in dec), 12)
        self.assertEqual(*snapshots)
        reg["participants"]["P0"]["one"]["targets"][0]["label"] = 1
        fx.save(Path(paths["registration"]), reg)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            confirmation.run(dict(cli.configuration("confirmation"), adapter="json"), paths)

    def test_confirmatory_sequence_and_neutral_limits(self):
        cfg = dict(draws=40, seed=517)
        rows = [
            protocol.decision(protocol.target("X", p, s, t, label=label), arm, value)
            for p in ("a", "b", "c")
            for s in ("one", "two")
            for t, label in enumerate((0, 1, 1))
            for arm, value in (
                ("early", 0),
                ("recent", int(t == 1)),
                ("candidate", int(label == 1)),
            )
        ]
        reg = dict(participants={p: {} for p in ("a", "b", "c")})
        primary = confirmation.pair_report(rows, "recent", "early", set(reg["participants"]), cfg)
        self.assertEqual(
            (primary["paired"]["lower"], primary["paired"]["upper"], primary["passes"]),
            (0.5, 0.5, True),
        )
        self.assertTrue(confirmation.candidate_endpoint(rows, reg, cfg)["passes"])
        for r in rows:
            if r["arm"] == "recent" and r["label"] == 0:
                r["output"] = 1
        self.assertFalse(
            confirmation.pair_report(rows, "recent", "early", set(reg["participants"]), cfg)[
                "passes"
            ]
        )

    def test_registered_family_requires_both_comparisons_on_cli(self):
        paths, reg = fx.packets(self.root)
        blocks = table(self.root, "blocks.csv")
        template = pipeline_arrays(self.root / "P0_two.npz")
        # The portable C model reads only the BVP mean. One of each visit's amusement
        # blocks lies between the candidate and recent cutoffs, the other exceeds both.
        for person, visits in reg["participants"].items():
            for visit in visits:
                arrays = {ch: x.copy() for ch, x in template.items()}
                seen = 0
                for b in blocks:
                    if (b["subject"], b["session"]) != (person, visit):
                        continue
                    val = 2 if b["role"] == "baseline" else 0
                    if b["role"] == "amusement":
                        val = 1 if not seen else 0.25
                        seen += 1
                    arrays["BVP"][64 * int(b["start_s"]) : 64 * int(b["stop_s"])] = val
                np.savez(self.root / f"{person}_{visit}.npz", **arrays)
        spec = dict(
            fold=1, representation="frozen", train_ids=["D"], cuts=dict(two_margin=0.1), d=0
        )
        paths["lock"] = fx.save(self.root / "candidate.json", dict(folds=[spec]))
        reg.update(
            policy="fixed8",
            candidate="two_margin",
            family=["recent_vs_early", "candidate_vs_recent"],
            model_sha256=protocol.digest(paths["lock"]),
        )
        paths["registration"] = fx.save(self.root / "reg.json", reg)
        coef = np.zeros((6, 3))
        coef[0, 2] = 1
        for tag, early, expected in [("both_pass", 0.5, True), ("primary_tied", -1.5, False)]:
            fx.save(
                Path(paths["model"]),
                dict(coef=coef.tolist(), bias=[0, -2, 0], cuts=dict(early=early, recent=0.5)),
            )
            out = self.task("confirmation", tag, paths=paths)
            summary = table(out, "summary.csv")
            primary = one(summary, metric="participant_recall_delta", arm="recent")
            candidate = one(summary, metric="participant_recall_delta", arm="candidate")
            self.assertEqual((primary["people"], primary["passes"]), ("2", str(expected)))
            self.assertEqual(
                (candidate["passes"], candidate["hierarchical_success"]), ("True", str(expected))
            )
            self.assertEqual(
                json.loads((out / "verification.json").read_text())["disposition"],
                "advance" if expected else "inconclusive",
            )

    def test_all_default_plans_cannot_open_inputs_or_create_outputs(self):
        tasks = json.loads(cli.CATALOG.read_text())["tasks"]
        open_file = Path.open
        allowed = {cli.CATALOG, cli.ROOT / "configs/protocol.json"}

        def guard(path, *args, **kw):
            if path not in allowed:
                raise AssertionError("unexpected read: " + str(path))
            return open_file(path, *args, **kw)

        out = self.root / "never_created" / "out"
        with (
            patch.object(Path, "open", guard),
            patch.object(Path, "mkdir", side_effect=AssertionError("mkdir")),
            patch.object(cli, "execute", side_effect=AssertionError("execute")),
        ):
            for task in tasks:
                parsed = []
                for action in ("plan", "preflight"):
                    with contextlib.redirect_stdout(io.StringIO()) as f:
                        code = cli.main([action, task, "--output", str(out)])
                    report = json.loads(f.getvalue())
                    self.assertEqual(code, 2 if action == "preflight" and report["missing"] else 0)
                    parsed.append(report)
                self.assertEqual(*parsed)
        self.assertFalse(out.parent.exists())


def pipeline_arrays(path):
    with np.load(path, allow_pickle=False) as signals:
        return {ch: signals[ch] for ch in pilot.CHANNELS}
