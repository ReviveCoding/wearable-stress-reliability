import csv
import tempfile
import unittest
from pathlib import Path

import integrated_fixtures as fx
import numpy as np

from g5 import affect, affect_run, cli, events, heart, timing
from g5.external_candidate import apply
from g5.protocol import decision, target
from g5.registry import reconcile


class DesignEdges(unittest.TestCase):
    def test_hr_control_alignment_is_local_to_each_wearing(self):
        obj = fx.hr_table()
        pulse = [{**r, "session": session} for session in ("a", "b") for r in obj["pulse"][:3]]
        controls = [{**r, "session": "b", "center_full12": 90} for r in obj["controls"][:3]]
        rows, extra = heart.join_controls(pulse, controls)
        self.assertEqual([r["single12"] for r in rows], [None, None, None, None, 90, 90])
        self.assertEqual([r["session"] for r in rows], ["a"] * 3 + ["b"] * 3)
        self.assertEqual(extra, [dict(person="H0", session="b", end=18, reason="control_only")])
        with self.assertRaisesRegex(ValueError, "session"):
            heart.join_controls(pulse, obj["controls"][:3])

    def test_offset_error_missing_peak_future_cutoff_and_gap_reset(self):
        obj = fx.hr_table()
        shifted = [{**r, "target_end_s": r["target_end_s"] + 2} for r in obj["controls"]]
        with self.assertRaisesRegex(ValueError, "offset"):
            heart.join_controls(obj["pulse"], shifted)
        self.assertFalse(heart.peaks(np.zeros(512))[0])
        hz = 64
        t = np.arange(24 * hz) / hz
        sig = np.sin(2 * np.pi * 1.5 * t) + 0.5 * np.sin(2 * np.pi * 2.1 * t)
        a = list(heart.raw_rows("P", "one", sig, None, [12, 14, 22]))
        sig[14 * hz :] = 999.0
        b = list(heart.raw_rows("P", "one", sig, None, [12, 14, 22]))
        self.assertEqual(a[:2], b[:2])
        self.assertIsNone(a[-1]["rest"])
        band = heart.union_bands([(50, 55), (52, 60), (70, 75)])
        self.assertEqual((band["total_width"], band["envelope"]), (15, (50, 75)))

    def test_test_labels_never_change_learned_affect_predictions(self):
        data = fx.affect_rows()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            fx.save(path, data)
            inputs = dict(registry=str(path))
            cfg = cli.configuration("affect-rules")
            cfg.update(adapter="json", historical=False, draws=5)
            a = affect_run.run(cfg, inputs)
            for r in data["folds"][0]["rows"]:
                if r["role"] == "test":
                    r["label"] = (r["label"] + 1) % 3
            fx.save(path, data)
            b = affect_run.run(cfg, inputs)
            self.assertEqual(a["lock"], b["lock"])
            self.assertEqual(
                [r["output"] for r in a["decisions"]], [r["output"] for r in b["decisions"]]
            )

    def test_two_margin_ties_oof_guard_and_unavailable_enrollment(self):
        rows = affect.enroll(fx.affect_rows()["folds"][0]["rows"])
        tr = [r for r in rows if r["role"] == "train"]
        with self.assertRaisesRegex(ValueError, "out of person"):
            affect.choose_d([{**r, "model_fit_ids": [r["person"]]} for r in tr])
        # All candidates separate these examples equally: zero is the predeclared winner.
        direct = [
            dict(
                person=p,
                model_fit_ids=["x"],
                label=label,
                a=3 if label == 2 else 0,
                b=3,
                arg=0,
                refs={"recent": 0},
            )
            for p in ("a", "b")
            for label in (0, 1, 2)
        ]
        self.assertEqual(affect.choose_d(direct), 0.0)
        sample = rows[0]
        bad = {**sample, "refs": {"early": 0}}
        self.assertEqual(affect.choose_reference(bad, "trajectory", None, True), "early")
        self.assertIsNone(affect.choose_reference(bad, "trajectory", None, False))

    def test_target_registry_missing_whole_person(self):
        r = target("d", "A", "s", 1, fold=1, confirmed_positive=True, label=1)
        s = {**r, "person": "B"}
        split = [dict(dataset="d", person=p, session="s", fold=1, role="test") for p in ("A", "B")]
        result = dict(
            splits=split[:1], decisions=[decision(r, "c", 1)], summary=[], verification={}
        )
        obj = reconcile(result, dict(targets=[{**v, "arm": "c"} for v in (r, s)], splits=split))
        self.assertIsNone(obj["decisions"][1]["output"])
        self.assertEqual(obj["summary"][0]["confirmed_positive_system_recall"], 0.5)

    def test_coverage_frontier_pilot_planning_and_rcp_probabilities(self):
        from g5.confirmation import pilot_size
        from g5.controls import raw_comparison
        from g5.hr_run import matched_coverage

        points = [
            dict(
                person=str(i),
                lo=60,
                y=float(y),
                symmetric_20=(55.0, 75.0),
                translated_20=(60.0, 80.0),
            )
            for i, y in enumerate((55, 60, 75, 80, 85))
        ]
        bands = matched_coverage(points)
        self.assertEqual(len(bands), 2)
        self.assertTrue(all(abs(r["achieved"] - 0.8) < 1e-9 for r in bands))
        self.assertEqual(pilot_size([], 0, 1)["status"], "insufficient pilot")
        self.assertGreater(pilot_size([-0.1, 0.2, 0.1], 2, 3)["recruit"], 2)
        rows = [
            dict(
                person="p",
                session="s",
                target=i,
                fold=1,
                arm=arm,
                original_class=i,
                raw_argmax=i if arm == "C1" else 0,
            )
            for arm in ("C1", "C2")
            for i in range(3)
        ]
        self.assertGreater(raw_comparison(rows)[0]["delta_C1_C2"], 0)

    def test_negative_release_expiry_and_rcp_screens(self):
        s = dict(
            span=[0, 37],
            hop=10,
            stress=[[5, 15]],
            issues=[
                dict(target=t, issue=t, score=score) for t, score in [(5, 1), (8, -1), (27, 1)]
            ],
        )
        self.assertEqual(events.alerts(s, (1, 1, 0, 0)), ([(5, 8), (27, 37)], [5, 27]))
        self.assertFalse(
            events.screens([dict(person="S5", detected=True, delay=61)], 0, 20)["pass_all"]
        )
        self.assertFalse(
            events.screens([dict(person="S5", detected=True, delay=20)], 10, 20)["pass_all"]
        )

    def test_sync_uncertainty_receipt_at_deadline_and_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, _ = fx.packets(root)
            issues = {
                str(float(end)): {"issued_s": end + 0.5} for end in (30, 60, 90, 150, 180, 210)
            }
            issues["240.0"] = {"issued_s": 241.0, "display_s": 241.2}
            meta = {"markers": [[0, 0], [340, 340]], "bound_s": 0.125, "issues": issues}
            fx.save(root / "P0_two.clock.json", meta)
            s = next(
                r
                for r in timing.load_sessions(inputs)
                if r["person"] == "P0" and r["session"] == "two"
            )
            pred = timing.predictor(inputs)

            def policy(sync):
                return timing.session_policy(
                    s, pred, "observed", 0, 4, sync, False, "synthetic", "test"
                )

            row = next(r for r in policy(0) if r["target"] == 240)
            self.assertEqual((row["actual_issue"], row["display_s"]), (241, 241.2))
            self.assertEqual(row["acquisition_end_allowed"], 232.0)
            self.assertIsNotNone(row["output"])
            other = next(r for r in policy(0.125) if r["target"] == 240)
            self.assertEqual(other["output"], row["output"])
            source = root / "P0_two.receipts.csv"
            with source.open() as f:
                rr = list(csv.DictReader(f))
            # An extra matching packet after issue cannot change the frozen prefix or prior abstention.
            rr.append({**rr[-1], "received_s": "341"})
            with source.open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=rr[0].keys())
                wr.writeheader()
                wr.writerows(rr)
            ss = next(
                r
                for r in timing.load_sessions(inputs)
                if r["person"] == "P0" and r["session"] == "two"
            )
            after = next(
                r
                for r in timing.session_policy(
                    ss, pred, "observed", 0, 4, 0, False, "synthetic", "test"
                )
                if r["target"] == 240
            )
            self.assertEqual(row["feature_hash"], after["feature_hash"])
            self.assertEqual(row["output"], after["output"])

    def test_five_session_frozen_pilot_denominators(self):
        from test_arrival_pilot import ArrivalPilotTests

        case = ArrivalPilotTests()
        case.setUp()
        try:
            case.blocks(["normal", "late", "absent", "partial", "late_anchor"])
            case.inputs("partial", omit="EDA")
            for s in ("normal", "late", "late_anchor"):
                receipts = case.inputs(s)
                if s == "late":
                    next(r for r in receipts if r[0] == "EDA" and r[3] == 291 * 4)[5] = 301.0
                if s == "late_anchor":
                    next(r for r in receipts if r[0] == "TEMP" and r[3] == 171 * 4)[5] = 181.0
                case.log(receipts, s)
            portable = fx.save(
                case.root / "scorer.json",
                dict(
                    coef=(np.arange(18).reshape(6, 3) / 100).tolist(),
                    bias=[0.1, 0.2, -0.1],
                    cuts={"early": 0.1, "recent": 0.2},
                ),
            )
            inputs = dict(raw=str(case.root), manifest=str(case.manifest), model=portable)
            cfg = cli.configuration("packet-policies")
            cfg.update(clock="synthetic", policies=["fixed8", "immediate"], budgets=[0])
            report = timing.run(cfg, inputs)
            for name, n in (("fixed8", 9), ("immediate", 5)):
                g = [
                    r
                    for r in report["decisions"]
                    if name in r["arm"] and r["arm"].endswith("_recent")
                ]
                self.assertEqual(sum(r["anchor"] for r in g), 30)
                tests = [r for r in g if not r["anchor"]]
                self.assertEqual(len(tests), 15)
                self.assertEqual(sum(r["output"] is not None for r in tests), n)
            fixed = {
                (r["person"], r["target"]): r
                for r in report["decisions"]
                if "fixed8" in r["arm"] and r["arm"].endswith("_recent")
            }
            for r in report["decisions"]:
                if (
                    "immediate" in r["arm"]
                    and r["arm"].endswith("_recent")
                    and r["output"] is not None
                ):
                    base = fixed[r["person"], r["target"]]
                    for field in ("feature_hash", "reference_value", "masks", "output"):
                        self.assertEqual(base[field], r[field])
                    np.testing.assert_array_equal(base["probabilities"], r["probabilities"])
        finally:
            case.doCleanups()

    def test_colliding_wearings_short_blocks_and_unknown_ratings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, _ = fx.packets(root)
            path = Path(inputs["manifest"])
            with path.open() as f:
                orig = list(csv.DictReader(f))
            base = [r for r in orig if r["subject"] == "P0" and r["session"] == "one"]
            rows = [
                {**r, "subject": p, "session": s}
                for p, s in (("a_b", "c"), ("a", "b_c"))
                for r in base
            ]
            base[-1]["self_amusement"] = ""
            base[-2]["stop_s"] = str(float(base[-2]["start_s"]) + 10)
            rows.extend(base)
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=orig[0].keys())
                w.writeheader()
                w.writerows(rows)
            sessions = list(timing.load_sessions(inputs))
            self.assertEqual([s["error"] for s in sessions[:2]], ["invalid_session_id"] * 2)
            self.assertIsNone(sessions[-1]["error"])
            self.assertEqual(sessions[-1]["block_status"]["no_full_window"], 1)
            self.assertEqual(sessions[-1]["block_status"]["missing_rating"], 1)

    def test_locked_external_anchor_and_full_update_exclusion(self):
        lock = dict(folds=[dict(fold=1, representation="frozen", cuts={"two_margin": 0}, d=0)])
        src = [
            dict(
                dataset="emp",
                person="P",
                session="one",
                fold=1,
                end=t,
                phase=phase,
                anchor=anc,
                p=[0.4, 0.2, 0.4] if anc else [0.1, 0.1, 0.8],
            )
            for t, phase, anc in [
                (30, "rest1", True),
                (60, "rest1", True),
                (90, "rest1", True),
                (120, "rest1", False),
                (150, "rest2", False),
            ]
        ]
        values = list(apply(src, lock))
        self.assertEqual([r["end"] for r in values], [150])
        self.assertEqual(values[0]["flag"], 1)
