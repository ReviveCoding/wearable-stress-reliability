import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "requires the G5 numerical environment")
class ArrivalPilotTests(unittest.TestCase):
    def setUp(self):
        from g5 import arrival_pilot as ap

        self.ap = ap
        self.stub.cuts = {"early": 3.0, "recent": 3.1, "recent_early_cut": 3.0}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.times = [
            ("baseline", 0, 90),
            ("update", 90, 180),
            ("neutral", 270, 330),
            ("amusement", 330, 360),
        ]
        self.manifest = self.root / "blocks.csv"

    def blocks(self, subjects):
        with self.manifest.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "subject session device role start_s stop_s stimulus self_amusement self_neutrality".split()
            )
            for s in subjects:
                for role, lo, hi in self.times:
                    w.writerow(
                        [
                            s,
                            "one",
                            "watch",
                            role,
                            lo,
                            hi,
                            role,
                            8 if role == "amusement" else 0,
                            8 if role == "neutral" else 0,
                        ]
                    )

    def inputs(self, sub="demo", omit=None):
        channels = {}
        records = []
        for channel, (hz, dim, unit) in self.ap.CHANNELS.items():
            if channel == omit:
                continue
            t = np.arange(360 * hz, dtype="f8") / hz
            data = np.column_stack([3 + np.sin(t * 0.7 + i) for i in range(dim)]).astype("<f4")
            channels[channel] = data
            for second in range(360):
                chunk = data[second * hz : (second + 1) * hz]
                records.append(
                    [
                        channel,
                        "watch",
                        unit,
                        second * hz,
                        hz,
                        second + 9,
                        hashlib.sha256(chunk.tobytes()).hexdigest(),
                    ]
                )
        np.savez(self.root / (sub + "_one.npz"), **channels)
        return records

    def log(self, records, sub="demo"):
        with (self.root / (sub + "_one.receipts.csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.ap.RECEIPT_FIELDS)
            w.writerows(records)

    def batch(self, scorer=None):
        return self.ap.evaluate(self.manifest, self.root, scorer or self.stub, "synthetic")

    @staticmethod
    def stub(parts):
        return np.array([0.55, 0.2, 0.25]), "fixture-feature"

    def target(self, report, arm, cutoff):
        return next(
            w
            for w in report["windows"]
            if w["arm"] == arm and w["subject"] == "demo" and w["cutoff_s"] == cutoff
        )

    def test_cutoff_order_duplicate_and_past_decision(self):
        self.blocks(["demo"])
        records = self.inputs()
        rec = next(r for r in records if r[0] == "EDA" and r[3] == 291 * 4)
        for stamp, status in [
            (299.999, "scored"),
            (300.0, "scored"),
            (300.001, "unavailable_at_cutoff"),
        ]:
            with self.subTest(stamp=stamp):
                rec[5] = stamp
                self.log(reversed(records))
                before = self.batch()
                self.assertEqual(self.target(before, "received", 300)["status"], status)
                self.log(records + [rec[:5] + [301.0, rec[6]]])
                self.assertEqual(
                    self.target(self.batch(), "received", 300), self.target(before, "received", 300)
                )
                self.assertEqual(self.target(before, "fixed8", 300)["status"], "scored")

    def test_unknown_or_invalid_receipts_cannot_supply_a_sample(self):
        self.blocks(["demo"])
        records = self.inputs()
        self.assertEqual(self.target(self.batch(), "received", 300)["status"], "missing_receipts")
        rec = next(r for r in records if r[0] == "EDA" and r[3] == 291 * 4)
        rec[6] = "0" * 64
        self.log(records)
        self.assertEqual(
            self.target(self.batch(), "received", 300)["status"], "unavailable_at_cutoff"
        )

    def test_receipt_must_match_device_and_units(self):
        self.blocks(["demo"])
        records = self.inputs()
        rec = next(r for r in records if r[0] == "ACC" and r[3] == 291 * 32)
        for field, other in [(1, "other-watch"), (2, "mg"), (5, 290.5)]:
            with self.subTest(field=field):
                original = rec[field]
                rec[field] = other
                self.log(records)
                report = self.batch()
                row = self.target(report, "received", 300)
                self.assertEqual(row["status"], "unavailable_at_cutoff")
                self.assertEqual(row["masks"]["ACC"]["available_native"], 21 * 32)
                self.assertEqual(report["sessions"][1]["rejected_receipt_rows"], 1)
                rec[field] = original

    def test_declared_failures_remain_in_window_denominator(self):
        self.blocks(["demo"])
        with self.manifest.open() as f:
            rows = list(csv.DictReader(f))
        rows[2]["disposition"] = "aborted"
        with self.manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[*rows[0], "disposition"])
            writer.writeheader()
            writer.writerows(rows)
        self.log(self.inputs())
        received = self.batch()["summary"]["received"]
        self.assertEqual(received["test_status"], {"aborted": 2, "scored": 1})
        self.assertEqual(received["participant_status"], {"partially_scored": 1})

    def test_late_enrollment_never_revises_reference(self):
        self.blocks(["demo"])
        records = self.inputs()
        rec = next(r for r in records if r[0] == "TEMP" and r[3] == 171 * 4)
        rec[5] = 181
        self.log(records)
        report = self.batch()
        self.assertEqual(self.target(report, "received", 180)["status"], "unavailable_at_cutoff")
        self.assertEqual(self.target(report, "received", 300)["status"], "incomplete_enrollment")
        self.assertEqual(self.target(report, "fixed8", 300)["status"], "scored")

    def test_batch_continues_and_denominators_reconcile(self):
        self.blocks(["absent", "partial", "demo"])
        self.inputs("partial", omit="EDA")
        self.log(self.inputs())
        result = self.batch()
        for arm, summary in result["summary"].items():
            self.assertEqual(
                (summary["participants"], summary["sessions"], summary["planned_test_windows"]),
                (3, 3, 9),
            )
            self.assertEqual(
                summary["test_status"], {"missing_file": 3, "missing_channel": 3, "scored": 3}
            )
            self.assertEqual(summary["planned_anchor_windows"], 18)
            self.assertEqual(sum(summary["session_status"].values()), 3)

    def test_frozen_scorer_matches_archived_endpoint(self):
        kit = os.environ.get("G5_PILOT_KIT")
        if not kit:
            self.skipTest("set G5_PILOT_KIT to run the frozen endpoint comparison")
        import pandas as pd

        self.blocks(["demo"])
        records = self.inputs()
        self.log(records)
        scorer = self.ap.frozen_scorer(Path(kit))
        stage = self.root / "reference"
        support = {
            "dependencies/prior/inputs/External/source/folds.json",
            "dependencies/prior/inputs/External/models/fold_1.joblib",
            "dependencies/prior/out/thresholds.csv",
            "out/models/correction_rules.joblib",
            "out/frozen_external_choice.json",
        }
        with ZipFile(kit) as outer:
            member = next(n for n in outer.namelist() if n.endswith("_Experiment_Evidence.zip"))
            with ZipFile(BytesIO(outer.read(member))) as z:
                for n in z.namelist():
                    rel = n.removeprefix("G5_HealthSense/")
                    if rel in support or rel.endswith(".py"):
                        dest = stage / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(z.read(n))
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(stage / "src/confirmatory.py"),
                str(self.manifest),
                str(self.root),
                str(self.root / "legacy"),
            ],
            check=True,
            capture_output=True,
        )
        expected = pd.read_csv(self.root / "legacy" / "decisions.csv", float_precision="round_trip")
        report = self.batch(scorer)
        for r in expected.itertuples():
            for arm in ("fixed8", "received"):
                row = self.target(report, arm, r.end)
                self.assertEqual(row["flags"][r.arm], r.flag)
                self.assertAlmostEqual(row["scores"][r.arm], r.score, places=13)
        self.assertTrue(all(v == 0 for v in report["paired_field_changes"].values()))

        packet = next(r for r in records if r[0] == "EDA" and r[3] == 291 * 4)
        late_packet = [*packet[:5], 301.0, packet[6]]
        self.log([late_packet, *reversed(records)])
        self.assertEqual(
            self.target(self.batch(scorer), "received", 300), self.target(report, "received", 300)
        )

        without_packet = [r for r in records if r is not packet]
        self.log(without_packet)
        missing = self.target(self.batch(scorer), "received", 300)
        self.assertEqual(missing["status"], "unavailable_at_cutoff")
        self.log([*without_packet, late_packet])
        self.assertEqual(self.target(self.batch(scorer), "received", 300), missing)
