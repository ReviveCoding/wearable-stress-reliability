"""Exercise the actual archive schemas with freshly generated synthetic sources and models."""

import csv
import gzip
import hashlib
import json
import pickle
import os
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import integrated_fixtures as fixtures
import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier

from g5 import assets, cli
from g5.protocol import digest

KIT = Path(os.environ.get("G5_PILOT_KIT", ""))


def code_only(stage):
    if not os.environ.get("G5_PILOT_KIT"):
        raise unittest.SkipTest("set G5_PILOT_KIT to compare with the archived source")
    if digest(KIT) != assets.KIT_HASH:
        raise ValueError("unexpected archive SHA-256")
    # Select the original feature code and generate the recordings and model weights in the fixture.
    with ZipFile(KIT) as z:
        info = next(n for n in z.namelist() if n.endswith("_Experiment_Evidence.zip"))
        with ZipFile(BytesIO(z.read(info))) as inner:
            for name in inner.namelist():
                if name.endswith(".py"):
                    out = stage / name.removeprefix("G5_HealthSense/")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(inner.read(name))


def fake_stages(root):
    src = root / "stage"
    src.mkdir()
    code_only(src)
    prior = src / "dependencies/prior"
    ext = prior / "inputs/External"
    for p in (prior / "cache", ext / "source", ext / "models", prior / "out", src / "out/models"):
        p.mkdir(parents=True)
    people = ["S" + str(i) for i in range(1, 16)]
    replay = prior / "inputs/Replay/final"
    replay.mkdir(parents=True)
    (replay / "source_manifest.json").write_text(
        json.dumps([dict(subject=p, chest_origin_index=350) for p in people])
    )
    folds = [dict(train=people[:9], calibration=people[9:12], test=people[12:])]
    (ext / "source/folds.json").write_text(json.dumps(folds))
    n = 15 * 12
    rng = np.random.default_rng(517)
    seq = rng.normal(0, 0.1, (n, 60, 6)).astype("f4")
    np.savez(
        prior / "cache/wesad_features.npz",
        seq=seq,
        nat=np.ones((n, 2)),
        dev=np.ones((n, 4)),
        motion=np.ones(n),
        variables=np.ones((n, 4)),
        quality=rng.uniform(0.3, 0.8, (n, 4)),
    )
    with (prior / "cache/wesad_meta.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "label", "end", "onboarding"])
        for p in people:
            for j in range(12):
                w.writerow([p, 0 if j < 9 else j - 9, 30 * (j + 1), j < 9])
    # 30 C statistics, 12 quality summaries, one motion feature as in wrist_features.tabular.
    X = rng.normal(0, 0.1, (9, 43))
    y = np.arange(9) % 3
    estimator = SGDClassifier(
        loss="log_loss",
        learning_rate="constant",
        eta0=0.0001,
        max_iter=2,
        tol=None,
        random_state=517,
    )
    estimator.partial_fit(X, y, classes=[0, 1, 2])
    joblib.dump(
        dict(C=estimator, mean=np.zeros((1, 1, 6)), std=np.ones((1, 1, 6))),
        ext / "models/fold_1.joblib",
    )
    params = src / "out/models/correction_rules.joblib"
    joblib.dump([dict(cuts=dict(C=0.5))], params)
    (src / "out/frozen_external_choice.json").write_text(
        json.dumps({"cut_hash": digest(params), "selected": "C"})
    )
    (prior / "out/thresholds.csv").write_text(
        "train,cal,fold,arm,base_cut\n9,3,1,early_gC_base_joint_full_1_c,0.1\n"
    )
    pub = root / "publisher.zip"
    with ZipFile(pub, "w") as z:
        for p in people:
            # All dimensions and task boundaries are generated; no human recording is opened.
            labels = np.zeros(360 * 700, dtype="u1")
            labels[300 * 700 : 340 * 700] = 2
            obj = dict(
                signal=dict(wrist=dict(BVP=np.zeros((24 * 64, 1), dtype="f4"))), label=labels
            )
            z.writestr(f"Demo/{p}/{p}.pkl", pickle.dumps(obj, protocol=2))
            rr = [
                dict(
                    subject=p,
                    target_end_s=t,
                    ecg_hr=70.0,
                    change_bpm_4s=5.0,
                    **{"offset_" + str(j): 60.0 + j for j in [-4, -2, 0, 2, 4]},
                )
                for t in (12, 14, 16, 18, 20)
            ]
            for prefix, rows in [
                ("hr_", rr),
                (
                    "hr_control_",
                    [
                        dict(subject=p, target_end_s=r["target_end_s"], center_full12=68.0)
                        for r in rr
                    ],
                ),
            ]:
                with gzip.open(src / "out" / (prefix + p + ".csv.gz"), "wt", newline="") as ff:
                    writer = csv.DictWriter(ff, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    nested = BytesIO()
    with ZipFile(nested, "w") as z:
        for name in src.rglob("*"):
            if name.is_file():
                z.write(name, "G5_HealthSense/" + str(name.relative_to(src)))
    archive = root / "fixture_kit.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "Kit/archives.json",
            json.dumps(
                {
                    "06_final": {
                        "file": "final.zip",
                        "sha256": hashlib.sha256(nested.getvalue()).hexdigest(),
                    }
                }
            ),
        )
        z.writestr("Kit/archives/final.zip", nested.getvalue())
    return archive, pub


class SourceAdapters(unittest.TestCase):
    def test_arrival_cli_with_synthetic_kit_and_blank_ratings(self):
        from g5 import arrival_pilot as pilot

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, _ = fake_stages(root)
            inputs, _ = fixtures.packets(root)
            manifest = Path(inputs["manifest"])
            with manifest.open() as f:
                blocks = [
                    r for r in csv.DictReader(f) if r["subject"] == "P0" and r["session"] == "two"
                ]
            for r in blocks:
                r["self_amusement"] = r["self_neutrality"] = ""
            with manifest.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=blocks[0])
                w.writeheader()
                w.writerows(blocks)
            out = root / "pilot.json"
            receipt = dict(
                name="Kit.zip", size_bytes=archive.stat().st_size, sha256=digest(archive)
            )
            argv = [
                "arrival_pilot",
                str(manifest),
                str(root),
                str(out),
                "--kit",
                str(archive),
                "--receipt-kind",
                "synthetic",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(pilot, "kit_reference", return_value=receipt),
                patch.object(sys, "stdout", new_callable=__import__("io").StringIO),
            ):
                pilot.main()
            summary = json.loads(out.read_text())["summary"]
            self.assertEqual(summary["fixed8"]["test_status"], {"scored": 4})
            self.assertEqual(
                summary["received"]["test_status"], {"scored": 3, "unavailable_at_cutoff": 1}
            )

    def test_normal_cli_with_archived_schemas_and_publisher_pickle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, pub = fake_stages(root)
            expected = digest(archive)

            def verified_fixture(path, **kw):
                self.assertEqual(Path(path), archive)
                return assets.final_stage(path, expected=expected, **kw)

            base = dict(
                inputs=dict(kit=str(archive), public_zip=str(pub)), historical=False, draws=4
            )
            for task, where in (
                ("hr-bias", "g5.hr_run"),
                ("affect-cells", "g5.affect_run"),
                ("affect-representation", "g5.affect_run"),
                ("stress-episodes", "g5.affect_run"),
            ):
                with self.subTest(task=task), patch(where + ".final_stage", verified_fixture):
                    conf = root / (task + ".json")
                    fixtures.save(conf, base)
                    out = root / task
                    with patch.object(sys, "stdout", new_callable=__import__("io").StringIO):
                        self.assertEqual(
                            cli.main(["run", task, "--config", str(conf), "--output", str(out)]), 0
                        )
                    self.assertTrue((out / "summary.csv").is_file())
                    self.assertGreater((out / "decisions.csv.gz").stat().st_size, 150)
