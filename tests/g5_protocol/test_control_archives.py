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

from g5 import cli, controls
from g5.protocol import digest


class ControlArchives(unittest.TestCase):
    def test_original_table_schemas_on_normal_cli(self):
        stages = {}

        def add(stage, name, rows):
            txt = io.StringIO()
            w = csv.DictWriter(txt, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
            data = txt.getvalue().encode()
            stages.setdefault(stage, {})[name] = (
                gzip.compress(data) if name.endswith(".gz") else data
            )

        common = dict(fold=1, subject="P", end=30, label=2)
        records = {
            "alignment": [
                dict(**common, train="lag_augmented", route="fusion", anchor="recent", pred=2)
            ],
            "leaf": [dict(**common, repeat=3, leaf=60, flag=True, stress=False)],
            "correction": [dict(**common, arm="C", flag=True, stress=False)],
            "reserve": [dict(**common, arm="reserve", flag=True)],
            "selective": [
                dict(
                    fold=1,
                    subject="P",
                    target_end=30,
                    label=2,
                    method="selective",
                    rotation=0,
                    set_mask=6,
                    arrival_key="pair",
                )
            ],
        }
        for method, (stage, name, _) in controls.LEGACY.items():
            add(stage, name, records[method])
        for ds in ("phys", "emp", "emp_decimal", "emp_tminus15", "emp_tplus15"):
            r = [
                dict(subject="P", end=t, phase=ph, rule="C", flag=1, fold=1)
                for ph, t in (("rest1", 30), ("rest2", 120))
            ]
            add("Experiment", f"G5_HealthSense/out/{ds}_decisions.csv.gz", r)
            manifest = (
                "G5_HealthSense/dependencies/prior/cache/phys_meta.csv"
                if ds == "phys"
                else f"G5_HealthSense/out/{ds}_manifest.csv"
            )
            add(
                "Experiment",
                manifest,
                [
                    dict(subject="P", end=t, phase=phase, slot=slot)
                    for t, phase, slot in [
                        (30, "rest1", 0),
                        (60, "rest1", 1),
                        (90, "rest1", 2),
                        (120, "rest2", 0),
                        (150, "rest2", 1),
                    ]
                ],
            )
        cp = [
            dict(fold=1, subject="P", end="30", clip=v, log_odds=i)
            for i, v in enumerate(("V1", "V2"))
        ]
        add("External_Validation", "records/ceap_predictions.csv.gz", cp)
        add(
            "External_Validation",
            "records/ceap_targets.csv",
            [
                dict(subject="P", end="30.0", clip=r["clip"], valence=i, arousal=2)
                for i, r in enumerate(cp)
            ],
        )
        add(
            "Followup",
            "out/case_windows.csv.gz",
            [
                dict(sub="P", video=v, pos=0, block=i, score=i, valence=i, fold=1)
                for i, v in enumerate((11, 1, 11))
            ],
        )
        add(
            "Followup",
            "out/aveiro_predictions.csv",
            [dict(subject="P", video=v, score=i, fold=1) for i, v in enumerate((1, 7, 10))],
        )
        add("Followup", "out/aveiro_repeated_prefixes.csv", [dict(subject="P", video=7, sha="x")])
        add("Followup", "out/aveiro_eligibility.csv", [dict(subject="P", video=7, included=True)])
        add(
            "Experiment",
            "G5_HealthSense/out/emo_videos.csv.gz",
            [
                dict(
                    subject="P", fold=1, arm="C", film=v, position=0, valence=i, arousal=1, score=i
                )
                for i, v in enumerate(("X", "Y"))
            ],
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kit = root / "test.zip"
            with ZipFile(kit, "w") as outer:
                for label, files in stages.items():
                    src = io.BytesIO()
                    with ZipFile(src, "w") as inner:
                        for name, blob in files.items():
                            inner.writestr(name, blob)
                    outer.writestr(
                        "Kit/archives/G5_HealthSense_" + label + "_Evidence.zip", src.getvalue()
                    )
            cfg = root / "config"
            cfg.write_text(json.dumps(dict(inputs={"kit": str(kit)}, draws=4, historical=False)))
            with (
                patch("g5.transfer.KIT_HASH", digest(kit)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                for task in ("legacy-controls", "affect-films", "affect-rest"):
                    out = root / task
                    self.assertEqual(
                        cli.main(["run", task, "--config", str(cfg), "--output", str(out)]), 0
                    )
                    with gzip.open(out / "decisions.csv.gz", "rt") as f:
                        rows = list(csv.DictReader(f))
                    self.assertTrue(rows)
                    if task == "legacy-controls":
                        self.assertTrue(any(r["reason"] == "conformal_non_singleton" for r in rows))
                    if task == "affect-rest":
                        self.assertTrue(
                            any(
                                r["target"] == "150.0"
                                and r["reason"] == "missing_archived_decision"
                                for r in rows
                            )
                        )
                    if task == "affect-films":
                        self.assertEqual(
                            {r["dataset"] for r in rows}, {"CEAP", "CASE", "Aveiro", "EmoWear"}
                        )
