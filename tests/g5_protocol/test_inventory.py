import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from g5.inventory import read_assets, verify_inventory


from g5 import inventory

SCRIPT = Path(inventory.__file__)


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.payload = self.root / "sensor notes.txt"
        self.payload.write_bytes(b"original\r\n")

    def inventory(self, ending):
        data = self.payload.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        manifest = f"{digest}  sensor notes.txt".encode() + ending
        (self.root / "SHA256SUMS.txt").write_bytes(manifest)
        return {
            "sha256_manifest": hashlib.sha256(manifest).hexdigest(),
            "files": 1,
            "bytes": len(data),
        }

    def test_lf_and_crlf_manifest_hash_original_payload_bytes(self):
        for ending in (b"\n", b"\r\n"):
            with self.subTest(ending=ending):
                self.assertEqual(verify_inventory(self.root, self.inventory(ending)), (1, 10))

    def test_changed_manifest_rejected_before_opening_entries(self):
        receipt = self.inventory(b"\r\n")
        (self.root / "SHA256SUMS.txt").write_bytes(b"invalid entry\n")
        with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
            verify_inventory(self.root, receipt)

    def test_same_size_corrupt_file_rejected(self):
        receipt = self.inventory(b"\r\n")
        self.payload.write_bytes(b"Original\r\n")
        with self.assertRaisesRegex(ValueError, "sensor notes.txt"):
            verify_inventory(self.root, receipt)

    def test_pointer_encodings_and_separators(self):
        (self.root / "references").mkdir()
        ref = {"size_bytes": 3, "sha256": hashlib.sha256(b"kit").hexdigest()}
        (self.root / "references" / "kit.json").write_text(json.dumps(ref), encoding="utf-8")
        for encoding in ("utf-8", "utf-8-sig"):
            for separator in ("/", "\\"):
                with self.subTest(encoding=encoding, separator=separator):
                    self.write_pointer(separator.join(("references", "kit.json")), encoding)
                    self.assertEqual(read_assets(self.root), (["demo"], ref))

    def write_pointer(self, relative, encoding):
        folder = self.root / "external_assets"
        folder.mkdir(exist_ok=True)
        (folder / "PUBLIC_DATA_POINTERS.json").write_text(
            json.dumps({"reproduction_kit_reference": relative, "datasets": ["demo"]}),
            encoding=encoding,
        )

    def test_pointer_must_stay_in_workspace(self):
        for relative in ("../other.json", r"C:\kit.json", "/etc/hosts"):
            with self.subTest(relative=relative):
                self.write_pointer(relative, "utf-8")
                with self.assertRaisesRegex(ValueError, "relative"):
                    read_assets(self.root)

    def test_copy_and_public_data_cannot_certify_kit(self):
        # Use a synthetic kit to exercise both sides of the real CLI without private data.
        self.write_pointer("kit.json", "utf-8-sig")
        ref = {"size_bytes": 3, "sha256": hashlib.sha256(b"kit").hexdigest()}
        (self.root / "kit.json").write_text(json.dumps(ref), encoding="utf-8")
        receipt = self.inventory(b"\r\n")
        (self.root / "WORKSPACE_RECEIPT.json").write_text(json.dumps(receipt), encoding="utf-8")
        installed = self.root / "mirror"
        copied = installed / "workspace"
        copied.mkdir(parents=True)
        for name in ("SHA256SUMS.txt", self.payload.name):
            shutil.copyfile(self.root / name, copied / name)
        public = installed / "datasets" / "demo"
        public.mkdir(parents=True)
        (public / "example.csv").touch()
        args = [
            sys.executable,
            "-B",
            str(SCRIPT),
            "--workspace",
            str(self.root),
            "--copy",
            str(copied),
            "--public-data",
            str(public.parent),
        ]

        run = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("workspace copy: verified", run.stdout)
        self.assertIn("public dataset directories: 1/1", run.stdout)
        self.assertIn("reproduction kit: not checked", run.stdout)
        kit = self.root / "candidate.zip"
        for content, status in ((None, 1), (b"x", 1), (b"bad", 1), (b"kit", 0)):
            with self.subTest(content=content):
                if content is not None:
                    kit.write_bytes(content)
                run = subprocess.run(args + ["--kit", str(kit)], capture_output=True, text=True)
                self.assertEqual(run.returncode, status, (run.stdout, run.stderr))
                self.assertEqual("reproduction kit: verified" in run.stdout, status == 0)

        (copied / self.payload.name).write_bytes(b"Original\r\n")
        (public / "example.csv").unlink()
        run = subprocess.run(args + ["--kit", str(kit)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("workspace copy: file SHA-256 mismatch", run.stderr)
        self.assertIn("public dataset directories: 0/1", run.stdout)
        self.assertIn("reproduction kit: verified", run.stdout)
