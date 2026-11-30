"""Local, verified archive adapters. Imported only by an explicit run."""

import csv
import gzip
import hashlib
import json
import pickle
import sys
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

KIT_HASH = "337b47978d11599bcd59e8225c864494e9bc2a8f832f1a94d51ab6ab19d1961b"


@contextmanager
def final_stage(path, *, include=None, expected=KIT_HASH):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("kit SHA-256 mismatch")
        f.seek(0)
        with ZipFile(f) as outer:
            index = next(n for n in outer.namelist() if n.endswith("/archives.json"))
            spec = json.loads(outer.read(index))["06_final"]
            prefix = index.rsplit("/", 1)[0]
            data = outer.read(prefix + "/archives/" + spec["file"])
    with ZipFile(BytesIO(data)) as stage, TemporaryDirectory() as tmp:
        root = Path(tmp) / "G5_HealthSense"
        for m in stage.infolist():
            rel = Path(m.filename)
            if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "G5_HealthSense":
                raise ValueError("invalid kit path")
            if m.is_dir() or include and not include(rel.relative_to("G5_HealthSense").as_posix()):
                continue
            p = Path(tmp) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(stage.read(m))
        yield root


def read_csv(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PublisherArrays(pickle.Unpickler):
    """Trusted publisher ZIP only; permit NumPy array reconstruction, never arbitrary globals."""

    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "_reconstruct",
            "scalar",
        ):
            return getattr(np._core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module == "_codecs" and name == "encode":
            import codecs

            return codecs.encode
        raise pickle.UnpicklingError(f"unexpected publisher type {module}.{name}")


def publisher_sessions(path):
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            parts = Path(name).parts
            if len(parts) < 2 or not parts[-1].endswith(".pkl") or parts[-1] != parts[-2] + ".pkl":
                continue
            with z.open(name) as f:
                obj = PublisherArrays(f, encoding="latin1").load()
            yield parts[-2], obj


@contextmanager
def kit_modules(root):
    import importlib
    import os

    old = sys.path[:]
    paths = {
        "G5_PRIOR": str(root / "dependencies/prior"),
        "G5_REPLAY": str(root / "dependencies/replay_wesad.zip"),
        "HEALTHSENSE_WORKSPACE": str(root),
    }
    previous = {k: os.environ.get(k) for k in paths}
    os.environ.update(paths)
    before = set(sys.modules)
    sys.path.insert(0, str(root / "src"))
    try:
        yield importlib.import_module("common")
    finally:
        sys.path[:] = old
        for k, value in previous.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value
        for k in set(sys.modules) - before:
            m = sys.modules.get(k)
            f = getattr(m, "__file__", None)
            if f and Path(f).is_relative_to(root):
                sys.modules.pop(k, None)
