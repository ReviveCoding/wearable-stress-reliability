"""Read native wrist prefixes at the registered external-study timestamps."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np

from .representation import RATES


@contextmanager
def publisher(path, dataset):
    with ZipFile(path) as archive:
        if dataset == "emp" and "Subjects/subject_01/BVP.csv" not in archive.namelist():
            nested = [
                n for n in archive.namelist() if PurePosixPath(n).name == "Data_29_subjects.zip"
            ]
            if len(nested) != 1:
                raise ValueError("ambiguous Empatica source archive")
            with TemporaryFile() as backing:
                with archive.open(nested[0]) as member:
                    copyfileobj(member, backing, length=1024 * 1024)
                backing.seek(0)
                with ZipFile(backing) as inner:
                    yield inner
        else:
            yield archive


def session(archive, dataset, person):
    from external_data import parse_sample, take_grid

    signals = {}
    headers = []
    for ch, hz in RATES.items():
        if dataset == "emo":
            import pandas as pd

            suffix = {"BVP": "bvp", "EDA": "eda", "TEMP": "skt", "ACC": "acc"}[ch]
            name = f"csv/{person}/signals-e4-{suffix}.csv"
            with archive.open(name) as f:
                table = pd.read_csv(f)
            t = table.iloc[:, 0].to_numpy(dtype=float)
            a = table.iloc[:, 1:].to_numpy(dtype=float)
            if not np.all(np.diff(t) > 0):
                raise ValueError("unordered external wrist samples")
            signals[ch] = (t, a * (64 / 1000) if ch == "ACC" else a)
        elif dataset == "phys":
            names = [n for n in archive.namelist() if n.endswith(f"/STRESS/{person}/{ch}.csv")]
            if len(names) != 1:
                raise ValueError("missing or ambiguous PhysioNet stress session")
            with archive.open(names[0]) as f:
                stamps = f.readline().strip().split(b",")
                headers.extend(stamps)
                if not np.all(np.fromstring(f.readline().decode(), sep=",") == hz):
                    raise ValueError("external sampling rate mismatch")
                a = np.loadtxt(f, delimiter=",", ndmin=2, dtype="f4")
            if person == "S02":
                end = {"ACC": 49545, "BVP": 99091, "EDA": 6195, "TEMP": 6195}[ch]
                a = a[: end - 3]
            signals[ch] = a
        else:
            name = f"Subjects/subject_{int(person[1:]):02d}/{ch}.csv"
            lines = archive.read(name).splitlines()
            hdr = np.array([parse_sample(v, False) for v in lines[0].split(b",")])
            if np.all(hdr > 1e8):
                if not np.allclose(np.fromstring(lines[1].decode(), sep=","), hz):
                    raise ValueError("external sampling rate mismatch")
                lines = lines[2:]
            elif ch == "ACC" and np.all(hdr == hz):
                lines = lines[1:]
            if ch == "EDA":
                a = np.array(
                    [parse_sample(v.strip(), dataset == "emp_decimal") for v in lines], dtype="f4"
                )[:, None]
                a[(a < 0) | (a > 100)] = np.nan
            else:
                a = np.genfromtxt(BytesIO(b"\n".join(lines)), delimiter=",", dtype="f4", ndmin=2)
                if ch == "TEMP":
                    a[(a < 0) | (a > 55)] = np.nan
            signals[ch] = a
    if headers and len(set(headers)) != 1:
        raise ValueError("unaligned external channel origins")

    def prefix(end):
        start = float(end) - 30
        parts = {}
        for ch, hz in RATES.items():
            if dataset == "emo":
                a = take_grid(signals[ch], start, hz)
            else:
                begin = round(start * hz)
                if begin < 0 or not np.isclose(begin, start * hz):
                    return None
                a = signals[ch][begin : begin + 22 * hz]
            if (
                a is None
                or a.shape != (22 * hz, 3 if ch == "ACC" else 1)
                or not np.isfinite(a).all()
            ):
                return None
            parts[ch] = a
        return parts

    return prefix
