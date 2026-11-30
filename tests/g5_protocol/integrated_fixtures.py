"""Entirely invented signal/packet/label registries, generated only inside test tmpdirs."""

import csv
import hashlib
import json

import numpy as np


def save(path, obj):
    path.write_text(json.dumps(obj))
    return str(path)


def hr_table():
    pulse = []
    controls = []
    for i in range(4):
        for t in (12, 14, 16, 18, 20):
            value = 60 + i + t // 4
            row = dict(
                subject="H" + str(i), target_end_s=t, ecg_hr=value + 2 + i, change_bpm_4s=t % 8
            )
            row.update({"offset_" + str(off): value + off / 2 for off in (-4, -2, 0, 2, 4)})
            pulse.append(row)
            controls.append(dict(subject=row["subject"], target_end_s=t, center_full12=value + 0.3))
    return dict(pulse=pulse, controls=controls)


def raw_hr():
    from g5.heart import raw_rows

    result = []
    for i in range(4):
        t = np.arange(20 * 64) / 64
        b = np.sin(2 * np.pi * (1.1 + i * 0.1) * t) + 0.4 * np.sin(2 * np.pi * 2.5 * t)
        at = np.arange(20 * 32) / 32
        acc = np.stack([np.sin(2 * np.pi * 2.5 * at), at * 0, at * 0], axis=1)
        for r in raw_rows("H" + str(i), "a", b, acc, range(12, 21, 2)):
            r.update(y=float(70 + i + r["end"] / 4), rapid=False)
            result.append(r)
    return dict(rows=result)


def advancing_hr():
    obj = raw_hr()
    for r in obj["rows"]:
        # Independent synthetic 12-second control agrees with this rising target series.
        r["y"] = 70 + int(r["person"][1:]) + 2 * (r["end"] - 12)
        r["single12"] = r["y"]
        r["rapid"] = r["end"] >= 16
    return obj


def affect_rows():
    rows = []
    train = ["T0", "T1", "T2"]
    for i, p in enumerate(train + ["K0", "K1", "K2", "E0", "E1"]):
        for j in range(12):
            phase = "early" if j < 3 else "recent" if j < 6 else "test"
            label = (j - 6) % 3 if j >= 6 else 0
            prob = np.array([[0.55, 0.2, 0.25], [0.18, 0.52, 0.3], [0.25, 0.17, 0.58]][label])
            prob += np.array([0.001 * j + 0.0001 * i, 0, -0.001 * j - 0.0001 * i])
            w = {
                "BVP": [[float(np.sin(k / 8) + label)] for k in range(64)],
                "EDA": [[0.2 * label]] * 8,
                "TEMP": [[0.3 + i * 0.02]] * 8,
                "ACC": [[0.2, j * 0.02, -0.1]] * 32,
            }
            rows.append(
                dict(
                    person=p,
                    session="a",
                    end=30 * (j + 1),
                    role="train" if p in train else "calibration" if p.startswith("K") else "test",
                    phase=phase,
                    label=label,
                    p=prob.tolist(),
                    model_fit_ids=[v for v in train if v != p],
                    motion=0.1 + 0.002 * j,
                    trajectory=[0.2 * j, 0.3 * i],
                    c=[prob[0], prob[1], j % 2 * 0.1],
                    phys=[*prob, 0.05 * np.sin(j)],
                    wave=w,
                    cutoff=1,
                    legacy=dict(signed=bool(label == 2), combined=bool(label == 2)),
                )
            )
    return dict(folds=[dict(fold=1, rows=rows)])


def sessions():
    return [
        dict(
            person=p,
            session="one",
            fold=1,
            role=role,
            span=[0, 100],
            hop=10,
            stress=[[20, 45], [72, 85]],
            nonstress=[[0, 20], [45, 72], [85, 100]],
            issues=[
                dict(target=t, issue=t, score=0.8 if t in (20, 30, 40, 60) else -0.8)
                for t in range(10, 100, 10)
            ],
        )
        for p, role in (("P", "policy"), ("S5", "test"))
    ]


def film_rows():
    rows = []
    for study in ("CEAP", "CASE", "Aveiro", "EmoWear"):
        films = {"CASE": [11, 1, 11], "Aveiro": [1, 2, 7, 10, 17, 18]}.get(study, [1, 2, 3])
        for i, f in enumerate(films):
            rows.append(
                dict(
                    study=study,
                    person="film",
                    fold=1,
                    position=0,
                    film=f,
                    block=i,
                    rating=i,
                    arousal=3,
                    score=0.3 * i,
                )
            )
    return rows


def packets(root):
    from g5.arrival_pilot import CHANNELS, RECEIPT_FIELDS

    people = {"P0": ["one", "two"], "P1": ["one", "two"]}
    header = "subject session device role start_s stop_s stimulus self_amusement self_neutrality disposition".split()
    manifest = root / "blocks.csv"
    reg = {}
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for p, sessions_ in people.items():
            reg[p] = {}
            for session in sessions_:
                order = (
                    ["neutral", "amusement"] * 2
                    if session == "one"
                    else ["amusement", "neutral"] * 2
                )
                blocks = [("baseline", 0, 90), ("update", 120, 210)] + [
                    (k, 210 + 30 * i, 240 + 30 * i) for i, k in enumerate(order)
                ]
                targets = []
                stimuli = []
                for i, (role, a, b) in enumerate(blocks):
                    stim = role + str(i)
                    writer.writerow(
                        [
                            p,
                            session,
                            "watch",
                            role,
                            a,
                            b,
                            stim,
                            8 if role == "amusement" else 0,
                            8 if role == "neutral" else 0,
                            "scheduled",
                        ]
                    )
                    if i >= 2:
                        targets.append(dict(end=b, role=role, stimulus=stim))
                        stimuli.append(stim)
                reg[p][session] = dict(
                    order=stimuli, targets=targets, activity_intervals=[[90, 120]]
                )
                if session == "two" and p == "P1":
                    continue
                arrays = {}
                records = []
                for ch, (hz, dim, unit) in CHANNELS.items():
                    t = np.arange(340 * hz) / hz
                    x = np.stack([np.sin(t * 0.16 + j) + 0.002 * t for j in range(dim)], 1).astype(
                        "<f4"
                    )
                    arrays[ch] = x
                    for a in range(340):
                        stamp = a + 9.0
                        if p == "P0" and session == "one" and ch == "EDA" and a == 201:
                            stamp = 211.0
                        if ch == "TEMP" and a == 231:
                            stamp = 240.5
                        data = x[a * hz : (a + 1) * hz].tobytes()
                        records.append(
                            [ch, "watch", unit, a * hz, hz, stamp, hashlib.sha256(data).hexdigest()]
                        )
                np.savez(root / f"{p}_{session}.npz", **arrays)
                with (root / f"{p}_{session}.receipts.csv").open("w", newline="") as ff:
                    log = csv.writer(ff)
                    log.writerow(RECEIPT_FIELDS)
                    log.writerows(reversed(records + [records[0]]))
    model = save(
        root / "scorer.json",
        dict(
            coef=np.arange(18).reshape(6, 3).tolist(),
            bias=[0.1, 0.2, -0.3],
            cuts=dict(early=0.3, recent=0.2),
        ),
    )
    registration = dict(
        participants=reg,
        family=["recent_vs_early"],
        policy="immediate",
        budget=0,
        cap=4,
        sync_error=0,
        locked_before_enrollment=True,
    )
    return dict(raw=str(root), manifest=str(manifest), model=model), registration
