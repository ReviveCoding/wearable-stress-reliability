"""CPU inference for the five C2 research folds. Outputs are uncalibrated class probabilities."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from healthsense.models.neural import _EncoderNet

KEYS = ("sequence", "modality_mask", "quality", "timing_offset_ms", "motion_artifact_score", "channel_modalities")


@torch.inference_mode()
def predict(folder, fold, inputs):
    config = json.loads((folder / "encoder.json").read_bytes())
    net = _EncoderNet(*(config[k] for k in ("n_channels", "n_modalities", "hidden_dim", "n_classes", "dropout")))
    state = torch.load(folder / f"fold_{fold}.pt", map_location="cpu", weights_only=True)
    net.module.load_state_dict(state)
    net.module.eval()
    arrays = [np.asarray(inputs[k]) for k in KEYS]
    n = len(arrays[0])
    shapes = [(n, 60, 6), (n, 4), (n, 4), (n, 4), (n,), (6,)]
    for k, arr, shape in zip(KEYS, arrays, shapes):
        if n == 0 or arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"expected finite {k} with shape {shape}")
    if not np.isin(arrays[-1], [0, 1, 2, 3]).all():
        raise ValueError("invalid channel to modality map")
    scaler = json.loads((folder / "normalization.json").read_bytes())[str(fold)]
    mean, std = (np.array(scaler[k], dtype="f") for k in ("mean", "std"))
    arrays[0] = (arrays[0].astype("f") - mean) / std
    cm = torch.tensor(arrays[-1], dtype=torch.long)
    logits = []
    for start in range(0, n, 128):
        batch = [torch.tensor(a[start:start + 128], dtype=torch.float32) for a in arrays[:-1]]
        logits.append(net.forward(*batch, cm)[0])
    return torch.cat(logits).softmax(1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--input", type=Path, help="Canonical NPZ with unstandardized windows")
    parser.add_argument("--evaluate", action="store_true", help="Score the supplied fold's final windows")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            p = predict(args.weights, args.fold, data)
            if args.evaluate:
                y = data["labels"]
                if y.shape != (len(p),) or not np.isin(y, [0, 1, 2]).all():
                    parser.error("expected integer labels 0, 1 or 2")
                print(json.dumps({"n": len(p), "accuracy": float((p.argmax(1) == y).mean())}))
                return
    elif args.evaluate:
        parser.error("--evaluate requires --input")
    else:
        demo = [np.zeros((1, 60, 6)), np.ones((1, 4)), np.ones((1, 4)),
                np.zeros((1, 4)), np.zeros(1), np.array([0, 1, 2, 3, 3, 3])]
        p = predict(args.weights, args.fold, dict(zip(KEYS, demo)))
    for row in p:
        print(json.dumps(row.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
