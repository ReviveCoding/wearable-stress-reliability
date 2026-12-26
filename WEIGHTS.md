# HealthSense WESAD C2 encoders

Run the five participant-disjoint C2 models on canonical WESAD wrist windows. Each fold has its own mask-aware temporal encoder and training-only channel normalization. This is a research benchmark for stress classification.

## Files and integrity

The package includes five C2 tensor state dictionaries, encoder settings and per-fold channel means and standard deviations. No WESAD samples, participant records, C1 objects or C3 anchor banks are distributed. C3 shares the encoders and needs separate reference data. See Schmidt et al. (2018), Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection. Research use only. Do not use these outputs for clinical decisions.

Download [healthsense-weights-v1.zip](https://github.com/ReviveCoding/wearable-stress-reliability/releases/download/c2-weights-v1/healthsense-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/wearable-stress-reliability/releases/download/c2-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/healthsense-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use Python 3.11 or 3.12 and a recent CPU build of PyTorch. The first inference command runs a synthetic window. The second measures accuracy on a locally prepared partition.

~~~sh
python -m pip install numpy "torch>=2.6"
python infer_c2.py weights --fold 1
python infer_c2.py weights --fold 1 --input fold_1_final.npz --evaluate
~~~

Obtain [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) from its provider and observe its terms. Use the study's native wrist preprocessing with 30-second windows, 5-second stride and 60 time steps. Preserve channel order. For each fold, subset the canonical window arrays to its final participants in the cross-subject plan. Do this before applying any normalization. Save the numeric arrays as an NPZ with these keys.

| Key | Shape | Contents |
| --- | --- | --- |
| sequence | N × 60 × 6 | Unstandardized wrist channels |
| modality_mask, quality, timing_offset_ms | N × 4 each | Three separate arrays, one value per modality |
| motion_artifact_score | N | Motion score per window |
| channel_modalities | 6 | Original channel map, integer indices 0 through 3, shared across windows |
| labels | N | Original integer class indices 0 through 2, needed for evaluation |

To reconstruct the five partitions from your own prepared files, install pandas and run the following in the canonical data directory. It follows [the original split function](src/healthsense/preprocessing/split.py) with seed 20260627 and keeps the shared channel map intact. Keep these derived files local.

~~~python
import numpy as np
import pandas as pd

metadata = pd.read_csv("wesad_window_metadata.csv", dtype={"subject_id": str})
ids = metadata["subject_id"].astype(str).to_numpy()
order = np.array(sorted(set(ids)))
np.random.default_rng(20260627).shuffle(order)
keys = ["sequence", "modality_mask", "quality", "timing_offset_ms",
        "motion_artifact_score", "labels"]
with np.load("wesad_canonical_windows.npz", allow_pickle=False) as data:
    for i, count in enumerate([473, 473, 464, 460, 462], start=1):
        rows = ids == order[i - 1]
        assert rows.sum() == count, "Check the input version and preprocessing"
        arrays = {key: data[key][rows] for key in keys}
        arrays["channel_modalities"] = data["channel_modalities"]
        np.savez(f"fold_{i}_final.npz", **arrays)
~~~

Run once per fold using the matching file and fold number. Omit `--evaluate` to get three class probabilities per row in the original class order. Compare the fraction of correct argmax labels in each fold separately. Exact replay requires the matching split and native window configuration. Avoid random window-level splits, which can mix participants.

## Verification scope

CPU inference on the original final partitions matched all 2,332 archived C2 class decisions. Fold accuracies were 55.81%, 57.93%, 84.48%, 13.70% and 42.86% on 473, 473, 464, 460 and 462 windows. Stress probabilities differed from the archived GPU results by at most 0.001023. This comparison covers C2 only.
