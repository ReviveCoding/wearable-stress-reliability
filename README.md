# HealthSense-RCP

HealthSense-RCP evaluates wrist heart-rate estimates and stress alerts on held-out participants. It includes a participant-disjoint stress-model benchmark and a physiology protocol for target-time evaluation, personal baselines, alert timing and external transfer. It is an offline, non-clinical research package.

On PPG-DaLiA, bias correction reduced participant-mean heart-rate error from 16.275 to 15.519 bpm across 15 people. On WESAD, a corrected fixed-policy replay found that both alert policies exceeded the false-alert budget. The [results and evaluation denominators](docs/physiology-results.md) describe both findings.

## What it implements

| Candidate | Role |
|---|---|
| C0 | majority/no-alert sanity bound |
| C1 | quality-aware gradient-boosted operational baseline |
| C2 | mask- and quality-gated temporal Transformer |
| C3 | PHT-derived Reference-Conditioned Physiological Phase residual model |
| C4 | optional ABC-inspired temporal boundary correction |
| C5 | calibrated selective routing surface |

The canonical benchmark keeps all sessions of a participant in the same split. Temporal correction, binary transition labels and episode metrics use separate clocks for each dataset, participant, session and sensor configuration. Rerun multi-session evaluations before using earlier participant-level recall, bootstrap intervals or release decisions.

The canonical output combines participant-disjoint scoring, calibration, threshold selection on development participants only, robustness scenarios, latency, release decisions, figures, model cards, and checksum-verified artifacts.

## Install and run the synthetic CPU benchmark

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip check
python -m healthsense.cli smoke --output-root outputs --run-id smoke-local
python scripts/verify_artifacts.py outputs/smoke-local
```

These commands run from a source checkout. Use a new run ID to keep an earlier result. On Linux/macOS, activate with `source .venv/bin/activate`.

The default packaged configuration is CPU-only by design, allowing the same smoke path to run locally and on GitHub-hosted CPU runners. It is a synthetic engineering check, not WESAD or PhysioNet evidence.

## Run the physiology protocol

```sh
healthsense-protocol plan hr-bias
healthsense-protocol preflight hr-bias
```

The planner lists required files, signal timing and comparison arms for each of 15 tasks. Preflight exits with status 2 when an input is missing. Both commands can run before any recordings have been obtained. Paths in the default profile are relative to the current working directory. To supply the frozen archive and the publisher recording at another location, pass each path explicitly.

```sh
healthsense-protocol run hr-bias --input kit=/path/to/G5_HealthSense_Reproduction_Kit_EN.zip --input public_zip=/path/to/PPG_FieldStudy.zip --output outputs/hr-bias-01
```

Each run writes its decision ledger, participant summaries, timing, input hashes and verification result into a new directory. The stress protocol uses WESAD baseline and amusement as confirmed nonstress. Use `python -m g5.cli --help` for the task list.

For heart-rate registries, use the same `session` IDs in the pulse and control tables. Legacy single-session archives may omit the field in both tables. Regenerate earlier heart-rate model locks with `hr-development` before transfer because the lock verifies the source code hashes.

To resume from a Git bundle or check results copied between Windows and Linux, see the [instructions for moving a project](docs/moving-a-project.md).

## Local verification

```sh
python -m pytest tests -ra
python -m build
```

| Verification scope | Required inputs | How to interpret the result |
|---|---|---|
| Public CPU checks | Synthetic signals and labels | The [CI jobs](docs/ci_scope.md) check packaging and protocol behavior. |
| Five historical comparisons | Set `G5_PILOT_KIT` to the verified archive and run `python -m pytest tests/g5_protocol -ra`. | Without the archive, the comparisons are skipped. Check the skip summary before reporting coverage. |
| New physiology run | Run `healthsense-protocol preflight hr-bias` with the required files. | Exit status 2 indicates a missing input. The preflight does not score a participant. |
| GPU evaluation | Supply the processed windows and metadata and request `--device cuda` as shown below. | Verify the resolved device in the run manifest before comparing timings. |

## Real-data boundaries

- Raw WESAD and PhysioNet data are excluded from version control and release bundles.
- The `healthsense prepare-wesad` command requires `--trust-pickle` for the original WESAD files.
- Prepared PhysioNet windows remain unlabelled until a reviewed tag map is supplied.
- External validation requires a shared feature schema and cannot select a champion or advance a release.
- C3's reference anchors are built from training data only. A training row cannot reference itself as an anchor.

## Device configuration

The packaged smoke profile uses CPU intentionally. For an explicit GPU research run, pass the device at the CLI boundary so the resolved value is included in the manifest configuration hash:

```powershell
python -m healthsense.cli evaluate-canonical `
  --npz "data\processed\wesad\wesad_canonical_windows.npz" `
  --metadata "data\processed\wesad\wesad_window_metadata.csv" `
  --output-root outputs `
  --run-id wesad-development `
  --device cuda
```

A requested `cuda` run fails closed when CUDA is unavailable. Run manifests record the requested configuration, resolved device, hardware snapshot, synchronized inference p50/p95/p99 latency, and GPU peak memory where applicable.

## Interpretation

The benchmarks support comparisons under their recorded participants, signals, selection rules and clocks. Clinical use and cross-device deployment require separate validation.

[Research results](docs/physiology-results.md) · [Aggregate measurements](docs/results.json)

## Technical report

[PDF, 6 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)

## Pretrained weights and inference

Run the five participant-disjoint C2 models on canonical WESAD wrist windows. Each fold has its own mask-aware temporal encoder and training-only channel normalization. This is a research benchmark for stress classification.

[Download the weights](https://github.com/ReviveCoding/wearable-stress-reliability/releases/tag/c2-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](infer_c2.py)
