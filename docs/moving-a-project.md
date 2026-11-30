# Continue on another computer

## Restore the source

The Git bundle preserves the commit history and release tag. Copy the bundle to the new computer and run these commands from its directory. Git reads the bundle locally.

```sh
git clone --branch main wearable-stress-reliability-v0.7.1.bundle wearable-stress-reliability
cd wearable-stress-reliability
git rev-parse HEAD
git rev-list -n 1 v0.7.1
```

The two commands should print the same commit for this release. To fetch future updates, set the remote to the project repository.

```sh
git remote set-url origin https://github.com/ReviveCoding/wearable-stress-reliability.git
```

The source distribution on the release page also contains the package, tests and verification scripts. GitHub supplies source archives for the tagged commit.

## Start a fresh Python environment

Use Python 3.11 or 3.12 to match a tested platform. Create a virtual environment in the restored checkout with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Install the checkout and its test dependencies with `python -m pip install -e ".[dev]"`. Installation needs a package index or matching local wheels.

```sh
healthsense-protocol plan hr-bias
python -m pytest tests -ra
```

## Reconnect data and results

Preserve the complete run directory when copying results. For the stress-model benchmark, verify a copied run from the source checkout with `python scripts/verify_artifacts.py path/to/run`. The verifier checks file sizes and SHA-256 values and accepts manifests written on Windows or Linux.

For physiology experiments, keep the decision ledger, participant table, configuration, input hashes and verification report together. The output directory of each new run must be new. Copy the original recordings and frozen reproduction archive according to their data access terms. Supply the local paths to preflight before starting a real-data run.

```sh
healthsense-protocol preflight hr-bias --input kit="/path/to/G5_HealthSense_Reproduction_Kit_EN.zip" --input public_zip="/path/to/PPG_FieldStudy.zip"
```

The preflight checks file presence. During execution the protocol also checks the registered SHA-256 values. Use the [tested numerical environment](ci_scope.md) to compare with the frozen archive.

[Release downloads](https://github.com/ReviveCoding/wearable-stress-reliability/releases)
