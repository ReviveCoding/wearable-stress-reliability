# Continuous integration

| Check | Environment | Coverage |
|---|---|---|
| Repository integrity | Windows, Python 3.11 | Editable installation, CPU-only workflow guard, Ruff formatting and lint, bytecode compilation, unit and synthetic end-to-end tests, package build |
| Installed protocol | Linux, Python 3.12 | Source distribution and wheel build, SHA-256 checksums, cross-platform artifact verification, installed command, and physiology regression tests run outside the repository |

The installed-protocol job uses NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0. It publishes the tested wheel, source distribution and checksum file as a workflow artifact for seven days.

Public CI uses synthetic signals and labels. Five comparisons require the separately maintained frozen reproduction archive. To run them locally, set `G5_PILOT_KIT` to the verified archive and run `python -m pytest tests/g5_protocol -ra`. The archive is identified by its byte length and SHA-256 in the installed protocol. Real-data benchmark results and the corrected fixed-policy replay are documented separately.

[Research results](physiology-results.md)
