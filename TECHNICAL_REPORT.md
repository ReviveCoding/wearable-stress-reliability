# Evaluating wrist estimates at the time a decision is due

Technical report · wearable-stress-reliability

HealthSense-RCP evaluates two uses of wrist signals. A heart-rate estimate must be available at its target time. A stress alert must identify an episode without spending too much time in alarm during confirmed nonstress. The two endpoints use different participants, clocks and denominators.

## Heart rate on PPG-DaLiA

The comparison keeps 64,622 targets with estimates from every on-time method, including 8,885 rapid-change windows. Compute mean absolute error within participant and then average over 15 participants. This prevents a longer recording from dominating the estimate.

| On-time estimate | Participant-mean MAE in bpm |
| --- | ---: |
| Single eight-second estimate | 17.2281 |
| Mean of three past estimates | 16.2751 |
| Past mean with bias correction | 15.5195 |

Bias correction reduced error by 0.7557 bpm. The 10,000-draw participant-bootstrap interval was 0.3420 to 1.1818 bpm. Twelve participants improved and three worsened. The rapid-change reduction was 1.7200 bpm. Controls using two or four seconds of future signal cannot enter this deadline comparison.

## Stress alerts on WESAD

The earlier five-fold participant-held-out study reported a 16.0 percentage point macro-F1 gain for C1 over C2 but withheld release. The corrected alert replay asks a different question. It aligns chest annotations with wrist targets, preserves the frozen scores and counts false-alert duration against 23,186.004 seconds of confirmed baseline and amusement time.

| Fixed policy | Episodes found | Alert within 60 seconds | False-alert minutes per nonstress hour |
| --- | ---: | ---: | ---: |
| Independent baseline | 14/15 | 10/15 | 8.074 |
| Previously selected | 14/15 | 8/15 | 8.817 |

Both exceed the eight-minute budget. Replaying the policy after correcting the clock leaves selection unchanged. Reselecting on corrected calibration participants remains a separate experiment.

## Reproduction

Use the physiology protocol and aggregate results to check window eligibility, participant weights and exposure time. The historical classification comparison is documented in the HealthSense-RCP technical documentation report, section 1. CPU smoke tests exercise synthetic signals. These offline evaluations do not establish clinical performance.

## Source record

- [Project documentation at 3d9fa59fb](https://github.com/ReviveCoding/wearable-stress-reliability/blob/3d9fa59fb8ca2acc4841a551411e614a80d8fc2c/README.md)
- [docs/physiology-results.md](https://github.com/ReviveCoding/wearable-stress-reliability/blob/3d9fa59fb8ca2acc4841a551411e614a80d8fc2c/docs/physiology-results.md)
- [docs/results.json](https://github.com/ReviveCoding/wearable-stress-reliability/blob/3d9fa59fb8ca2acc4841a551411e614a80d8fc2c/docs/results.json)
- [docs/ci_scope.md](https://github.com/ReviveCoding/wearable-stress-reliability/blob/3d9fa59fb8ca2acc4841a551411e614a80d8fc2c/docs/ci_scope.md)
