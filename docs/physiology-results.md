# Wearable physiology results

## Heart rate at the target deadline

The PPG-DaLiA analysis compared wrist heart-rate estimates against the ECG reference at the same target time. The primary comparison uses 64,622 windows with estimates from every on-time method, including 8,885 rapid-change windows. Each of the 15 participants contributes one mean absolute error (MAE) to the final average.

| On-time method | Participant-mean MAE (bpm) |
|---|---:|
| Single 8-second estimate | 17.228085 |
| Mean of three past estimates | 16.275128 |
| Mean of three past estimates with bias correction | 15.519450 |

Bias correction reduced MAE by 0.755678 bpm relative to the past mean. The 95% participant-bootstrap interval for the reduction was 0.3420 to 1.1818 bpm (10,000 draws). Twelve participants improved and three worsened. On the rapid-change subset the reduction was 1.7200 bpm (95% interval 1.4049 to 2.0308). The +2 and +4 second controls each had 64,637 targets and used samples after the deadline. The evaluation retained the bias-corrected baseline.

## WESAD affect and stress

Using recent personal references for both enrollment and scoring, the frozen amusement rule issued a decision for all 932 scheduled windows. It flagged 52 of 172 amusement windows, 28 of 439 neutral windows and 28 of 321 stress windows.

The stress analysis aligns the raw chest-sample clock with the wrist target clock before matching task onsets and alerts. An independent replay matched all 321 eligible stress target keys and recovered the 932 frozen scores. Each policy had 2,895 scheduled targets. The false-alert denominator was 23,186.004 seconds of confirmed nonstress, using the baseline and amusement labels. The analysis tracked unknown and excluded wear time separately.

| Fixed alert policy | Episodes detected | First alert within 60 s | False-alert minutes per confirmed nonstress hour |
|---|---:|---:|---:|
| Independent baseline | 14/15 | 10/15 | 8.074 |
| Previously calibration-selected policy | 14/15 | 8/15 | 8.817 |

Both exceeded the prespecified budget of 8 minutes per confirmed nonstress hour. The participant-mean difference in stress-duration recall was +0.0408 for the previously selected policy (95% interval −0.0099 to +0.1034). This replay held the scores and policies fixed. Selecting the policy again on clock-corrected calibration participants remains pending.

## External rest and film comparisons

On the primary PhysioNet fold, switching from the early personal reference to the frozen recent-reference rule reduced later-rest amusement flags from 122/568 to 35/568 across 34 participants. The participant-mean change in flag rate was −0.1076 (95% interval −0.2065 to −0.0126). This measures false flags during rest. The corresponding film comparisons measured proxy agreement within each study. On EmoWear, agreement was 0.5109 across 53,902 within-position pairs and 48 participants (95% interval 0.4953 to 0.5261). The external analyses retained an inconclusive disposition.

These results describe retrospective research on the named datasets. The original stress framework retains its failure-analysis disposition. Large-scale heart-rate retraining and independent confirmation are outside the reported results.

[Machine-readable aggregate results](results.json)
