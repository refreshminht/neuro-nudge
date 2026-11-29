# Execution vs. imagery mu/beta power across the scalp: interpretation

Exploratory analysis, S001–S020. Execution = R03 and R07, imagery = R04 and R08; R11 and R12 were not used.
Data are the original 8–30 Hz filtered, unstandardized epochs (0.5–3.5 s after cue, microvolts). Band power
is the Welch power spectrum integrated over mu (8–13 Hz) and beta (13–30 Hz), in dB, averaged over trials
within each participant and condition. All differences are imagery minus execution, and the 20 participants
are the sample for every statistic. These are task-period power differences, not baseline-normalized ERD.

## Channel groups (fixed before looking at results)

- Central sensorimotor (15): FC3, FC1, FCz, FC2, FC4, C3, C1, Cz, C2, C4, CP3, CP1, CPz, CP2, CP4.
- Peripheral (23): the outer ring of the cap, where eye and scalp/neck muscle activity is strongest.
  - Frontal edge (7): Fp1, Fpz, Fp2, AF7, AF8, F7, F8.
  - Temporal edge (8): FT7, FT8, T7, T8, T9, T10, TP7, TP8.
  - Posterior edge (8): P7, P8, PO7, PO8, O1, Oz, O2, Iz.

## Results

| Band | Central | Peripheral | Central − peripheral |
|---|---|---|---|
| Mu | +0.35 dB (SD 0.81; 13 of 20 participants positive; p = 0.07) | +0.04 dB (SD 0.72; 11 of 20; p = 0.79) | +0.31 dB (SD 0.44; 17 of 20; p = 0.006) |
| Beta | +0.11 dB (SD 0.57; 10 of 20; p = 0.40) | −0.18 dB (SD 0.75; 7 of 20; p = 0.30) | +0.29 dB (SD 0.55; 15 of 20; p = 0.03) |

**Where are the strongest differences?** They are small everywhere: no channel exceeds 0.6 dB in either
band, and none of the 64 channels survives FDR correction (smallest q = 0.26 for mu, 0.93 for beta). In the
mu band, power is slightly higher in imagery over centro-parietal and parietal midline channels (largest at
POz, CP1, Pz, PO4, P4, about +0.4 to +0.5 dB) and slightly lower at the frontal pole (Fp2, −0.45 dB). In the
beta band the largest values are negative (higher in execution) at frontal-edge and temporal-edge channels
(AF8 −0.57, Fp2 −0.46, FT8 −0.45, T8 −0.40 dB).

**Mu or beta?** The mu pattern is the more coherent one: 49 of 64 channels are positive and the central
group mean is +0.35 dB, against +0.11 dB for beta. Neither band shows a reliable channel-level effect.

**Consistency across participants.** Low. Participant central-group differences range from −1.0 to +2.1 dB
for mu and −0.6 to +1.4 dB for beta, and the between-participant SD (about 0.8–0.9 dB per channel) is two to
three times the group mean. Only 13 of 20 participants show higher central mu power in imagery.

**Central vs. peripheral.** This is the most consistent result. In both bands the imagery-minus-execution
difference is about 0.3 dB more positive over central channels than over the peripheral ring, in 17 of 20
participants for mu and 15 of 20 for beta. So the two channel groups do behave differently, but the mu
difference is not confined to sensorimotor channels: it extends over parietal and posterior-edge channels
(+0.32 dB), which is as compatible with a broad posterior alpha change as with a sensorimotor one.

**Muscle activity and other artifacts.** The beta pattern, with more power during execution at frontal-edge
and temporal-edge channels, is where scalp, jaw and neck muscle activity or eye movements during real
movement would be expected to appear, so a muscle or ocular contribution to the execution condition cannot
be ruled out. These peripheral beta values are also the most variable (SD 1.4–2.0 dB at AF8, Fp2, T8) and
are not significant, so they should be read as a caution, not as evidence of contamination. The 8–30 Hz
filter removes most high-frequency EMG, which limits what this analysis can show either way. Scalp
topographies alone cannot establish a neural or muscular source.

**Recording-run effects.** Run order is confounded with condition: every imagery run directly follows an
execution run (R03 → R04, R07 → R08). Within a condition, central mu power rises from the earlier to the
later run by +0.69 dB for execution (R07 − R03, p = 0.01) and +0.66 dB for imagery (R08 − R04, p = 0.03).
That between-run change is about twice the imagery-minus-execution difference (+0.35 dB), and it points the
same way a time-on-task drift would (later runs, more mu). A gradual drift of this size could account for a
substantial part of the apparent imagery effect. The two run pairs give similar central mu differences
(R04 − R03 +0.36 dB, R08 − R07 +0.33 dB), which is what either a real condition effect or a steady drift
would produce, so this analysis cannot separate them.

## Summary

Execution and imagery have very similar task-period mu and beta power across the scalp in this cohort.
There is a weak tendency for more mu power in imagery over central and parietal channels and more beta power
in execution at the edge of the cap, with a consistent central-versus-peripheral contrast of about 0.3 dB.
None of the channel-level effects is statistically reliable, they vary widely between participants, and they
are smaller than the run-to-run change within a condition.

## Files

- `subject_channel_bandpower.csv`: power per participant, band and channel (each run, each condition, and the difference).
- `execution_imagery_power_differences.csv`: per channel and band, mean difference across participants, SD, t, p, FDR q.
- `regional_power_comparison.csv`: per participant and band, channel-group differences and run-to-run changes.
- `regional_power_summary.csv`: group mean, SD and t-test for every column of the regional file.
- `execution_imagery_mu_topomap.png`, `execution_imagery_beta_topomap.png`, `regional_power_comparison.png`.
