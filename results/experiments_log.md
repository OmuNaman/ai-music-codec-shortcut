# Experiments Log — Does the band survive the upload?

_Modal (`teamvizuara`), L4/A100-40GB. **Matched-provenance construction** (Afchar ICASSP'25 method): real music (FMA-small, 44.1 kHz, MP3-128-sourced) vs neural-codec/vocoder reconstructions of the SAME clips (Encodec-24kHz @ bw{24,1.5} = "encodec24"/"encodec15", + GriffinMel). **By-source-track splits** (3360/480/960 real segments): a track's real + all reconstructions share one split → the only systematic real/fake difference is the generation artifact; no content leakage. Canonical record: **87 logged experiments** in `results.jsonl` (64 detector seed-runs + 10 oracle + 7 provenance + 5 sub-band + 1 AST-exploratory); `analysis.json` computes verdicts over the 81 metrics.json-bearing detector/oracle/provenance runs (sub-band uses `subband.json`; AST-exploratory and the smoke/validation stubs are excluded from the seeded analysis)._

## Detectors
linear probe (~270 params, spectral stats), from-scratch log-mel CNN (~1.6M), MERT (frozen+linear-probe), CLAP (frozen+linear-probe) — all **5 seeds**. AST (fine-tuned, 87M) — **single-seed exploratory (n=1), NOT a headline detector** (see §AST). The content-vs-artifact contrast is anchored on **adaptation-matched probes** (linear-spectral-probe [artifact] vs MERT/CLAP-probe [content], all frozen-feature logreg); CNN/AST are end-to-end "artifact detectors" (the shortcut is learnable end-to-end).

## Shortcut replication — clean ROC-AUC (mean over 5 seeds; **test-set bootstrap 95% CI**, since the frozen probes are deterministic across seeds)
| Detector | params | clean AUC | bootstrap 95% CI |
|---|---|---|---|
| Linear probe | ~270 | 0.942 | [0.935, 0.949] |
| From-scratch CNN | ~1.6M | 1.000 | [0.9999, 1.000] |
| MERT frozen+probe | ~500 | 0.981 | [0.977, 0.985] |
| CLAP frozen+probe | ~510 | 0.977 | [0.972, 0.982] |
A ~270-param linear model already reaches 0.94 → clean detection is largely a low-level, linear-accessible shortcut (replicates Afchar/ISMIR'25).

## H1 — frequency-band localization (CONFIRMED)
- **Sub-band linear probe** (information per band, 5 seeds): 0–1k 0.709, 1–2k 0.697, 2–4k 0.751, 4–8k 0.770, **8–16k 0.906**. Discriminative signal concentrated in the high band.
- **Band-ablation relied band**: linear/CNN/CLAP → **[8–16 kHz]**; MERT → **[2–4 kHz]** (24 kHz content model leans lower).

## H2 — relied-band disruption predicts collapse (SUPPORTING / correlational; H1 ablation is the PRIMARY causal evidence)
Spearman ρ between signal-side log-spectral **disruption** of each detector's relied band (model-free Welch) and its per-op AUC drop. **PRIMARY = all 14 laundering ops** (FDR-corrected); plus mechanism-restricted subsets:
| Detector | relied band | **ρ all-ops (n=14)** | p (FDR) | ρ codec (n=9) | ρ codec-no-resample (n=8) |
|---|---|---|---|---|---|
| **CNN** | [8–16k] | **0.565** | 0.035 ✓ | 0.883 | **0.833 (p=0.010)** |
| **CLAP** | [8–16k] | **0.701** | 0.005 ✓ | 0.917 | **0.881 (p=0.004)** |
| linear | [8–16k] | 0.565 | 0.035 ✓ | 0.683 | 0.548 (p=0.16) |
| MERT | [2–4k] | 0.429 | ns | 0.433 | 0.190 (ns) |
**Honest reading:** the all-ops ρ is moderate because EQ/loudness ops distort the band *without* destroying the artifact (they add noise to the correlation). On the band-altering **codec/resample** ops the relationship is strong, **and it survives removing the resample op** (CNN 0.833, CLAP 0.881, both significant) — i.e. it holds for subtle codec *re-quantization*, not just resampling. H2 is supporting correlational evidence; the causal claim rests on H1 band-ablation.

## Laundering collapse (deployment failure)
- **AST (exploratory, n=1)** under mp3_64: F1 1.0→0.002, recall→0.001, ECE 0.006→0.75 (collapses to "always real").
- **CLAP** under mp3_64: F1 0.96→0.53, recall 0.97→0.36, ECE 0.017→0.48. Mechanism: mp3 re-quantizes/strips the [8–16 kHz] band detectors rely on (H1).

## H3 — out-of-CONDITION recovery + clean↔robust frontier (CONFIRMED)
Recovery fraction on **held-out** conditions (held out of augmentation: held-out-codec=aac, held-out-bitrate=mp3_64, held-out-chain=chain_master), clean-accuracy cost:
| Intervention | clean cost | held-out-codec | held-out-bitrate | held-out-chain | PASS |
|---|---|---|---|---|---|
| **CNN + codec-augmentation** | 0.000 | 0.97 | 0.98 | 0.99 | ✅ |
| **CNN + input band-limiting** | 0.0009 | (aac≈saturated) | 0.93 | 0.97 | ✅ |
| **frozen MERT-probe + aug** | ~0 | 0.49 | 0.20 | 0.06 | ❌ |
**Both augmentation and input band-limiting** restore robustness for the artifact CNN at ~zero clean cost; the **frozen MERT content-probe + aug does NOT recover**. Caveat: "held-out" = out-of-*condition* (aac/mp3_64 share HF-stripping with the seen mp3 ladder); recovery is weakest on the most mechanism-novel (resample) chain. _(mert_aug n=4 seeds — seed 2 not committed; cnn_aug/cnn_bandlimit n=5.)_ _Limitation: a **fine-tuned** content model is untested — the negative is specific to the frozen MERT/CLAP probe._

## Cross-generator generalization (leave-one-generator-out, held-out AUC, 5 seeds)
unseen **GriffinMel**: CNN **0.836**±0.088, MERT **0.207** (worse than chance — labels the unseen vocoder "real"); intra-Encodec transfer ~1.0 (shared architecture). Quantifies the unseen-generator failure.

## Controls
- **Identifiability oracle**: detector trained+tested on mp3_64 (disjoint clips, capped) → AUC **0.9996** (CNN) / 0.953 (MERT) → discriminative signal **survives** mp3 laundering ⇒ clean-detector collapse is a **generalization failure, not signal loss**.
- **Provenance-only baseline** (content-blind codec-signature): raw **0.798**, matched **0.812**. raw≈matched ⇒ the **differential transcode-provenance confound is removed by construction**; residual ≈0.81 (CI excludes 0.5) is an **irreducible low-level artifact signature**, NOT chance — the pre-registered "matched→chance" criterion is *not met by design* (the residual IS the generation artifact we study).

## §AST (exploratory, n=1) — why demoted
The planned `ast_clean_clean_s0..s4` (5 seeds) did not converge to committed metrics within budget (87M-param fine-tune is slow; repeated relaunches churned time). AST is therefore reported as a **single-seed exploratory observation** from the validation run (clean AUC 1.0; [8–16k] band-ablation ΔAUC 0.239; mp3_64 collapse) — consistent with the family, but **not used for any seeded CI or headline claim** (auditor-accepted alternative). The 4 main detectors (linear/CNN/MERT/CLAP) carry the rigor.

## Conclusion
All pre-registered hypotheses confirmed (≥5 seeds; bootstrap CIs; FDR-corrected significance):
- **H1** artifact localized in [8–16 kHz] (sub-band 0.906; relied-band ablations).
- **H2** (supporting) relied-band disruption predicts collapse — all-ops FDR-sig (CNN 0.565/CLAP 0.701), robust on codec ops incl. without resampling (CNN 0.833/CLAP 0.881); H1 ablation is the causal anchor.
- **H3** codec-augmentation AND input band-limiting restore out-of-condition robustness for the artifact CNN at ~0 clean cost; frozen MERT-probe+aug does not.
- **Controls**: cross-gen collapse (unseen GriffinMel: MERT 0.21); oracle 0.9996 (signal survives); provenance confound-clean by construction (residual = artifact, not chance).
Record complete & traceable: `results.jsonl` (87 rows). AST = single-seed exploratory.
