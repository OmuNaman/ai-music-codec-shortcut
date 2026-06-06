# Which Band, and Does It Survive the Upload? Frequency-Localized Shortcuts in AI-Generated-Music Detectors and a Laundering-Robust Recipe

AI-generated-music (AIGM) detectors report ~99% clean accuracy, yet a ~270-parameter linear probe nearly matches them, which means the task is largely solved by a low-level **shortcut** rather than by musical content. Using a **matched-provenance** construction (real music vs. neural-codec/vocoder reconstructions of the *same* clips, so the only systematic difference is the generation artifact), we causally localize that shortcut to the **8–16 kHz band**, show it **does not survive real-world laundering** (lossy transcoding, resampling, re-encoding) or unseen generators, prove the signal nonetheless survives (so the failure is one of *generalization*, not signal), and validate a deployable recipe that restores robustness at ~zero clean-accuracy cost. All claims use ≥5 seeds, bootstrap CIs, and FDR-corrected significance.

📄 **Paper:** [paper/paper.pdf](paper/paper.pdf) · 🌐 **Project page:** https://omunaman.github.io/ai-music-codec-shortcut/ · 💻 reproducible on [Modal](https://modal.com)

## Summary
- **Problem.** Are AIGM detectors detecting music, or a neural-codec fingerprint, and does it survive the upload/streaming pipeline?
- **Approach.** A matched-provenance benchmark + a detector family (linear, CNN, AST, frozen MERT/CLAP probes), causal frequency-band ablations, a 14-operation laundering grid with a model-free signal-side band-disruption measure, an out-of-condition robustness frontier, and two controls (provenance-only baseline, identifiability oracle).
- **Key results.** The shortcut lives in **8–16 kHz** (sub-band probe AUC 0.906; CNN band-ablation ΔAUC 0.344). Under MP3-64 the CNN collapses at its fixed threshold from **F1 0.999 → 0.024**; an unseen vocoder drives a content probe to **AUC 0.207** (below chance). An oracle trained on laundered audio recovers **AUC 0.9996** (signal survives). **Codec augmentation and input band-limiting** restore out-of-condition robustness (recovery 0.94/0.98/0.99) at ~0 clean cost; a frozen content probe does not (0.15/0.14/0.06).

## Headline results (real numbers from `results/`)
| Detector | Params | Clean ROC-AUC ↑ | Relied band | mp3-64 AUC | mp3-64 F1 |
|---|---|---|---|---|---|
| Linear probe | ~270 | 0.942 | 8–16 kHz | 0.886 | 0.868 |
| **From-scratch CNN** | ~1.6M | **1.000** | 8–16 kHz | 0.824 | **0.024** |
| MERT (frozen) + probe | frozen | 0.981 | 2–4 kHz | 0.977 | 0.954 |
| CLAP (frozen) + probe | frozen | 0.977 | 8–16 kHz | 0.905 | 0.530 |

Controls: provenance-only raw **0.798** ≈ matched **0.812** (the construction removes the differential provenance confound; the residual is the artifact, not chance). Identifiability oracle (train+test on laundered audio): **0.9996**.

## Repository layout
- `src/` — experiment pipeline (`modal_app.py`), the statistics/verdict layer (`analyze.py`), config generator (`gen_configs.py`), experiment `configs/`, plotting (`make_plots.py`), and the PaperBanana diagram driver + figure descriptions (`pb_generate.py`, `edit_image.py`, `figure_descriptions/`).
- `results/` — append-only ledger (`results.jsonl`), narrative log (`experiments_log.md`), and the computed verdicts/CIs/stats (`analysis.json`, including the `deployment_collapse` block).
- `paper/` — LaTeX source, final figures, and the compiled `paper.pdf`.

The project page lives on the `gh-pages` branch (see the Project page link above).

## Reproduce
```bash
pip install -r requirements.txt && modal setup
# data construction -> generation -> laundering (run the exp00/exp01/exp02 configs), then:
modal run src/modal_app.py --config-json "@src/configs/exp04_clean_core.json"   # clean detectors
modal run src/modal_app.py --config-json "@src/configs/exp10_subband_s0.json"   # H1 sub-band probes
modal run src/modal_app.py --config-json "@src/configs/exp13_h3.json"           # H3 interventions
python src/analyze.py        # compute analysis.json (H1/H2/H3 verdicts, CIs, FDR)
python src/make_plots.py     # data-plot figures
```
Detectors: linear log-mel probe, from-scratch log-mel CNN, AST (exploratory), frozen MERT/CLAP probes. Data: FMA-small (real) + Encodec-24kbps@{24,1.5} and Griffin-Lim reconstructions, 44.1 kHz, 5 s clips, by-source-track splits.

## Citation
```bibtex
@misc{kudale2026codecshortcut,
  title  = {Which Band, and Does It Survive the Upload? Frequency-Localized Shortcuts in AI-Generated-Music Detectors and a Laundering-Robust Recipe},
  author = {Kudale, Prit and Dwivedi, Naman and Dandekar, Raj and Dandekar, Rajat and Panat, Sreedath},
  year   = {2026},
  note   = {Vizuara AI Labs}
}
```
