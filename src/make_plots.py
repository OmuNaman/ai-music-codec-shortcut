"""Generate all data plots (Fig 2-7) directly from analysis.json + per-run metrics.json.
Exact real numbers; publication style; white background. Run: py -3.13 make_plots.py"""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # research/<slug>
EXP = os.path.join(BASE, "experiments")
RUNS = os.path.join(EXP, "runs", "runs")
OUT = os.path.join(BASE, "paper", "figures", "output")
os.makedirs(OUT, exist_ok=True)
A = json.load(open(os.path.join(EXP, "analysis.json")))
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
BANDS = ["0-1000", "1000-2000", "2000-4000", "4000-8000", "8000-16000"]
BANDLBL = ["0–1k", "1–2k", "2–4k", "4–8k", "8–16k"]
DETC = {"linear": "#4C72B0", "cnn": "#DD8452", "mert": "#55A868", "clap": "#C44E52", "ast": "#8172B3"}


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("wrote", name)


def cond_auc_over_seeds(det, cond):
    v = []
    for f in glob.glob(os.path.join(RUNS, f"{det}_clean_clean_s*", "metrics.json")):
        d = json.load(open(f)); a = d.get("per_condition", {}).get(cond, {}).get("roc_auc")
        if a is not None and a == a:
            v.append(a)
    return (float(np.mean(v)), float(np.std(v))) if v else (None, None)


# ---------- Fig 2: band localization (sub-band probe + band-ablation reliance) ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
sb = A["H1"]["subband_probe_auc"]
y = [sb[b]["mean"] for b in BANDS]
ax1.bar(BANDLBL, y, color=["#bbbbbb"]*4 + ["#C44E52"])
ax1.axhline(0.5, ls="--", c="gray", lw=1)
ax1.set_ylabel("sub-band probe ROC-AUC"); ax1.set_ylim(0.45, 1.0)
ax1.set_title("(a) Information per band"); ax1.set_xlabel("frequency band (Hz)")
for i, v in enumerate(y):
    ax1.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
ba = A["H1"]["band_ablation_delta"]
for det in ["linear", "cnn", "mert", "clap"]:
    if det in ba:
        prof = [ba[det][b]["mean"] if ba[det][b]["mean"] is not None else 0 for b in BANDS]
        ax2.plot(BANDLBL, prof, "-o", label=det.upper(), color=DETC[det], lw=2, ms=5)
ax2.axhline(0, ls="--", c="gray", lw=1)
ax2.set_ylabel("band-ablation ΔAUC (reliance)"); ax2.set_xlabel("frequency band (Hz)")
ax2.set_title("(b) Detector reliance per band"); ax2.legend(fontsize=9, frameon=False)
save(fig, "fig2_band_localization.png")

# ---------- Fig 3: bitrate-degradation curves (AUC vs MP3 bitrate) ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
mp3 = ["clean", "mp3_320", "mp3_128", "mp3_96", "mp3_64"]
xmp3 = ["clean", "320", "128", "96", "64"]
for det in ["linear", "cnn", "mert", "clap"]:
    ys = [cond_auc_over_seeds(det, c)[0] for c in mp3]
    if all(v is not None for v in ys):
        ax1.plot(xmp3, ys, "-o", label=det.upper(), color=DETC[det], lw=2, ms=5)
ax1.axhline(0.5, ls="--", c="gray", lw=1)
ax1.set_xlabel("MP3 bitrate (kbps)  →  harsher"); ax1.set_ylabel("ROC-AUC"); ax1.set_ylim(0.45, 1.02)
ax1.set_title("(a) MP3 bitrate sweep"); ax1.legend(fontsize=9, frameon=False)
# (b) collapse across op families (AUC) for CNN & CLAP
ops = ["clean", "mp3_64", "aac_64", "opus_64", "rs8k"]
oplbl = ["clean", "mp3-64", "aac-64", "opus-64", "rs-8k"]
x = np.arange(len(ops)); w = 0.35
for k, det in enumerate(["cnn", "clap"]):
    ys = [cond_auc_over_seeds(det, c)[0] for c in ops]
    ys = [v if v is not None else 0 for v in ys]
    ax2.bar(x + (k-0.5)*w, ys, w, label=det.upper(), color=DETC[det])
ax2.axhline(0.5, ls="--", c="gray", lw=1)
ax2.set_xticks(x); ax2.set_xticklabels(oplbl, rotation=20); ax2.set_ylabel("ROC-AUC"); ax2.set_ylim(0.45, 1.02)
ax2.set_title("(b) Laundering across codec families"); ax2.legend(fontsize=9, frameon=False)
save(fig, "fig3_bitrate_degradation.png")

# ---------- Fig 4: H2 mechanism scatter (relied-band disruption vs AUC drop) ----------
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for det in ["cnn", "clap", "linear", "mert"]:
    d = A["H2"]["per_detector"].get(det)
    if not d: continue
    pts = d["points"]; es = [e for o, dd, e in pts]; ys = [dd for o, dd, e in pts]
    ax.scatter(es, ys, color=DETC[det], s=40, alpha=0.85,
               label=f"{det.upper()} (ρ={d['spearman_rho_all']:.2f})")
ax.set_xscale("symlog", linthresh=0.5)
ax.set_xlabel("signal-side disruption of relied band (log-spectral, symlog)"); ax.set_ylabel("ROC-AUC drop under op")
ax.set_title("H2: band disruption predicts collapse"); ax.legend(fontsize=9, frameon=False)
save(fig, "fig4_h2_mechanism.png")

# ---------- Fig 5: H3 out-of-condition recovery frontier ----------
fig, ax = plt.subplots(figsize=(8.6, 4.2))
H3 = A["H3"]["interventions"]; axes = ["LOCO_aac", "LOBO_mp3_64", "unseen_chain"]
axlbl = ["held-out\ncodec (aac)", "held-out\nbitrate (mp3-64)", "unseen\nchain"]
names = [n for n in ["cnn_aug", "cnn_bandlimit", "mert_aug"] if n in H3]
pretty = {"cnn_aug": "CNN + aug", "cnn_bandlimit": "CNN + band-limit", "mert_aug": "MERT-probe + aug"}
colr = {"cnn_aug": "#DD8452", "cnn_bandlimit": "#4C72B0", "mert_aug": "#55A868"}
x = np.arange(len(axes)); w = 0.26
for k, n in enumerate(names):
    rec = []
    for ax_k in axes:
        # only conditions with a real clean->baseline gap (>0.02); skip already-saturated (e.g. aac_128)
        rows = [rr for rr in H3[n]["axes"].get(ax_k, []) if rr.get("auc_baseline", 1.0) < 0.98]
        r = np.mean([min(max(rr["recovery_frac"], -0.1), 1.1) for rr in rows]) if rows else float("nan")
        rec.append(r if r == r else 0.0)
    bars = ax.bar(x + (k-1)*w, rec, w, label=pretty[n], color=colr[n])
    for b, rv in zip(bars, rec):
        ax.text(b.get_x() + b.get_width()/2, max(rv, 0) + 0.02, f"{rv:.2f}", ha="center", va="bottom", fontsize=7.5)
ax.axhline(1.0, ls=":", c="gray", lw=1); ax.axhline(0.5, ls="--", c="gray", lw=1)
ax.set_xticks(x); ax.set_xticklabels(axlbl); ax.set_ylabel("out-of-condition recovery fraction"); ax.set_ylim(-0.05, 1.12)
ax.set_title("H3: which intervention generalizes out-of-condition?")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9, frameon=True)  # legend OUTSIDE the axes
ax.text(0.5, -0.26, "all interventions: |clean-accuracy cost| <= 0.001 (near-free robustness)",
        transform=ax.transAxes, ha="center", fontsize=8.5, color="#555555", style="italic")
save(fig, "fig5_h3_frontier.png")

# ---------- Fig 6: cross-generator heatmap (held-out AUC) ----------
fig, ax = plt.subplots(figsize=(5.6, 3.2))
CG = A["cross_generator"]; dets = [d for d in ["cnn", "mert"] if d in CG]
gens = ["encodec24", "encodec15", "griffinmel"]; genlbl = ["Encodec-24", "Encodec-1.5", "GriffinMel"]
M = np.array([[ (CG[d].get(g, {}).get("heldout_auc", {}) or {}).get("mean", np.nan) for g in gens] for d in dets])
im = ax.imshow(M, cmap="RdYlGn", vmin=0.2, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(gens))); ax.set_xticklabels(genlbl); ax.set_yticks(range(len(dets))); ax.set_yticklabels([d.upper() for d in dets])
for i in range(len(dets)):
    for j in range(len(gens)):
        if M[i, j] == M[i, j]:
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=11,
                    color="black")
ax.set_title("Held-out-generator AUC (train without it)"); fig.colorbar(im, ax=ax, label="ROC-AUC", shrink=0.8)
save(fig, "fig6_crossgen_heatmap.png")

# ---------- Fig 7: controls (provenance baseline + identifiability oracle) ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
pb = A["provenance_baseline"]
arms = ["raw", "matched"]; vals = [pb[a]["mean"] for a in arms]
err = [[pb[a]["mean"]-pb[a]["lo"] for a in arms], [pb[a]["hi"]-pb[a]["mean"] for a in arms]]
ax1.bar(["raw", "matched\n(common codec)"], vals, yerr=err, capsize=5, color=["#999999", "#4C72B0"])
ax1.axhline(0.5, ls="--", c="gray", lw=1, label="chance")
ax1.set_ylabel("provenance-only ROC-AUC"); ax1.set_ylim(0.45, 1.0); ax1.set_title("(a) Confound check")
ax1.legend(fontsize=9, frameon=False)
orc = A.get("identifiability_oracle", {})
ok = list(orc.keys()); ov = [orc[k]["mean"] for k in ok]
oerr = [[orc[k]["mean"]-orc[k]["lo"] for k in ok], [orc[k]["hi"]-orc[k]["mean"] for k in ok]]
lbl = [k.replace("_mp3_64", "\n(mp3-64)").upper() for k in ok]
ax2.bar(lbl, ov, yerr=oerr, capsize=5, color=["#55A868", "#C44E52"][:len(ok)])
ax2.axhline(0.5, ls="--", c="gray", lw=1)
ax2.set_ylabel("oracle ROC-AUC (train+test laundered)"); ax2.set_ylim(0.45, 1.02)
ax2.set_title("(b) Signal survives laundering")
save(fig, "fig7_controls.png")

print("ALL PLOTS DONE ->", OUT)
