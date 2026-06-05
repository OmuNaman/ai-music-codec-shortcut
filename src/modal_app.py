"""
Modal app for: "Does the band survive the upload?" — frequency-band reliance, laundering, and
out-of-grid robustness of AI-music detectors.

DESIGN (matched-provenance by construction, à la Afchar ICASSP'25 — the accepted method):
  real  = FMA music clips (genre-diverse). fake = neural-codec / vocoder RECONSTRUCTIONS of the
  SAME clips (Encodec-24kHz @ bw{24,1.5} + GriffinMel vocoder). Because each fake derives from its own real source
  segment and a source TRACK (with all its real+fake clips) is assigned to ONE split, the ONLY
  systematic real/fake difference is the generation/codec artifact — provenance is matched by
  construction, so a "provenance-only" classifier is ~chance and the central confound is removed.

ACTIONS (via --config-json {"action": ...}):
  prepare   : CPU. Download FMA-small (HF, GTZAN fallback) -> 44.1kHz mono 5s segments ->
              by-source-track split -> /vol/audio/real/{split}.npy (+ ids). (smoke: tiny N.)
  generate  : GPU. Build fake reconstructions of real segments for a split & generator list
              (encodec24/encodec15/griffinmel) -> /vol/audio/fake_{gen}/{split}.npy (matched ids).
  launder   : CPU. Apply the ffmpeg laundering grid to (tag, split) -> /vol/audio/{tag}/{split}__{cond}.npy.
  embed     : GPU. Frozen embeddings (mert/clap) for (tag, split, cond) -> /vol/emb/...
  train     : GPU. Train one detector (linear/cnn/ast/mert/clap) under a train_condition, eval on
              clean + laundered + (optional) held-out generator / out-of-grid codec; band-ablation
              reliance profile; save per-condition probs (y, p) -> /vol/runs/<exp_id>/... .
  subband   : GPU/CPU. H1 sub-band linear probes (information per band, model-free of detectors).
  bandenergy: CPU. H2 signal-side per-band PSD energy removal per laundering op (model-free).
  provbase  : GPU. Provenance-only baseline (content-blind codec-signature features) on raw vs matched.

All randomness seeded. Splits are by SOURCE TRACK (no content leakage). Scalers fit on TRAIN only.
Thresholds for F1/acc selected on VAL, applied to TEST. AUC/EER are threshold-free. Per-run probs
are saved for LOCAL bootstrap CIs / paired tests / effect sizes (see analyze.py).
"""
import json
import os
import subprocess
import tempfile
import time

import modal

SLUG = "ai-music-codec-shortcut"
APP_NAME = f"research-{SLUG}"
VOL_NAME = f"research-{SLUG}"
DATA_ROOT = "/vol"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "numpy<2",
        "protobuf>=4.25.1,<5",   # pin: Modal client needs protobuf>=3.20 (.ValueType); avoid dep downgrade
        "scipy==1.13.1",
        "scikit-learn==1.5.2",
        "soundfile==0.12.1",
        "librosa==0.10.2.post1",
        "torch==2.4.1",
        "torchaudio==2.4.1",
        "transformers==4.44.2",
        "huggingface_hub==0.25.2",
        "datasets==2.21.0",
        "tqdm",
    )
    .env({"TOKENIZERS_PARALLELISM": "false", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
)

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# ------------------------------ constants ------------------------------
SR = 44100                      # working sample rate (covers Afchar's [5,16] kHz artifact band)
CLIP_SEC = 5.0
CLIP_LEN = int(SR * CLIP_SEC)
N_MELS = 128
N_FFT = 2048
HOP = 512
GENERATORS = ["encodec24", "encodec15", "griffinmel"]   # RVQ neural codec (2 bitrates) + vocoder panel
ENCODEC_BW = {"encodec24": 24.0, "encodec15": 1.5}      # Encodec target bandwidths (kbps)
# frequency bands (Hz) for H1/H2 — octave-ish; top band is Afchar's [5,16] kHz artifact region split
BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
# laundering grid (ffmpeg). name -> list of (codec, kbps) or special ops; chains are multi-step.
LAUNDER = {
    "clean": [],
    "mp3_320": [("mp3", 320)], "mp3_128": [("mp3", 128)], "mp3_96": [("mp3", 96)], "mp3_64": [("mp3", 64)],
    "aac_128": [("aac", 128)], "aac_64": [("aac", 64)],
    "opus_128": [("opus", 128)], "opus_64": [("opus", 64)],
    "rs8k": [("rs", 8000)],
    "r128": [("loudnorm", 0)],
    "master": [("master", 0)],
    "chain_upload": [("loudnorm", 0), ("mp3", 128), ("aac", 128)],
    "chain_stream": [("rs", 8000), ("mp3", 96), ("loudnorm", 0)],
    "chain_master": [("master", 0), ("opus", 64), ("mp3", 128)],
}
# out-of-grid: codecs/bitrates/chains held out of augmentation for H3 LOCO/LOBO/unseen-chain
OOG_CODEC = ["aac_128", "aac_64"]            # leave-one-codec-out: AAC unseen in aug
OOG_BITRATE = ["mp3_64"]                      # leave-one-bitrate-out: 64k unseen in aug
OOG_CHAIN = ["chain_master"]                  # unseen chain


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _seed_all(seed):
    import random
    import numpy as np
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# AUDIO IO / DSP HELPERS
# ============================================================================
def _load_audio(path, target_sr=SR):
    import librosa
    y, _ = librosa.load(path, sr=target_sr, mono=True)
    return y.astype("float32")


def _segments(y, seg_len=CLIP_LEN, max_segs=3, skip=int(0.5 * SR)):
    import numpy as np
    out = []
    start = skip
    while start + seg_len <= len(y) and len(out) < max_segs:
        seg = y[start:start + seg_len]
        if np.sqrt((seg ** 2).mean()) > 1e-4:   # skip near-silence
            out.append(seg.astype("float32"))
        start += seg_len
    return out


def _peak_norm(y):
    import numpy as np
    m = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / m * 0.97).astype("float32") if m > 1e-6 else y.astype("float32")


def _log_mel(batch, sr=SR):
    """batch: torch [B, T] float -> log-mel [B, n_mels, frames] on the batch's device."""
    import torchaudio
    import torch
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0,
    ).to(batch.device)
    m = mel(batch)
    return torch.log(m + 1e-6)


def _mel_band_bins(sr=SR):
    """Map each (lo,hi) Hz band -> set of mel-bin indices, via mel filter center freqs."""
    import numpy as np
    import librosa
    freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=0.0, fmax=sr / 2)
    bins = []
    for lo, hi in BANDS:
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        bins.append(idx.tolist())
    return bins


def _bandstop_fft(y, lo, hi, sr=SR):
    """Zero the FFT bins in [lo,hi) Hz — removes that band's information from the signal."""
    import numpy as np
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), d=1.0 / sr)
    Y[(f >= lo) & (f < hi)] = 0.0
    return np.fft.irfft(Y, n=len(y)).astype("float32")


def _band_energy(y, sr=SR):
    """Per-band relative PSD energy (Welch) -> np.array len(BANDS)."""
    import numpy as np
    from scipy.signal import welch
    f, p = welch(y, fs=sr, nperseg=min(4096, len(y)))
    tot = float(p.sum()) + 1e-12
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(float(p[m].sum()) / tot)
    return np.array(out, dtype="float64")


def _band_energy_abs(y, sr=SR):
    """Per-band ABSOLUTE PSD energy (Welch), NOT normalized -> np.array len(BANDS)."""
    import numpy as np
    from scipy.signal import welch
    f, p = welch(y, fs=sr, nperseg=min(4096, len(y)))
    return np.array([float(p[(f >= lo) & (f < hi)].sum()) for lo, hi in BANDS], dtype="float64")


def _band_distortion(yc, yl, sr=SR):
    """Per-band log-spectral DISRUPTION (Welch): mean |log P_clean - log P_laundered| over the band.
    Captures BOTH energy removal (resample) AND structural alteration / re-quantization (mp3/aac)."""
    import numpy as np
    from scipy.signal import welch
    npg = min(4096, len(yc), len(yl))
    fc, pc = welch(yc, fs=sr, nperseg=npg)
    fl, pl = welch(yl, fs=sr, nperseg=npg)
    lc = np.log(pc + 1e-12); ll = np.log(pl + 1e-12)
    d = np.abs(lc - ll)
    return np.array([float(d[(fc >= lo) & (fc < hi)].mean()) for lo, hi in BANDS], dtype="float64")


# ============================================================================
# FFMPEG LAUNDERING (one clip -> laundered clip at working SR)
# ============================================================================
def _ffmpeg_apply(y, ops, sr=SR):
    """Apply a sequence of ops to a mono float clip via ffmpeg; return mono float at `sr`."""
    import numpy as np
    import soundfile as sf
    if not ops:
        return y.astype("float32")
    with tempfile.TemporaryDirectory() as td:
        cur = os.path.join(td, "cur.wav")
        sf.write(cur, y, sr, subtype="PCM_16")
        for i, (kind, val) in enumerate(ops):
            nxt_ext = {"mp3": "mp3", "aac": "m4a", "opus": "opus"}.get(kind, "wav")
            nxt = os.path.join(td, f"s{i}.{nxt_ext}")
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", cur]
            if kind == "mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", f"{val}k", "-ar", str(sr)]
            elif kind == "aac":
                cmd += ["-c:a", "aac", "-b:a", f"{val}k", "-ar", str(sr)]
            elif kind == "opus":
                cmd += ["-c:a", "libopus", "-b:a", f"{val}k"]   # opus internally 48k
            elif kind == "rs":
                cmd += ["-ar", str(val), "-c:a", "pcm_s16le"]    # downsample (then decode resamples up)
            elif kind == "loudnorm":
                cmd += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", str(sr), "-c:a", "pcm_s16le"]
            elif kind == "master":
                cmd += ["-af", "equalizer=f=4000:t=q:w=1:g=3,alimiter=limit=0.9", "-ar", str(sr), "-c:a", "pcm_s16le"]
            cmd += [nxt]
            subprocess.run(cmd, check=True)
            cur = nxt
        out = os.path.join(td, "out.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", cur, "-ac", "1",
                        "-ar", str(sr), "-c:a", "pcm_s16le", out], check=True)
        z, _ = sf.read(out, dtype="float32")
    if z.ndim > 1:
        z = z.mean(axis=1)
    # pad/trim to CLIP_LEN
    if len(z) < CLIP_LEN:
        z = np.pad(z, (0, CLIP_LEN - len(z)))
    return z[:CLIP_LEN].astype("float32")


# ============================================================================
# METRICS
# ============================================================================
def _eval_probs(y_true, prob):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true).astype(int); prob = np.asarray(prob).astype(float)
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": float("nan"), "eer": float("nan"), "n": int(len(y_true))}
    auc = float(roc_auc_score(y_true, prob))
    # EER
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, prob)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i] + fnr[i]) / 2)
    return {"roc_auc": round(auc, 4), "eer": round(eer, 4), "n": int(len(y_true))}


def _metrics_at_threshold(y_true, prob, thr):
    import numpy as np
    y_true = np.asarray(y_true).astype(int); pred = (np.asarray(prob) >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    tnr = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (rec + tnr)
    fpr_real = fp / max(fp + tn, 1)   # false-positive rate on real (deployment-critical)
    return {"f1": round(f1, 4), "bal_acc": round(bal_acc, 4), "fpr_real": round(fpr_real, 4),
            "precision": round(prec, 4), "recall": round(rec, 4)}


def _ece(y_true, prob, n_bins=15):
    import numpy as np
    y_true = np.asarray(y_true).astype(int); prob = np.asarray(prob).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0; N = len(prob)
    for b in range(n_bins):
        m = (prob >= bins[b]) & (prob < bins[b + 1] if b < n_bins - 1 else prob <= bins[b + 1])
        if m.sum() == 0:
            continue
        conf = prob[m].mean(); acc = y_true[m].mean()
        ece += (m.sum() / N) * abs(conf - acc)
    return round(float(ece), 4)


# ============================================================================
# ACTION: prepare  (CPU) — real audio
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, cpu=8.0, memory=32768, timeout=3 * 60 * 60)
def prepare(config: dict) -> dict:
    import numpy as np
    smoke = bool(config.get("smoke", False))
    seed = int(config.get("prep_seed", 42))
    rng = np.random.RandomState(seed)
    n_tracks = int(config.get("n_tracks", 30 if smoke else 1600))
    segs_per_track = int(config.get("segs_per_track", 1 if smoke else 3))
    rec = {}

    # ---- 1. obtain a list of (track_id, local_audio_path) ----
    raw_dir = f"{DATA_ROOT}/raw"
    os.makedirs(raw_dir, exist_ok=True)
    tracks = []   # list of (track_id, path)
    source_used = None
    # Try FMA-small via HF datasets first (genre-diverse, 44.1k mp3); fall back to GTZAN.
    try:
        from datasets import load_dataset, Audio
        ds_name = config.get("hf_dataset", "benjamin-paine/free-music-archive-small")
        ds = load_dataset(ds_name, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False)) if False else ds
        import soundfile as sf
        count = 0
        for i, row in enumerate(ds):
            if count >= n_tracks:
                break
            aud = row.get("audio")
            if aud is None:
                continue
            # datasets decodes to {array, sampling_rate, path}; write to a wav for uniform handling
            arr = aud["array"]; srr = aud["sampling_rate"]
            tid = str(row.get("track_id", row.get("id", i)))
            p = os.path.join(raw_dir, f"fma_{tid}.wav")
            sf.write(p, np.asarray(arr, dtype="float32"), srr)
            tracks.append((f"fma_{tid}", p)); count += 1
        if tracks:
            source_used = ds_name
    except Exception as e:
        rec["fma_error"] = repr(e)[:200]

    if not tracks:   # fallback: GTZAN (22.05k -> upsample; SR-limited, smoke/dev only)
        try:
            from datasets import load_dataset
            import soundfile as sf
            ds = load_dataset("marsyas/gtzan", split="train")
            idx = rng.permutation(len(ds))[:n_tracks]
            for j, k in enumerate(idx):
                row = ds[int(k)]; aud = row["audio"]
                p = os.path.join(raw_dir, f"gtzan_{k}.wav")
                sf.write(p, np.asarray(aud["array"], dtype="float32"), aud["sampling_rate"])
                tracks.append((f"gtzan_{k}", p))
            source_used = "marsyas/gtzan"
        except Exception as e:
            rec["gtzan_error"] = repr(e)[:200]

    assert tracks, f"no real-audio source available: {rec}"
    rng.shuffle(tracks)
    rec["source"] = source_used; rec["n_tracks_obtained"] = len(tracks)

    # ---- 2. by-track split ----
    n = len(tracks)
    n_test = max(1, int(round(0.2 * n))); n_val = max(1, int(round(0.1 * n)))
    split_of = {}
    for k, (tid, _) in enumerate(tracks):
        split_of[tid] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")

    # ---- 3. segment + save per split ----
    buf = {"train": [], "val": [], "test": []}
    ids = {"train": [], "val": [], "test": []}
    for tid, path in tracks:
        try:
            y = _load_audio(path, SR)
        except Exception:
            continue
        segs = _segments(y, max_segs=segs_per_track)
        sp = split_of[tid]
        for si, seg in enumerate(segs):
            buf[sp].append(_peak_norm(seg)); ids[sp].append(f"{tid}#seg{si}")
    out_dir = f"{DATA_ROOT}/audio/real"
    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for sp in ["train", "val", "test"]:
        arr = np.stack(buf[sp]).astype("float32") if buf[sp] else np.zeros((0, CLIP_LEN), "float32")
        np.save(f"{out_dir}/{sp}.npy", arr)
        _write_json(f"{out_dir}/{sp}.ids.json", ids[sp])
        counts[sp] = int(arr.shape[0])
    meta = {"status": "ok", "source": source_used, "counts_real": counts,
            "n_tracks": len(tracks), "sr": SR, "clip_len": CLIP_LEN, "smoke": smoke, **rec}
    _write_json(f"{DATA_ROOT}/audio/prepare_meta.json", meta)
    vol.commit()
    print("PREPARE:", json.dumps(meta))
    return meta


# ============================================================================
# ACTION: generate (GPU) — matched-provenance fake reconstructions
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, gpu="A100", timeout=4 * 60 * 60)
def generate(config: dict) -> dict:
    import numpy as np
    import torch
    split = config["split"]
    gens = config.get("generators", GENERATORS)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    real = np.load(f"{DATA_ROOT}/audio/real/{split}.npy")
    with open(f"{DATA_ROOT}/audio/real/{split}.ids.json") as f:
        ids = json.load(f)
    out = {}
    if real.shape[0] == 0:
        return {"status": "empty", "split": split}

    for gen in gens:
        recon = np.zeros_like(real)
        if gen in ENCODEC_BW:
            from transformers import EncodecModel
            import torchaudio
            m = EncodecModel.from_pretrained("facebook/encodec_24khz").to(dev).eval()
            bw = ENCODEC_BW[gen]
            rs_d = torchaudio.transforms.Resample(SR, 24000).to(dev)
            rs_u = torchaudio.transforms.Resample(24000, SR).to(dev)
            for i in range(real.shape[0]):
                with torch.no_grad():
                    x = torch.from_numpy(real[i]).float().to(dev)[None, :]          # [1,T]
                    x24 = rs_d(x)                                                    # [1,T']
                    out_e = m(x24[None, :, :], bandwidth=bw)                         # input [b=1,ch=1,T']
                    y = rs_u(out_e.audio_values.squeeze(0)).squeeze().detach().cpu().numpy()
                recon[i] = _fit_len(y)
        elif gen == "griffinmel":
            import torchaudio
            mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS).to(dev)
            inv = torchaudio.transforms.InverseMelScale(n_stft=N_FFT // 2 + 1, n_mels=N_MELS, sample_rate=SR).to(dev)
            gl = torchaudio.transforms.GriffinLim(n_fft=N_FFT, hop_length=HOP, n_iter=32).to(dev)
            for i in range(real.shape[0]):
                with torch.no_grad():
                    x = torch.from_numpy(real[i]).float().to(dev)[None, :]
                    spec = inv(mel(x)); y = gl(spec).squeeze().detach().cpu().numpy()
                recon[i] = _fit_len(y)
        else:
            continue
        recon = np.stack([_peak_norm(r) for r in recon]).astype("float32")
        d = f"{DATA_ROOT}/audio/fake_{gen}"
        os.makedirs(d, exist_ok=True)
        np.save(f"{d}/{split}.npy", recon)
        _write_json(f"{d}/{split}.ids.json", ids)   # matched ids (same order as real)
        out[gen] = int(recon.shape[0])
        vol.commit()
        print(f"generated {gen} [{split}]: {recon.shape}")
    return {"status": "ok", "split": split, "counts": out}


def _fit_len(y):
    import numpy as np
    y = np.asarray(y, dtype="float32").squeeze()
    if y.ndim > 1:
        y = y.mean(axis=0)
    if len(y) < CLIP_LEN:
        y = np.pad(y, (0, CLIP_LEN - len(y)))
    return y[:CLIP_LEN]


# ============================================================================
# ACTION: launder (CPU)
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, cpu=8.0, memory=16384, timeout=4 * 60 * 60)
def launder(config: dict) -> dict:
    import numpy as np
    tag = config["tag"]            # "real" or "fake_encodec24" / "fake_encodec15" / "fake_griffinmel"
    split = config["split"]
    conds = config.get("conditions", list(LAUNDER.keys()))
    src = f"{DATA_ROOT}/audio/{tag}/{split}.npy"
    if not os.path.exists(src):
        return {"status": "missing", "tag": tag, "split": split}
    arr = np.load(src)
    out = {}
    force = bool(config.get("force", False))
    for cond in conds:
        if cond == "clean":
            continue
        out_path = f"{DATA_ROOT}/audio/{tag}/{split}__{cond}.npy"
        if os.path.exists(out_path) and not force:   # idempotent: skip already-laundered conds
            out[cond] = "exists"
            continue
        ops = LAUNDER[cond]
        z = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            try:
                z[i] = _ffmpeg_apply(arr[i], ops)
            except Exception:
                z[i] = arr[i]
        np.save(out_path, z.astype("float32"))
        out[cond] = int(z.shape[0])
        vol.commit()    # crash-safety: commit each cond as it completes (survives a dropped connection)
    vol.commit()
    print(f"laundered {tag}[{split}] -> {list(out.keys())}")
    return {"status": "ok", "tag": tag, "split": split, "conds": out}


# ============================================================================
# DATA ASSEMBLY (shared by train / subband / provbase)
# ============================================================================
def _load_split_audio(split, cond, generators, exclude_gen=None, only_gen=None):
    """Return X [N,T] audio, y [N] (0 real / 1 fake), g [N] generator-name."""
    import numpy as np
    real_p = f"{DATA_ROOT}/audio/real/{split}{'' if cond=='clean' else '__'+cond}.npy"
    assert os.path.exists(real_p), f"missing real audio: {real_p} (run prepare/launder for this split+cond)"
    Xr = np.load(real_p)
    Xs = [Xr]; ys = [np.zeros(len(Xr), int)]; gs = [["real"] * len(Xr)]
    for gen in generators:
        if exclude_gen and gen == exclude_gen:
            continue
        if only_gen and gen != only_gen:
            continue
        p = f"{DATA_ROOT}/audio/fake_{gen}/{split}{'' if cond=='clean' else '__'+cond}.npy"
        if not os.path.exists(p):
            continue
        Xf = np.load(p)
        Xs.append(Xf); ys.append(np.ones(len(Xf), int)); gs.append([gen] * len(Xf))
    import numpy as np
    X = np.concatenate(Xs, 0); y = np.concatenate(ys, 0)
    g = sum(gs, [])
    return X.astype("float32"), y.astype(int), g


# ============================================================================
# FEATURE EXTRACTORS
# ============================================================================
def _mel_features_linear(X, device):
    """Per-band log-mel summary stats -> [N, F] for the linear probe (spectral, ~few-hundred dim)."""
    import torch
    import numpy as np
    bins = [bi for bi in _mel_band_bins() if len(bi) > 0]
    feats = []
    bs = 256
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).float().to(device)
        lm = _log_mel(xb)                         # [b, mels, frames]
        f_mean = lm.mean(-1)                       # [b, mels]
        f_std = lm.std(-1)                         # [b, mels]
        per = []
        for bi in bins:
            idx = torch.tensor(bi, device=device, dtype=torch.long)
            sub = f_mean[:, idx]                   # [b, len(bi)]
            per.append(torch.stack([sub.mean(1), sub.std(1)], dim=1))  # [b, 2]
        agg = torch.cat([f_mean, f_std] + per, dim=1)
        feats.append(agg.detach().cpu().numpy())
    return np.concatenate(feats, 0)


def _embed_frozen(X, kind, device):
    """Frozen MERT / CLAP embeddings -> [N, D]."""
    import torch
    import torchaudio
    import numpy as np
    out = []
    if kind == "mert":
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        m = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).to(device).eval()
        fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
        rs = torchaudio.transforms.Resample(SR, 24000).to(device)
        bs = 16
        for i in range(0, len(X), bs):
            with torch.no_grad():
                xb = rs(torch.from_numpy(X[i:i + bs]).float().to(device))  # [b, T@24k]
                # per-sample zero-mean/unit-var normalization (MERT feature-extractor contract)
                xb = (xb - xb.mean(dim=1, keepdim=True)) / (xb.std(dim=1, keepdim=True) + 1e-6)
                h = m(xb, output_hidden_states=True).hidden_states
                emb = torch.stack(h, 0).mean(0).mean(1)   # mean over layers + time
            out.append(emb.detach().cpu().numpy())
    elif kind == "clap":
        from transformers import ClapModel, ClapProcessor
        m = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device).eval()
        proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        import librosa
        bs = 16
        for i in range(0, len(X), bs):
            wavs = [librosa.resample(X[j], orig_sr=SR, target_sr=48000) for j in range(i, min(i + bs, len(X)))]
            with torch.no_grad():
                inp = proc(audios=wavs, sampling_rate=48000, return_tensors="pt").to(device)
                emb = m.get_audio_features(**inp)
            out.append(emb.detach().cpu().numpy())
    return np.concatenate(out, 0).astype("float32")


# ============================================================================
# ACTION: train (GPU) — one detector, one train_condition, eval many conditions
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, gpu="A100", timeout=4 * 60 * 60)
def train(config: dict) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    exp_id = config["exp_id"]; seed = int(config.get("seed", 0)); _seed_all(seed)
    detector = config.get("detector", "cnn")
    train_cond = config.get("train_condition", "clean")    # clean | aug | bandlimit
    assert train_cond in ("clean", "aug", "bandlimit"), f"unknown train_condition {train_cond}"
    # NOTE: the H3 "content-SSL" intervention is expressed as detector in {mert, clap} (a content
    # representation), NOT a train_condition; compare it against artifact detectors (linear/cnn) under
    # aug/bandlimit. The identifiability oracle is config['oracle_condition'] (see below).
    gens = config.get("generators", GENERATORS)
    exclude_gen = config.get("heldout_generator")           # cross-gen LOGO
    band_analysis = bool(config.get("band_analysis", False))
    smoke = bool(config.get("smoke", False))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = f"{DATA_ROOT}/runs/{exp_id}"; os.makedirs(run_dir, exist_ok=True)
    epochs = 1 if smoke else int(config.get("epochs", 30))
    # eval conditions
    eval_conds = config.get("eval_conditions", list(LAUNDER.keys()))
    # augmentation conditions (TRAIN ONLY; out-of-grid held out)
    aug_conds = config.get("aug_conditions",
                           [c for c in ["mp3_320", "mp3_128", "mp3_96", "opus_128", "rs8k", "r128"]])
    bandlimit_hz = int(config.get("bandlimit_hz", 8000))

    t0 = time.time()

    # ---------- assemble TRAIN / VAL / TEST ----------
    def get(split, cond, eg=None, og=None):
        return _load_split_audio(split, cond, gens, exclude_gen=eg, only_gen=og)

    Xtr, ytr, gtr = get("train", "clean", eg=exclude_gen)
    Xva, yva, gva = get("val", "clean", eg=exclude_gen)
    # apply train-time intervention to audio
    if train_cond == "aug":
        # in-place laundering augmentation on a capped random subset (in-grid conds only);
        # replacing (not doubling) keeps it fast and yields a ~45% laundered training mix.
        rng = np.random.RandomState(seed)
        n_aug = min(int(config.get("aug_max_n", 6000)), len(Xtr))
        sel = rng.permutation(len(Xtr))[:n_aug]
        Xtr = Xtr.copy()
        for i in sel:
            c = aug_conds[rng.randint(len(aug_conds))]
            try:
                Xtr[i] = _ffmpeg_apply(Xtr[i], LAUNDER[c])
            except Exception:
                pass
        # ytr unchanged (a laundered real is still real; a laundered fake still fake)
    if train_cond == "bandlimit":
        Xtr = np.stack([_bandstop_fft(x, bandlimit_hz, SR / 2) for x in Xtr]).astype("float32")
        Xva = np.stack([_bandstop_fft(x, bandlimit_hz, SR / 2) for x in Xva]).astype("float32")
    # Independent identifiability ORACLE: train+val (and eval) all on the SAME laundered condition.
    # If this oracle separates classes post-laundering, the discriminative signal SURVIVES laundering,
    # so a deployed (clean-trained) detector's failure is a generalization failure, not signal loss.
    oracle_cond = config.get("oracle_condition")
    if oracle_cond:
        # cap on-the-fly laundering to a subset (a control detector needs only a few k clips)
        mxo = int(config.get("oracle_max_n", 2500))
        rso = np.random.RandomState(seed)
        if len(Xtr) > mxo:
            i = rso.permutation(len(Xtr))[:mxo]; Xtr, ytr = Xtr[i], ytr[i]
        Xtr = np.stack([_ffmpeg_apply(x, LAUNDER[oracle_cond]) for x in Xtr]).astype("float32")
        Xva = np.stack([_ffmpeg_apply(x, LAUNDER[oracle_cond]) for x in Xva]).astype("float32")
        eval_conds = [oracle_cond]   # test is pre-laundered to this cond by the `launder` action

    def featize(X):
        if detector in ("linear",):
            return _mel_features_linear(X, dev)
        if detector in ("mert", "clap"):
            return _embed_frozen(X, detector, dev)
        return None  # cnn / ast use raw mel inside the torch model

    # ===== sklearn linear / frozen-embedding probes =====
    if detector in ("linear", "mert", "clap"):
        Ftr = featize(Xtr); Fva = featize(Xva)
        sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(max_iter=2000, C=float(config.get("C", 1.0)), random_state=seed)
        clf.fit(sc.transform(Ftr), ytr)
        # threshold from val
        pva = clf.predict_proba(sc.transform(Fva))[:, 1]
        thr = _best_threshold(yva, pva)

        def eval_cond(cond, eg=None, og=None, bandstop=None):
            X, y, g = get("test", cond, eg=eg, og=og)
            if train_cond == "bandlimit":   # match train-time band-limit at eval (consistent deployment)
                X = np.stack([_bandstop_fft(x, bandlimit_hz, SR / 2) for x in X]).astype("float32")
            if bandstop is not None:
                X = np.stack([_bandstop_fft(x, bandstop[0], bandstop[1]) for x in X]).astype("float32")
            p = clf.predict_proba(sc.transform(featize(X)))[:, 1]
            return y, p, g
        result = _run_evals(exp_id, detector, train_cond, eval_conds, eval_cond, thr,
                            exclude_gen, band_analysis, run_dir, config)
        result.update({"seed": seed, "n_train": int(len(ytr)), "train_time_sec": round(time.time() - t0, 1),
                       "n_params": int(sum(c.size for c in [clf.coef_, clf.intercept_]))})
        _write_json(f"{run_dir}/metrics.json", result); vol.commit()
        print("RESULT:", json.dumps({k: result[k] for k in ("exp_id", "detector", "clean_auc") if k in result}))
        return result

    # ===== torch models: CNN (from scratch) or AST (fine-tune) =====
    model = _build_torch_detector(detector, dev, config)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.get("lr", 1e-4 if detector == "cnn" else 1e-5)),
                            weight_decay=1e-4)
    # class weights (real:fake imbalance)
    npos = float((ytr == 1).sum()); nneg = float((ytr == 0).sum())
    pos_w = torch.tensor([nneg / max(npos, 1.0)], device=dev)

    def mel_in(Xb):
        xb = torch.from_numpy(Xb).float().to(dev)
        lm = _log_mel(xb)                      # [b, mels, frames]
        return lm.unsqueeze(1) if detector == "cnn" else lm

    bs = int(config.get("batch_size", 32))
    n = len(Xtr); idx = np.arange(n)
    best_val = -1; best_state = None
    for ep in range(epochs):
        model.train(); rng = np.random.RandomState(seed + ep); rng.shuffle(idx)
        for i in range(0, n, bs):
            bidx = idx[i:i + bs]
            xb = mel_in(Xtr[bidx]); yb = torch.from_numpy(ytr[bidx]).float().to(dev)
            logit = model(xb).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        # val AUC
        pva = _torch_predict(model, Xva, mel_in, bs)
        from sklearn.metrics import roc_auc_score
        va = roc_auc_score(yva, pva) if len(np.unique(yva)) > 1 else 0.0
        if va > best_val:
            best_val = va; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        _write_json(f"{run_dir}/progress.json", {"exp_id": exp_id, "epoch": ep + 1, "total": epochs,
                                                 "val_auc": round(float(va), 4), "done": False})
        vol.commit()
    if best_state:
        model.load_state_dict(best_state)
    thr = _best_threshold(yva, _torch_predict(model, Xva, mel_in, bs))

    def eval_cond(cond, eg=None, og=None, bandstop=None):
        X, y, g = get("test", cond, eg=eg, og=og)
        if train_cond == "bandlimit":       # match train-time band-limit at eval
            X = np.stack([_bandstop_fft(x, bandlimit_hz, SR / 2) for x in X]).astype("float32")
        if bandstop is not None:
            X = np.stack([_bandstop_fft(x, bandstop[0], bandstop[1]) for x in X]).astype("float32")
        p = _torch_predict(model, X, mel_in, bs)
        return y, p, g

    result = _run_evals(exp_id, detector, train_cond, eval_conds, eval_cond, thr,
                        exclude_gen, band_analysis, run_dir, config)
    result.update({"seed": seed, "n_train": int(n), "best_val_auc": round(float(best_val), 4),
                   "train_time_sec": round(time.time() - t0, 1),
                   "n_params": int(sum(p.numel() for p in model.parameters()))})
    _write_json(f"{run_dir}/metrics.json", result)
    _write_json(f"{run_dir}/progress.json", {"exp_id": exp_id, "done": True, "clean_auc": result.get("clean_auc")})
    vol.commit()
    print("RESULT:", json.dumps({k: result[k] for k in ("exp_id", "detector", "clean_auc") if k in result}))
    return result


def _best_threshold(y, p):
    import numpy as np
    ths = np.linspace(0.05, 0.95, 19); best = 0.5; bestf = -1
    for t in ths:
        pred = (p >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > bestf:
            bestf = f1; best = float(t)
    return best


def _torch_predict(model, X, mel_in, bs):
    import numpy as np
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(mel_in(X[i:i + bs])).squeeze(-1)).detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _build_torch_detector(detector, dev, config):
    import torch.nn as nn
    if detector == "cnn":
        class CNN(nn.Module):
            def __init__(self):
                super().__init__()
                chs = [1, 16, 32, 64, 128, 256, 512]
                layers = []
                for a, b in zip(chs[:-1], chs[1:]):
                    layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
                self.body = nn.Sequential(*layers)
                self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1))

            def forward(self, x):
                return self.head(self.body(x))
        return CNN().to(dev)
    if detector == "ast":
        from transformers import ASTModel
        class ASTDet(nn.Module):
            def __init__(self):
                super().__init__()
                self.ast = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
                self.head = nn.Linear(self.ast.config.hidden_size, 1)

            def forward(self, lm):
                import torch.nn.functional as F
                # lm: [b, mels, frames]; AST input_values is [b, time=1024, freq=128].
                # transpose -> [b, frames, mels] BEFORE resizing so time->1024, freq->128.
                x = F.interpolate(lm.transpose(1, 2).unsqueeze(1), size=(1024, 128),
                                  mode="bilinear", align_corners=False).squeeze(1)
                x = (x - (-4.2677393)) / (4.5689974 * 2)   # AudioSet AST input normalization
                o = self.ast(input_values=x).pooler_output
                return self.head(o)
        return ASTDet().to(dev)
    raise ValueError(detector)


def _run_evals(exp_id, detector, train_cond, eval_conds, eval_cond, thr,
               exclude_gen, band_analysis, run_dir, config):
    """Evaluate clean+laundered (+cross-gen if heldout +band ablations); persist probs; return summary."""
    import numpy as np
    summ = {"exp_id": exp_id, "detector": detector, "train_condition": train_cond, "threshold": round(thr, 3)}
    per_cond = {}
    probs_store = {}
    for cond in eval_conds:
        # for cross-generator (LOGO) runs, exclude the held-out gen from the "seen" per-condition metric
        try:
            y, p, g = eval_cond(cond, eg=exclude_gen) if exclude_gen else eval_cond(cond)
        except Exception as e:   # missing laundered file for this cond -> skip, don't crash the run
            per_cond[cond] = {"skipped": str(e)[:120]}
            continue
        y = np.asarray(y); p = np.asarray(p); g_arr = np.array(g)
        m = _eval_probs(y, p); m.update(_metrics_at_threshold(y, p, thr)); m["ece"] = _ece(y, p)
        # per-generator breakdown: each fake generator vs real
        pg = {}
        for gen in sorted(set(g)):
            if gen == "real":
                continue
            mask = (g_arr == gen) | (g_arr == "real")
            if mask.sum() > 0 and len(np.unique(y[mask])) > 1:
                mm = _eval_probs(y[mask], p[mask]); mm.update(_metrics_at_threshold(y[mask], p[mask], thr))
                pg[gen] = mm
        m["per_generator"] = pg
        per_cond[cond] = m
        probs_store[f"{cond}__y"] = y.astype(np.int8); probs_store[f"{cond}__p"] = p.astype(np.float32)
        probs_store[f"{cond}__g"] = g_arr.astype("U24")
    summ["per_condition"] = per_cond
    summ["clean_auc"] = per_cond.get("clean", {}).get("roc_auc")
    # cross-generator (held-out generator evaluated alone, clean)
    if exclude_gen:
        y, p, g = eval_cond("clean", og=exclude_gen)
        m = _eval_probs(y, p); m.update(_metrics_at_threshold(y, p, thr))
        summ["heldout_generator"] = exclude_gen; summ["heldout_gen_metrics"] = m
        probs_store["heldout__y"] = y.astype(np.int8); probs_store["heldout__p"] = p.astype(np.float32)
    # H1 band-ablation reliance profile (clean test, band-stop each band) + specificity pairing
    if band_analysis:
        base = per_cond.get("clean", {}).get("roc_auc", float("nan"))
        prof = {}
        for (lo, hi) in BANDS:
            y, p, g = eval_cond("clean", bandstop=(lo, hi))
            prof[f"{lo}-{hi}"] = {"auc_ablated": _eval_probs(y, p)["roc_auc"]}
        summ["clean_auc_for_ablation"] = base
        summ["band_ablation"] = {k: {"auc_ablated": v["auc_ablated"],
                                     "delta_auc": (round(base - v["auc_ablated"], 4)
                                                   if (base == base and v["auc_ablated"] == v["auc_ablated"]) else None)}
                                 for k, v in prof.items()}
    np.savez_compressed(f"{run_dir}/probs.npz", **probs_store)
    return summ


# ============================================================================
# ACTION: subband (GPU) — H1 sub-band linear probes (information per band)
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, gpu="A100", timeout=2 * 60 * 60)
def subband(config: dict) -> dict:
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    seed = int(config.get("seed", 0)); _seed_all(seed)
    gens = config.get("generators", GENERATORS)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    exp_id = config["exp_id"]; run_dir = f"{DATA_ROOT}/runs/{exp_id}"; os.makedirs(run_dir, exist_ok=True)
    Xtr, ytr, _ = _load_split_audio("train", "clean", gens)
    Xte, yte, _ = _load_split_audio("test", "clean", gens)

    def band_feats(X, band):
        lo, hi = band
        Xb = np.stack([_keep_band_fft(x, lo, hi) for x in X]).astype("float32")
        return _mel_features_linear(Xb, dev)
    res = {}
    for band in BANDS:
        Ftr = band_feats(Xtr, band); Fte = band_feats(Xte, band)
        sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(Ftr), ytr)
        p = clf.predict_proba(sc.transform(Fte))[:, 1]
        res[f"{band[0]}-{band[1]}"] = _eval_probs(yte, p)["roc_auc"]
    out = {"exp_id": exp_id, "seed": seed, "subband_probe_auc": res}
    _write_json(f"{run_dir}/subband.json", out); vol.commit()
    print("SUBBAND:", json.dumps(out))
    return out


def _keep_band_fft(y, lo, hi, sr=SR):
    import numpy as np
    Y = np.fft.rfft(y); f = np.fft.rfftfreq(len(y), d=1.0 / sr)
    Y[~((f >= lo) & (f < hi))] = 0.0
    return np.fft.irfft(Y, n=len(y)).astype("float32")


# ============================================================================
# ACTION: bandenergy (CPU) — H2 signal-side per-band energy removal per op
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, cpu=8.0, memory=16384, timeout=2 * 60 * 60)
def bandenergy(config: dict) -> dict:
    import numpy as np
    split = config.get("split", "test")
    conds = config.get("conditions", [c for c in LAUNDER if c != "clean"])
    tags = config.get("tags", ["real"] + [f"fake_{g}" for g in GENERATORS])
    out = {}
    out_dist = {}
    for cond in conds:
        ratios = []   # per-clip per-band FRACTION of that band's energy removed by the op
        dists = []    # per-clip per-band log-spectral DISRUPTION (the H2 signal)
        for tag in tags:
            cp = f"{DATA_ROOT}/audio/{tag}/{split}.npy"
            lp = f"{DATA_ROOT}/audio/{tag}/{split}__{cond}.npy"
            if not (os.path.exists(cp) and os.path.exists(lp)):
                continue
            C = np.load(cp); L = np.load(lp)
            for i in range(min(len(C), len(L))):
                ec = _band_energy_abs(C[i]); el = _band_energy_abs(L[i])
                ratios.append((ec - el) / (ec + 1e-12))   # 1.0 = band fully removed, 0 = untouched
                dists.append(_band_distortion(C[i], L[i]))
        if ratios:
            arr = np.clip(np.stack(ratios), -1.0, 1.0)
            da = np.stack(dists)
            out[cond] = {f"{BANDS[b][0]}-{BANDS[b][1]}": round(float(arr[:, b].mean()), 5)
                         for b in range(len(BANDS))}
            out_dist[cond] = {f"{BANDS[b][0]}-{BANDS[b][1]}": round(float(da[:, b].mean()), 5)
                              for b in range(len(BANDS))}
    _write_json(f"{DATA_ROOT}/runs/bandenergy_{split}.json",
                {"split": split, "band_energy_removed": out, "band_distortion": out_dist})
    vol.commit()
    print("BANDENERGY:", json.dumps({"conds": list(out.keys())}))
    return {"status": "ok", "band_energy_removed": out, "band_distortion": out_dist}


# ============================================================================
# ACTION: provbase (GPU) — provenance-only baseline (content-blind codec signature)
# ============================================================================
@app.function(image=image, volumes={DATA_ROOT: vol}, gpu="A100", timeout=2 * 60 * 60)
def provbase(config: dict) -> dict:
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    seed = int(config.get("seed", 0)); _seed_all(seed)
    gens = config.get("generators", GENERATORS)
    matched = bool(config.get("matched", False))
    common = config.get("common_codec", "opus_64")   # matched arm: both classes thru a common codec
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    exp_id = config["exp_id"]; run_dir = f"{DATA_ROOT}/runs/{exp_id}"; os.makedirs(run_dir, exist_ok=True)

    def prov_feats(X):
        """Content-blind codec-signature features: high-freq rolloff cutoff, spectral flatness in
        top band, energy ratio above 14kHz, and quantization-ish kurtosis of MDCT-like bins."""
        import numpy as np
        from scipy.signal import welch
        from scipy.stats import kurtosis
        feats = []
        for x in X:
            f, p = welch(x, fs=SR, nperseg=2048); p = p / (p.sum() + 1e-12)
            cum = np.cumsum(p); cutoff = f[np.searchsorted(cum, 0.99)]      # 99% energy rolloff
            top = (f >= 14000); hi_ratio = float(p[top].sum())
            band = (f >= 8000) & (f < 16000)
            flat = float(np.exp(np.mean(np.log(p[band] + 1e-12))) / (p[band].mean() + 1e-12))
            feats.append([cutoff, hi_ratio, flat, float(kurtosis(x))])
        return np.array(feats, dtype="float32")

    Xtr, ytr, _ = _load_split_audio("train", "clean", gens)
    Xte, yte, _ = _load_split_audio("test", "clean", gens)
    # subsample (the provenance sanity-check needs only a few hundred clips; avoids laundering 13k)
    mx = int(config.get("max_n", 1200))
    rs0 = np.random.RandomState(seed)
    if len(Xtr) > mx:
        i = rs0.permutation(len(Xtr))[:mx]; Xtr, ytr = Xtr[i], ytr[i]
    if len(Xte) > mx:
        i = rs0.permutation(len(Xte))[:mx]; Xte, yte = Xte[i], yte[i]
    if matched:
        # re-encode BOTH classes through a common codec ON THE FLY -> any differential transcode
        # provenance is leveled; a content-blind provenance classifier should fall to ~chance.
        ops = LAUNDER[common]
        Xtr = np.stack([_ffmpeg_apply(x, ops) for x in Xtr]).astype("float32")
        Xte = np.stack([_ffmpeg_apply(x, ops) for x in Xte]).astype("float32")
    sc = StandardScaler().fit(prov_feats(Xtr))
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(prov_feats(Xtr)), ytr)
    p = clf.predict_proba(sc.transform(prov_feats(Xte)))[:, 1]
    m = _eval_probs(yte, p)
    out = {"exp_id": exp_id, "matched": matched, "common_codec": (common if matched else None),
           "metrics": m, "seed": seed}
    np.savez_compressed(f"{run_dir}/probs.npz", y=yte.astype(np.int8), p=p.astype(np.float32))
    _write_json(f"{run_dir}/metrics.json", out); vol.commit()
    print("PROVBASE:", json.dumps(out))
    return out


# ============================================================================
# local entrypoint
# ============================================================================
@app.local_entrypoint()
def main(config_json: str = "{}"):
    if config_json.startswith("@"):
        with open(config_json[1:]) as f:
            config_json = f.read()
    cfg = json.loads(config_json)
    action = cfg.get("action", "train")
    dispatch = {
        "prepare": prepare, "generate": generate, "launder": launder,
        "train": train, "subband": subband, "bandenergy": bandenergy, "provbase": provbase,
    }
    if action == "batch":          # cfg["cells"] = list of train configs -> parallel via .map
        res = list(train.map(cfg["cells"]))
    elif action in dispatch:
        res = dispatch[action].remote(cfg)
    else:
        raise SystemExit(f"unknown action {action}")
    print("RESULT_JSON:" + json.dumps(res))
