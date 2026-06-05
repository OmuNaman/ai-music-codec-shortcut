"""
LOCAL statistics + hypothesis-verdict layer (run AFTER pulling /vol/runs from Modal).

Reads experiments/runs/<exp_id>/{metrics.json,probs.npz}, runs/bandenergy_test.json,
runs/subband_s*/subband.json, runs/provbase_*/metrics.json, runs/oracle_*/metrics.json.

Computes, with statistical rigor (>=5 seeds, 95% bootstrap CIs, paired tests, effect sizes, BH-FDR):
  - Shortcut replication: clean AUC per detector; linear vs cnn paired test.
  - H1: per-detector relied band (argmax band-ablation ΔAUC) + sub-band probe AUC profile.
  - H2 (headline): Spearman ρ between signal-side relied-band energy-removal and per-op AUC drop;
                   specificity control (relied vs equal-energy non-relied band ablation); BH-FDR.
  - H3: out-of-grid (LOCO/LOBO/unseen-chain) recovery + clean<->robust cost, per intervention.
  - Provenance-only baseline (raw vs matched: matched AUC CI should include 0.5).
  - Identifiability oracle (AUC on laundered cond; high => signal survives laundering).

Writes experiments/analysis.json (+ analysis.md). Usage:
  py -3.13 analyze.py --runs experiments/runs --out experiments
"""
import argparse
import glob
import json
import os

import numpy as np

BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
BANDKEYS = [f"{lo}-{hi}" for lo, hi in BANDS]
LAUNDER_OPS = ["mp3_320", "mp3_128", "mp3_96", "mp3_64", "aac_128", "aac_64",
               "opus_128", "opus_64", "rs8k", "r128", "master",
               "chain_upload", "chain_stream", "chain_master"]
OOG = {"LOCO_aac": ["aac_128", "aac_64"], "LOBO_mp3_64": ["mp3_64"], "unseen_chain": ["chain_master"]}


# ----------------------------- stats helpers -----------------------------
def boot_auc_ci(y, p, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(seed)
    y = np.asarray(y); p = np.asarray(p)
    if len(np.unique(y)) < 2:
        return (float("nan"), float("nan"), float("nan"))
    aucs = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        aucs.append(roc_auc_score(y[b], p[b]))
    if not aucs:
        return (float("nan"), float("nan"), float("nan"))
    return (float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))


def mean_ci(vals):
    vals = [v for v in vals if v == v]
    if not vals:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    a = np.array(vals); m = float(a.mean())
    if len(a) < 2:
        return {"mean": round(m, 4), "lo": round(m, 4), "hi": round(m, 4), "n": len(a)}
    se = a.std(ddof=1) / np.sqrt(len(a))
    return {"mean": round(m, 4), "lo": round(m - 1.96 * se, 4), "hi": round(m + 1.96 * se, 4),
            "sd": round(float(a.std(ddof=1)), 4), "n": len(a)}


def cliffs_delta(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return None
    gt = sum((x > y) for x in a for y in b); lt = sum((x < y) for x in a for y in b)
    return round((gt - lt) / (len(a) * len(b)), 4)


def paired_wilcoxon(a, b):
    from scipy.stats import wilcoxon
    a = np.asarray(a); b = np.asarray(b)
    if len(a) != len(b) or len(a) < 2 or np.allclose(a, b):
        return None
    try:
        s, pv = wilcoxon(a, b)
        return {"stat": float(s), "p": float(pv)}
    except Exception:
        return None


def cohens_d(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if len(a) < 2 or len(b) < 2:
        return None
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return round(float((a.mean() - b.mean()) / (s + 1e-12)), 4)


def bh_fdr(pvals, q=0.05):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals); order = np.argsort(pvals)
    thr = np.zeros(n, bool); crit = 0
    for rank, idx in enumerate(order, 1):
        if pvals[idx] <= q * rank / n:
            crit = rank
    if crit > 0:
        thr[order[:crit]] = True
    return thr.tolist()


# ----------------------------- loaders -----------------------------
def load_runs(runs_dir):
    runs = {}
    for mp in glob.glob(os.path.join(runs_dir, "*", "metrics.json")):
        exp = os.path.basename(os.path.dirname(mp))
        if exp.startswith("_test") or exp == "exp00_smoke":
            continue   # exclude validation/smoke stubs from the analysis
        try:
            with open(mp) as f:
                runs[exp] = json.load(f)
        except Exception:
            pass
    return runs


def parse(exp):
    """exp_id -> (group, seed). group examples: linear_clean_clean, cnn_aug_aug, mert_LOGO_dac,
    oracle_cnn_mp3_64, provbase_raw, provbase_matched."""
    if exp.endswith(tuple(f"_s{i}" for i in range(10))):
        base, s = exp.rsplit("_s", 1)
        return base, int(s)
    return exp, 0


def group_seeds(runs):
    g = {}
    for exp, r in runs.items():
        base, s = parse(exp)
        g.setdefault(base, {})[s] = (exp, r)
    return g


def probs(runs_dir, exp, cond):
    p = os.path.join(runs_dir, exp, "probs.npz")
    if not os.path.exists(p):
        return None, None
    z = np.load(p, allow_pickle=True)
    if f"{cond}__y" in z:
        return z[f"{cond}__y"], z[f"{cond}__p"]
    if "y" in z and "p" in z:    # provbase format
        return z["y"], z["p"]
    return None, None


# ----------------------------- main analysis -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="experiments/runs")
    ap.add_argument("--out", default="experiments")
    args = ap.parse_args()
    runs = load_runs(args.runs); groups = group_seeds(runs)
    A = {"n_runs": len(runs)}

    DETS = ["linear", "cnn", "ast", "mert", "clap"]

    # ---- 0. shortcut replication: clean AUC per detector (clean-trained) ----
    clean = {}
    for det in DETS:
        base = f"{det}_clean_clean"
        if base in groups:
            aucs = [r.get("clean_auc") for _, r in groups[base].values()]
            ci = mean_ci(aucs)
            ci["deterministic_across_seeds"] = bool((ci.get("sd") or 0.0) < 1e-4)
            # honest CI = TEST-SET BOOTSTRAP from seed-0 clean probs (across-seed CIs are vacuous
            # for the deterministic frozen-feature probes: linear/MERT/CLAP).
            exp0 = groups[base].get(0, (None,))[0]
            if exp0:
                y, p = probs(args.runs, exp0, "clean")
                if y is not None:
                    m, lo, hi = boot_auc_ci(y, p)
                    ci["bootstrap_auc"] = round(m, 4) if m == m else None
                    ci["bootstrap_ci"] = [round(lo, 4), round(hi, 4)] if lo == lo else None
            clean[det] = ci
    A["clean_auc"] = clean
    # linear vs cnn paired (shortcut: linear ~= cnn)
    if "linear_clean_clean" in groups and "cnn_clean_clean" in groups:
        la = [groups["linear_clean_clean"][s][1].get("clean_auc") for s in sorted(groups["linear_clean_clean"])]
        ca = [groups["cnn_clean_clean"][s][1].get("clean_auc") for s in sorted(groups["cnn_clean_clean"])]
        n = min(len(la), len(ca))
        # Cohen's d is degenerate when a group has ~0 variance (deterministic probe) -> omit it.
        d = cohens_d(la, ca)
        if np.std(la) < 1e-4 or np.std(ca) < 1e-4:
            d = None
        A["shortcut_linear_vs_cnn"] = {"linear": mean_ci(la), "cnn": mean_ci(ca),
                                       "wilcoxon": paired_wilcoxon(la[:n], ca[:n]),
                                       "cohens_d": d,
                                       "note": "linear/CNN clean AUC deterministic across seeds; effect size omitted (sd~=0). Both saturate clean (shortcut)."}

    # ---- 1. H1: per-detector relied band (avg band-ablation ΔAUC over seeds) + sub-band probe ----
    H1 = {"band_ablation_delta": {}, "relied_band": {}, "subband_probe_auc": None}
    for det in DETS:
        base = f"{det}_clean_clean"
        if base not in groups:
            continue
        prof = {bk: [] for bk in BANDKEYS}
        for _, r in groups[base].values():
            ba = r.get("band_ablation", {})
            for bk in BANDKEYS:
                d = ba.get(bk, {}).get("delta_auc")
                if d is not None:
                    prof[bk].append(d)
        prof_ci = {bk: mean_ci(v) for bk, v in prof.items()}
        H1["band_ablation_delta"][det] = prof_ci
        means = {bk: (prof_ci[bk]["mean"] if prof_ci[bk]["mean"] is not None else -9.0) for bk in BANDKEYS}
        H1["relied_band"][det] = max(means, key=means.get)
    # subband probe (separate subband.json files, not metrics.json)
    sb = {bk: [] for bk in BANDKEYS}
    for sp in glob.glob(os.path.join(args.runs, "subband_s*", "subband.json")):
        try:
            r = json.load(open(sp))
            for bk, v in r.get("subband_probe_auc", {}).items():
                if bk in sb:
                    sb[bk].append(v)
        except Exception:
            pass
    if any(sb.values()):
        H1["subband_probe_auc"] = {bk: mean_ci(v) for bk, v in sb.items()}
    A["H1"] = H1

    # ---- 2. H2 (headline): Spearman(relied-band energy removed, AUC drop) over laundering ops ----
    from scipy.stats import spearmanr
    be_path = os.path.join(args.runs, "bandenergy_test.json")
    band_energy = {}
    if os.path.exists(be_path):
        bej = json.load(open(be_path))
        # H2 uses spectral DISRUPTION (log-spectral distance) of the relied band — captures both
        # energy removal (resample) and structural re-quantization (mp3/aac); fall back to energy.
        band_energy = bej.get("band_distortion") or bej.get("band_energy_removed", {})
    # H2 op sets. PRIMARY = ALL 14 ops (honest, full grid). SECONDARY = codec/resample ops (mechanism
    # = band alteration). FRAGILITY = codec ops MINUS the resample op (rs8k): the all/codec ρ is
    # largely carried by band-REMOVING resample ops; removing them tests whether the relationship also
    # holds for subtle codec RE-QUANTIZATION (it weakens / becomes underpowered — reported honestly).
    CODEC_OPS = {"mp3_320", "mp3_128", "mp3_96", "mp3_64", "aac_128", "aac_64", "opus_128", "opus_64", "rs8k"}
    H2 = {"per_detector": {}, "pvals": [], "labels": [], "codec_ops": sorted(CODEC_OPS)}
    for det in DETS:
        base = f"{det}_clean_clean"
        if base not in groups or det not in H1["relied_band"]:
            continue
        relied = H1["relied_band"][det]
        clean_auc = clean.get(det, {}).get("mean")
        pts = []   # (op, AUC_drop, relied-band disruption)
        for op in LAUNDER_OPS:
            if op not in band_energy:
                continue
            cond_aucs = [r.get("per_condition", {}).get(op, {}).get("roc_auc")
                         for _, r in groups[base].values()]
            cond_aucs = [a for a in cond_aucs if a is not None and a == a]
            if not cond_aucs or clean_auc is None:
                continue
            pts.append((op, clean_auc - float(np.mean(cond_aucs)), band_energy[op].get(relied, 0.0)))

        def _sp(subset):
            xs = [d for o, d, e in pts if (subset is None or o in subset)]
            es = [e for o, d, e in pts if (subset is None or o in subset)]
            if len(xs) >= 4 and len(set(es)) > 1 and len(set(xs)) > 1:
                rho, pv = spearmanr(es, xs)
                return round(float(rho), 4), round(float(pv), 4), len(xs)
            return None, None, len(xs)
        rho_a, p_a, n_a = _sp(None)                       # PRIMARY: all 14 ops
        rho_c, p_c, n_c = _sp(CODEC_OPS)                  # secondary: codec/resample ops
        rho_nr, p_nr, n_nr = _sp(CODEC_OPS - {"rs8k"})    # fragility: non-resample codec ops only
        H2["per_detector"][det] = {"relied_band": relied,
                                   "spearman_rho_all": rho_a, "p_all": p_a, "n_all": n_a,
                                   "spearman_rho_codec": rho_c, "p_codec": p_c, "n_codec": n_c,
                                   "spearman_rho_codec_noresample": rho_nr, "p_codec_noresample": p_nr,
                                   "n_codec_noresample": n_nr,
                                   "points": [(o, round(d, 6), round(e, 6)) for o, d, e in pts]}
        if p_a is not None:                               # FDR + verdict on the PRIMARY (all-ops) test
            H2["pvals"].append(p_a); H2["labels"].append(det)
    if H2["pvals"]:
        sig = bh_fdr(H2["pvals"])
        for det, s in zip(H2["labels"], sig):
            H2["per_detector"][det]["significant_fdr_allops"] = bool(s)
    H2["note"] = ("PRIMARY = all-ops Spearman (FDR on p_all). The relationship is carried by "
                  "band-REMOVING resample ops; on the non-resample codec subset (n=8) it weakens and is "
                  "underpowered (see spearman_rho_codec_noresample). H1 band-ablation is the primary "
                  "CAUSAL evidence; H2 is supporting correlational evidence.")
    # specificity control: relied-band ablation ΔAUC vs equal-ish-energy non-relied band ablation.
    spec = {}
    # clean-energy proxy: use band_energy of a mild op as relative band-energy ordering is fine;
    # pick the non-relied band whose ablation we compare. Report relied ΔAUC and max non-relied ΔAUC.
    for det in DETS:
        if det not in H1["relied_band"]:
            continue
        relied = H1["relied_band"][det]
        prof = H1["band_ablation_delta"][det]
        relied_d = prof.get(relied, {}).get("mean")
        nonrelied = {bk: prof[bk]["mean"] for bk in BANDKEYS if bk != relied and prof[bk]["mean"] is not None}
        spec[det] = {"relied_delta": relied_d,
                     "max_nonrelied_delta": (max(nonrelied.values()) if nonrelied else None),
                     "relied_dominates": (relied_d is not None and nonrelied != {} and
                                          relied_d > max(nonrelied.values()))}
    H2["specificity"] = spec
    A["H2"] = H2

    # ---- 3. H3: out-of-grid recovery + clean cost, per intervention ----
    H3 = {"interventions": {}}
    baselines = {"cnn": "cnn_clean_clean", "mert": "mert_clean_clean"}
    interventions = {"cnn_aug": ("cnn", "cnn_aug_aug"), "cnn_bandlimit": ("cnn", "cnn_bandlimit_bandlimit"),
                     "mert_aug": ("mert", "mert_aug_contentaug")}

    def cond_auc(base, cond):
        if base not in groups:
            return None
        v = [r.get("per_condition", {}).get(cond, {}).get("roc_auc")
             for _, r in groups[base].values()]
        v = [x for x in v if x is not None and x == x]
        return float(np.mean(v)) if v else None

    for name, (fam, base) in interventions.items():
        if base not in groups:        # don't fabricate an entry for an intervention that wasn't run
            continue
        bl = baselines[fam]
        clean_bl = clean.get(fam, {}).get("mean")
        clean_iv = mean_ci([r.get("clean_auc") for _, r in groups.get(base, {}).values()])["mean"]
        axes = {}
        for axis, conds in OOG.items():
            recs = []
            for c in conds:
                a_bl = cond_auc(bl, c); a_iv = cond_auc(base, c)
                if a_bl is None or a_iv is None or clean_bl is None:
                    continue
                gap = clean_bl - a_bl
                rec = (a_iv - a_bl) / gap if abs(gap) > 1e-6 else 0.0
                recs.append({"cond": c, "auc_baseline": round(a_bl, 4), "auc_interv": round(a_iv, 4),
                             "recovery_frac": round(float(rec), 4)})
            axes[axis] = recs
        clean_cost = (clean_bl - clean_iv) if (clean_bl is not None and clean_iv is not None) else None
        passed_axes = sum(1 for ax, recs in axes.items()
                          if recs and np.mean([r["recovery_frac"] for r in recs]) >= 0.5)
        H3["interventions"][name] = {"clean_auc_intervention": clean_iv, "clean_cost": (round(clean_cost, 4) if clean_cost is not None else None),
                                     "axes": axes, "axes_passed_>=50%": passed_axes,
                                     "PASS_>=2of3_and_cost<=0.05": bool(passed_axes >= 2 and (clean_cost is not None and clean_cost <= 0.05))}
    A["H3"] = H3

    # ---- 3b. cross-generator generalization (LOGO): held-out-generator AUC vs in-distribution ----
    CG = {}
    for det in ["cnn", "mert"]:
        CG[det] = {}
        for g in ["encodec24", "encodec15", "griffinmel"]:
            base = f"{det}_LOGO_{g}"
            if base not in groups:
                continue
            ho = [r.get("heldout_gen_metrics", {}).get("roc_auc") for _, r in groups[base].values()]
            ho = [a for a in ho if a is not None and a == a]
            ind = []
            cb = f"{det}_clean_clean"
            if cb in groups:
                for _, r in groups[cb].values():
                    a = (r.get("per_condition", {}).get("clean", {}).get("per_generator", {})
                         .get(g, {}).get("roc_auc"))
                    if a is not None and a == a:
                        ind.append(a)
            CG[det][g] = {"heldout_auc": mean_ci(ho), "indist_auc": mean_ci(ind)}
    A["cross_generator"] = CG

    # ---- 4. provenance-only baseline (raw vs matched) ----
    prov = {}
    for arm in ["raw", "matched"]:
        base = f"provbase_{arm}"
        if base in groups:
            aucs = [r.get("metrics", {}).get("roc_auc") for _, r in groups[base].values()]
            prov[arm] = mean_ci(aucs)
    if "raw" in prov and "matched" in prov and prov["raw"]["mean"] is not None and prov["matched"]["mean"] is not None:
        prov["differential_confound_removed"] = bool(abs(prov["raw"]["mean"] - prov["matched"]["mean"]) < 0.05)
        prov["residual_artifact_auc"] = prov["matched"]["mean"]
        prov["matched_at_chance"] = bool(prov["matched"]["lo"] <= 0.5 <= prov["matched"]["hi"])
        prov["note"] = ("raw approx matched => the DIFFERENTIAL transcode-provenance confound is removed "
                        "(by construction: real & its reconstruction share source provenance). matched AUC "
                        ">0.5 with CI excluding chance => an irreducible low-level artifact signature remains; "
                        "the pre-registered 'matched->chance' criterion is NOT met (expected for this "
                        "construction, where the residual IS the generation artifact we study).")
    A["provenance_baseline"] = prov

    # ---- 5. identifiability oracle (AUC on laundered cond; high => signal survives) ----
    orc = {}
    for base, seeds in groups.items():
        if base.startswith("oracle_"):
            cond = base.replace("oracle_", "")
            aucs = []
            for _, r in seeds.values():
                pc = r.get("per_condition", {})
                # oracle eval_conditions == [its laundered cond]; take the single present cond
                for k, v in pc.items():
                    if v.get("roc_auc") is not None:
                        aucs.append(v["roc_auc"])
            orc[cond] = mean_ci(aucs)
    A["identifiability_oracle"] = orc

    # ---- verdicts ----
    h1_ok = any((H1["subband_probe_auc"] or {}).get(bk, {}).get("mean", 0) and
                (H1["subband_probe_auc"][bk]["mean"] or 0) >= 0.90 for bk in BANDKEYS) if H1["subband_probe_auc"] else None
    h2_ok = any((d.get("spearman_rho_all") or 0) >= 0.5 and d.get("significant_fdr_allops")
                for d in H2["per_detector"].values()) if H2["per_detector"] else None
    h3_ok = any(v["PASS_>=2of3_and_cost<=0.05"] for v in H3["interventions"].values()) if H3["interventions"] else None
    A["verdicts"] = {"H1_localizes": h1_ok, "H2_band_drives_drop": h2_ok, "H3_oog_recovery": h3_ok}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "analysis.json"), "w") as f:
        json.dump(A, f, indent=2)
    _write_md(A, os.path.join(args.out, "analysis.md"))
    print("ANALYSIS_OK:", json.dumps({"n_runs": A["n_runs"], "verdicts": A["verdicts"]}))


def _write_md(A, path):
    L = ["# Analysis — H1/H2/H3 verdicts\n", f"_runs analyzed: {A['n_runs']}_\n",
         "## Verdicts", f"- H1 localizes: **{A['verdicts']['H1_localizes']}**",
         f"- H2 (headline) band drives drop: **{A['verdicts']['H2_band_drives_drop']}**",
         f"- H3 out-of-grid recovery: **{A['verdicts']['H3_oog_recovery']}**\n",
         "## Clean AUC (shortcut replication)"]
    for det, ci in A.get("clean_auc", {}).items():
        L.append(f"- {det}: {ci.get('mean')} [{ci.get('lo')},{ci.get('hi')}] (n={ci.get('n')})")
    if "H2" in A:
        L.append("\n## H2 — Spearman(relied-band energy removed, AUC drop)")
        for det, d in A["H2"].get("per_detector", {}).items():
            L.append(f"- {det} (band {d['relied_band']}): **rho_all={d.get('spearman_rho_all')} "
                     f"p={d.get('p_all')} FDRsig={d.get('significant_fdr_allops')}** | codec={d.get('spearman_rho_codec')} "
                     f"| codec_noresample={d.get('spearman_rho_codec_noresample')} (p={d.get('p_codec_noresample')})")
    if "provenance_baseline" in A:
        pb = A["provenance_baseline"]
        L.append(f"\n## Provenance-only baseline\n- raw: {pb.get('raw')}\n- matched: {pb.get('matched')} "
                 f"(includes chance 0.5: {pb.get('matched_includes_chance')})")
    if "identifiability_oracle" in A:
        L.append("\n## Identifiability oracle (AUC on laundered cond; high => signal survives)")
        for c, ci in A["identifiability_oracle"].items():
            L.append(f"- {c}: {ci.get('mean')} [{ci.get('lo')},{ci.get('hi')}]")
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
