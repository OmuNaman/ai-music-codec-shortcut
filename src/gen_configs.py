"""Emit experiment config JSONs into configs/ for the modal_app matrix."""
import json
import os

HERE = os.path.dirname(__file__)
CFG = os.path.join(HERE, "configs")
os.makedirs(CFG, exist_ok=True)
GENS = ["encodec24", "encodec15", "griffinmel"]
SEEDS = [0, 1, 2, 3, 4]


def w(name, obj):
    with open(os.path.join(CFG, name), "w") as f:
        json.dump(obj, f, indent=2)


# ---------- smoke (tiny, exercises the whole path) ----------
w("exp00_prepare.json", {"action": "prepare", "smoke": True, "n_tracks": 30, "segs_per_track": 2})
for sp in ["train", "val", "test"]:
    w(f"exp00_generate_{sp}.json", {"action": "generate", "split": sp, "generators": GENS, "smoke": True})
w("exp00_launder.json", {"action": "launder", "tag": "real", "split": "test",
                         "conditions": ["mp3_64", "opus_64"]})
w("exp00_train.json", {"action": "train", "exp_id": "exp00_smoke", "detector": "linear",
                       "train_condition": "clean", "smoke": True, "band_analysis": True,
                       "eval_conditions": ["clean", "mp3_64", "opus_64"]})

# ---------- data prep (full) ----------
w("exp01_prepare.json", {"action": "prepare", "n_tracks": 1600, "segs_per_track": 3})
for sp in ["train", "val", "test"]:
    w(f"exp01_generate_{sp}.json", {"action": "generate", "split": sp, "generators": GENS})
# launder test (all conditions) for every tag, and a train aug-pool handled in-train
ALL_CONDS = ["mp3_320", "mp3_128", "mp3_96", "mp3_64", "aac_128", "aac_64",
             "opus_128", "opus_64", "rs8k", "r128", "master",
             "chain_upload", "chain_stream", "chain_master"]
for tag in ["real"] + [f"fake_{g}" for g in GENS]:
    w(f"exp02_launder_{tag}.json", {"action": "launder", "tag": tag, "split": "test",
                                    "conditions": ALL_CONDS})

# ---------- clean detectors x seeds (exp04-07) via batch .map ----------
def train_cells(detector, train_condition="clean", band_analysis=False, heldout=None, tag="clean"):
    cells = []
    for s in SEEDS:
        c = {"action": "train", "exp_id": f"{detector}_{train_condition}_{tag}_s{s}",
             "detector": detector, "train_condition": train_condition, "seed": s,
             "generators": GENS, "band_analysis": band_analysis}
        if heldout:
            c["heldout_generator"] = heldout
            c["exp_id"] = f"{detector}_LOGO_{heldout}_s{s}"
        cells.append(c)
    return cells

clean_cells = []
for det in ["linear", "cnn", "mert"]:        # MVP core
    clean_cells += train_cells(det, "clean", band_analysis=True)
w("exp04_clean_core.json", {"action": "batch", "cells": clean_cells})
# extensions
ext_cells = []
for det in ["ast", "clap"]:
    ext_cells += train_cells(det, "clean", band_analysis=True)
w("exp05_clean_ext.json", {"action": "batch", "cells": ext_cells})

# ---------- provenance-only baseline (5 seeds; raw vs matched-provenance) ----------
prov_cells_raw = [{"action": "provbase", "exp_id": f"provbase_raw_s{s}", "matched": False, "seed": s} for s in SEEDS]
prov_cells_matched = [{"action": "provbase", "exp_id": f"provbase_matched_s{s}", "matched": True,
                       "common_codec": "opus_64", "seed": s} for s in SEEDS]
for c in prov_cells_raw + prov_cells_matched:
    w(f"exp08_{c['exp_id']}.json", c)

# ---------- H1 sub-band probes (5 seeds) ----------
for s in SEEDS:
    w(f"exp10_subband_s{s}.json", {"action": "subband", "exp_id": f"subband_s{s}", "seed": s})

# ---------- H2 signal-side band energy (model-free) ----------
w("exp11_bandenergy.json", {"action": "bandenergy", "split": "test"})

# ---------- H3 interventions x seeds ----------
# artifact detector (cnn) + {aug, bandlimit}; content rep (mert) + {clean (in core), aug}.
h3_cells = []
h3_cells += train_cells("cnn", "aug", tag="aug")
h3_cells += train_cells("cnn", "bandlimit", tag="bandlimit")
h3_cells += train_cells("mert", "aug", tag="contentaug")     # content-SSL + aug
w("exp13_h3.json", {"action": "batch", "cells": h3_cells})

# ---------- cross-generator leave-one-out ----------
cg_cells = []
for g in GENS:
    cg_cells += train_cells("cnn", "clean", heldout=g)
    cg_cells += train_cells("mert", "clean", heldout=g)
w("exp17_crossgen.json", {"action": "batch", "cells": cg_cells})

# ---------- identifiability ORACLE (fresh detector trained+tested on the SAME laundered cond) ----------
orc_cells = []
for cond in ["mp3_64", "chain_master"]:        # a hard codec + an unseen chain
    for det in ["cnn", "mert"]:
        for s in SEEDS:
            orc_cells.append({"action": "train", "exp_id": f"oracle_{det}_{cond}_s{s}", "detector": det,
                              "train_condition": "clean", "oracle_condition": cond, "seed": s,
                              "generators": GENS})
w("exp20_oracle.json", {"action": "batch", "cells": orc_cells})

print(f"wrote configs to {CFG}:")
for fn in sorted(os.listdir(CFG)):
    print("  ", fn)
