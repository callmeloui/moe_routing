#!/usr/bin/env python3
"""
run_sense_routing.py — Does OLMoE routing track word SENSE? (RQ1 complement)
================================================================================
A powered, gold-labelled replacement for the n=15 polysemy pilot. For the SAME
surface word, is routing more different when the two occurrences carry DIFFERENT
senses than when they carry the SAME sense? (between-sense vs within-sense.)

Dataset: WiC (Word-in-Context), super_glue/wic. Each example: a target `word`,
two sentences, char spans of the target in each, and a boolean label
(True/1 = same sense, False/0 = different sense).

Method (all 16 layers captured in ONE forward pass per sentence):
  1. Tokenize each sentence with offset mapping; map the WiC char span to its
     subword token(s). Multi-subword targets: average their routing distributions.
  2. Per layer: JSD(dist1, dist2) and expert_overlap = |top8_1 ∩ top8_2|.
  3. Bucket by WiC label: different-sense vs same-sense.
Aggregate per layer: mean JSD / overlap per bucket, Mann-Whitney U (one-sided,
diff > same), Cohen's d, Bonferroni across the 16 layers.
Controls: unambiguous high-freq tokens (the, of, ,) — JSD between random
occurrence pairs = routing-stability floor.

Inference only, no ablation. fp16/CUDA, seed 42. JSD via scipy jensenshannon
with 1e-10 smoothing. Reuses the transformers-5.x-safe routing pre-hook
(gate() tuple return + norm_topk_prob fallback) from the pilot script.

Output: rq1_sense_results.json  (schema documented at the bottom of main()).

Run:
  python run_sense_routing.py                      # train+validation, all 16 layers
  python run_sense_routing.py --max-pairs 500      # quick smoke run
"""

import argparse
import json
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# ── Configuration ───────────────────────────────────────────────────
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
TOP_K = 8
NUM_EXPERTS = 64
N_LAYERS = 16
SEED = 42
CONTROL_TOKENS = ["the", "of", ","]
MAX_CTRL_OCC = 400      # cap occurrences stored per control token
MAX_CTRL_PAIRS = 1000   # cap random pairs per control token per layer
MAX_LEN = 256           # sentence truncation length


# ── JSD / distribution helpers ──────────────────────────────────────
def safe_jsd(d1, d2):
    a = np.asarray(d1, dtype=np.float64) + 1e-10
    b = np.asarray(d2, dtype=np.float64) + 1e-10
    a /= a.sum()
    b /= b.sum()
    v = jensenshannon(a, b)
    return 0.0 if (np.isnan(v) or np.isinf(v)) else float(v)


def dist_from_topk(indices_row, weights_row, num_experts=NUM_EXPERTS):
    d = np.zeros(num_experts, dtype=np.float64)
    for e, w in zip(indices_row, weights_row):
        d[int(e)] = float(w)
    return d


def target_distribution(cap_layer, positions):
    """Average the reconstructed 64-dim routing dists over the target subwords."""
    dists = [dist_from_topk(cap_layer["indices"][p], cap_layer["weights"][p])
             for p in positions]
    d = np.mean(dists, axis=0)
    s = d.sum()
    return d / s if s > 0 else d


def top_experts(dist, k=TOP_K):
    return set(int(i) for i in np.argsort(dist)[-k:] if dist[i] > 0)


def cohens_d(a, b):
    """Cohen's d for (a - b); a = diff-sense, b = same-sense."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


# ── Model / routing capture (all layers, one pass) ──────────────────
def load_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n[1] Loading model: {MODEL_NAME}  (device={DEVICE}, dtype={DTYPE})")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, trust_remote_code=True, torch_dtype=DTYPE,
        device_map=DEVICE if DEVICE == "cuda" else None,
    )
    if DEVICE != "cuda":
        model = model.to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    model.eval()
    if not tokenizer.is_fast:
        print("  WARNING: tokenizer is not 'fast' — offset mapping may be unavailable.")
    return model, tokenizer


def register_all_layer_hooks(model, store):
    """Register a routing pre-hook on EVERY layer's MoE block so one forward
    pass captures all 16 layers. Writes top-8 routing into `store[layer]`."""
    handles = []
    for li in range(N_LAYERS):
        moe = model.model.layers[li].mlp

        def make_hook(layer_idx):
            def pre_hook(module, args):
                hidden_states = args[0]
                _, _, hidden_dim = hidden_states.shape
                flat = hidden_states.view(-1, hidden_dim)
                router_logits = module.gate(flat)
                if isinstance(router_logits, tuple):   # transformers 5.x
                    router_logits = router_logits[0]
                weights = F.softmax(router_logits, dim=1, dtype=torch.float)
                top_weights, top_indices = torch.topk(weights, TOP_K, dim=-1)
                norm = getattr(module, "norm_topk_prob",
                               getattr(module, "normalize_router_weights", True))
                if norm:
                    top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
                store[layer_idx] = {
                    "indices": top_indices.cpu().numpy(),
                    "weights": top_weights.cpu().numpy(),
                }
            return pre_hook

        handles.append(moe.register_forward_pre_hook(make_hook(li)))
    return handles


def capture_all_layers(model, input_ids, attention_mask, store):
    store.clear()
    with torch.no_grad():
        model(input_ids=input_ids, attention_mask=attention_mask)
    return {li: store[li] for li in range(N_LAYERS) if li in store}


# ── Target localization ─────────────────────────────────────────────
def encode_with_offsets(tokenizer, sentence):
    enc = tokenizer(sentence, return_tensors="pt", return_offsets_mapping=True,
                    truncation=True, max_length=MAX_LEN)
    offsets = enc["offset_mapping"][0].tolist()
    return enc["input_ids"], enc["attention_mask"], offsets


def locate_target_positions(sentence, offsets, start, end, word):
    """Map the WiC target char span to overlapping subword token indices.

    WiC provides character offsets (start/end). We validate that the sliced text
    actually contains the target; if not, we fall back to interpreting start/end
    as whitespace-word indices (some WiC releases do this), then to a surface
    search. Returns a list of token positions (may be empty)."""
    s, e = int(start), int(end)
    span_text = sentence[s:e] if 0 <= s < e <= len(sentence) else ""
    lemma = word.strip().lower()

    def overlap_positions(cs, ce):
        return [i for i, (a, b) in enumerate(offsets)
                if not (a == 0 and b == 0) and a < ce and b > cs]

    # 1) char-offset interpretation (expected for super_glue/wic)
    if span_text and lemma[:3] in span_text.lower():
        pos = overlap_positions(s, e)
        if pos:
            return pos

    # 2) whitespace-word-index interpretation
    words = sentence.split()
    if 0 <= s < len(words):
        # build char span of words[s:e] (e is exclusive word index; clamp)
        we = e if (s < e <= len(words)) else s + 1
        # find the char start of word s and char end of word we-1
        running, cs, ce = 0, None, None
        wi = 0
        for tok in words:
            idx = sentence.find(tok, running)
            if idx < 0:
                idx = running
            if wi == s:
                cs = idx
            if wi == we - 1:
                ce = idx + len(tok)
            running = idx + len(tok)
            wi += 1
        if cs is not None and ce is not None and lemma[:3] in sentence[cs:ce].lower():
            pos = overlap_positions(cs, ce)
            if pos:
                return pos

    # 3) surface search fallback
    low = sentence.lower()
    idx = low.find(lemma)
    if idx >= 0:
        pos = overlap_positions(idx, idx + len(lemma))
        if pos:
            return pos
    return []


# ── WiC loading ─────────────────────────────────────────────────────
def load_wic(splits):
    from datasets import load_dataset
    dd, errs = None, []
    for name, kw in [("super_glue", {}), ("aps/super_glue", {}),
                     ("super_glue", {"trust_remote_code": True})]:
        try:
            dd = load_dataset(name, "wic", **kw)
            print(f"  Loaded WiC from '{name}' {kw if kw else ''}")
            break
        except Exception as e:  # noqa: BLE001
            errs.append(f"{name} {kw}: {e}")
    if dd is None:
        raise RuntimeError("Could not load WiC. Tried:\n  " + "\n  ".join(errs))

    examples = []
    for sp in splits:
        if sp not in dd:
            print(f"  (split '{sp}' not present, skipping)")
            continue
        for ex in dd[sp]:
            if int(ex.get("label", -1)) not in (0, 1):
                continue  # test split has label -1
            examples.append(ex)
    print(f"  WiC examples usable (labelled): {len(examples)}  from splits {splits}")
    return examples


# ── Main ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="RQ1 complement: does OLMoE routing track word sense? (WiC)")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"],
                        help="WiC splits to use (default: train validation)")
    parser.add_argument("--max-pairs", type=int, default=0,
                        help="Cap number of WiC pairs (0 = all). Use a small value for a smoke test.")
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(N_LAYERS)),
                        help="Layers to test (default: all 16)")
    parser.add_argument("--results-dir", type=str, default="./olmoe_rq1_results")
    parser.add_argument("--no-long-form", action="store_true",
                        help="Omit the per-pair long-form 'pairs' array from the JSON.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    layers = [l for l in args.layers if 0 <= l < N_LAYERS]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 70)
    print("RQ1 COMPLEMENT: WORD-SENSE ROUTING (WiC)")
    print(f"Layers: {layers}  Device: {DEVICE}  Splits: {args.splits}")
    print("=" * 70)

    model, tokenizer = load_model_and_tokenizer()
    print("\n[2] Loading WiC...")
    examples = load_wic(args.splits)
    if args.max_pairs and len(examples) > args.max_pairs:
        random.shuffle(examples)
        examples = examples[:args.max_pairs]
        print(f"  Capped to {len(examples)} pairs (--max-pairs)")

    # control token id sets
    ctrl_ids = {}
    for t in CONTROL_TOKENS:
        ids = set(tokenizer.encode(t, add_special_tokens=False)
                  + tokenizer.encode(" " + t, add_special_tokens=False))
        ctrl_ids[t] = ids
    id_to_ctrl = {}
    for t, ids in ctrl_ids.items():
        for i in ids:
            id_to_ctrl[i] = t

    store = {}
    handles = register_all_layer_hooks(model, store)

    # accumulators
    # per layer: jsd values and overlaps split by same/diff
    jsd_by_layer = {l: {"same": [], "diff": []} for l in layers}
    ov_by_layer = {l: {"same": [], "diff": []} for l in layers}
    long_rows = []
    control_occ = {t: {l: [] for l in layers} for t in CONTROL_TOKENS}

    n_used, n_skipped, n_multi = 0, 0, 0

    def process_sentence(sentence, start, end, word):
        """Return (cap, positions) or (None, None) if target not locatable."""
        input_ids, attn, offsets = encode_with_offsets(tokenizer, sentence)
        pos = locate_target_positions(sentence, offsets, start, end, word)
        if not pos:
            return None, None
        input_ids = input_ids.to(model.device)
        attn = attn.to(model.device)
        cap = capture_all_layers(model, input_ids, attn, store)
        # opportunistically collect control-token occurrences from this pass
        ids_row = input_ids[0].cpu().numpy()
        for p, (a, b) in enumerate(offsets):
            if a == 0 and b == 0:
                continue
            tid = int(ids_row[p])
            t = id_to_ctrl.get(tid)
            if t is None:
                continue
            for l in layers:
                if len(control_occ[t][l]) < MAX_CTRL_OCC and l in cap:
                    control_occ[t][l].append(dist_from_topk(cap[l]["indices"][p],
                                                            cap[l]["weights"][p]))
        return cap, pos

    print(f"\n[3] Processing {len(examples)} WiC pairs ({'all' if not args.max_pairs else args.max_pairs})...")
    for ex in tqdm(examples, desc="WiC pairs"):
        word = ex["word"]
        same = (int(ex["label"]) == 1)  # WiC: 1 = True = same sense
        cap1, pos1 = process_sentence(ex["sentence1"], ex["start1"], ex["end1"], word)
        if cap1 is None:
            n_skipped += 1
            continue
        cap2, pos2 = process_sentence(ex["sentence2"], ex["start2"], ex["end2"], word)
        if cap2 is None:
            n_skipped += 1
            continue
        if len(pos1) > 1 or len(pos2) > 1:
            n_multi += 1
        bucket = "same" if same else "diff"
        for l in layers:
            if l not in cap1 or l not in cap2:
                continue
            d1 = target_distribution(cap1[l], pos1)
            d2 = target_distribution(cap2[l], pos2)
            jsd = safe_jsd(d1, d2)
            overlap = len(top_experts(d1) & top_experts(d2))
            jsd_by_layer[l][bucket].append(jsd)
            ov_by_layer[l][bucket].append(overlap)
            if not args.no_long_form:
                long_rows.append({"word": word, "label": bool(same),
                                  "layer": l, "jsd": jsd, "overlap": overlap})
        n_used += 1

    for h in handles:
        h.remove()

    print(f"\n  Pairs used: {n_used}  skipped (target not found): {n_skipped}  "
          f"multi-subword targets: {n_multi}")

    # ── per-layer aggregation + stats (Bonferroni across tested layers) ──
    m = len(layers)
    per_layer = {}
    for l in layers:
        js = np.array(jsd_by_layer[l]["same"])
        jd = np.array(jsd_by_layer[l]["diff"])
        os_ = np.array(ov_by_layer[l]["same"])
        od = np.array(ov_by_layer[l]["diff"])
        entry = {
            "n_same": int(len(js)), "n_diff": int(len(jd)),
            "mean_jsd_same": float(js.mean()) if len(js) else float("nan"),
            "mean_jsd_diff": float(jd.mean()) if len(jd) else float("nan"),
            "mean_overlap_same": float(os_.mean()) if len(os_) else float("nan"),
            "mean_overlap_diff": float(od.mean()) if len(od) else float("nan"),
        }
        if len(js) >= 5 and len(jd) >= 5:
            u, p_raw = mannwhitneyu(jd, js, alternative="greater")
            p_bonf = min(1.0, p_raw * m)
            entry.update({
                "cohens_d": cohens_d(jd, js),
                "mannwhitney_u": float(u),
                "p_raw": float(p_raw),
                "p_bonf": float(p_bonf),
                "significant_bonf": bool(p_bonf < 0.05),
            })
        else:
            entry.update({"cohens_d": float("nan"), "mannwhitney_u": float("nan"),
                          "p_raw": float("nan"), "p_bonf": float("nan"),
                          "significant_bonf": False})
        per_layer[str(l)] = entry

    # ── controls: routing-stability floor (random same-token pairs) ──
    controls = {}
    for t in CONTROL_TOKENS:
        controls[t] = {}
        for l in layers:
            occ = control_occ[t][l]
            if len(occ) < 2:
                controls[t][str(l)] = {"mean_jsd": float("nan"), "n": 0}
                continue
            n_pairs = min(MAX_CTRL_PAIRS, len(occ) * (len(occ) - 1) // 2)
            jsds = []
            for _ in range(n_pairs):
                i, j = random.sample(range(len(occ)), 2)
                jsds.append(safe_jsd(occ[i], occ[j]))
            controls[t][str(l)] = {"mean_jsd": float(np.mean(jsds)) if jsds else float("nan"),
                                   "n": int(n_pairs)}

    results = {
        "config": {
            "dataset": "wic", "splits": args.splits, "n_pairs": n_used,
            "n_skipped": n_skipped, "n_multi_subword": n_multi,
            "model": MODEL_NAME, "layers": layers, "top_k": TOP_K,
            "num_experts": NUM_EXPERTS, "seed": args.seed,
            "device": DEVICE, "dtype": str(DTYPE),
            "label_convention": "label True/1 = same sense; False/0 = different sense",
        },
        "per_layer": per_layer,
        "controls": controls,
    }
    if not args.no_long_form:
        results["pairs"] = long_rows

    out = results_dir / "rq1_sense_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved {out}")

    # ── console summary ──
    print(f"\n{'='*70}\nSUMMARY (different-sense JSD should exceed same-sense)\n{'='*70}")
    print(f"  {'L':>3} {'jsd_same':>9} {'jsd_diff':>9} {'d':>7} {'p_bonf':>10} {'sig':>4}")
    for l in layers:
        e = per_layer[str(l)]
        sig = "*" if e["significant_bonf"] else ""
        print(f"  {l:>3} {e['mean_jsd_same']:>9.4f} {e['mean_jsd_diff']:>9.4f} "
              f"{e['cohens_d']:>7.3f} {e['p_bonf']:>10.2e} {sig:>4}")
    n_sig = sum(per_layer[str(l)]["significant_bonf"] for l in layers)
    print(f"\n  Significant layers (Bonferroni, m={m}): {n_sig}/{m}")
    print("\nDONE")


if __name__ == "__main__":
    main()
