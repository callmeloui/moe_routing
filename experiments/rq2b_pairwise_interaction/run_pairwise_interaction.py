#!/usr/bin/env python3
"""
run_pairwise_interaction.py — Expert Interaction Ablation (RQ2-B)  [FIXED + FULL SWEEP]
=======================================================================================
Run: python run_pairwise_interaction.py                      # all 16 layers (default)
     python run_pairwise_interaction.py --layers 7,15        # specific layers
     python run_pairwise_interaction.py --layers 0-15 --resume

Are co-activated experts functionally redundant or complementary?
For each pair (A, B) at token positions where BOTH are active:
    ΔLoss(A), ΔLoss(B), ΔLoss(A∪B)  →  I(A,B) = ΔLoss(A∪B) − [ΔLoss(A) + ΔLoss(B)]
    I<0 redundant · I≈0 independent · I>0 complementary

WHAT CHANGED vs the original (and why the original would not run / would be invalid
on transformers 5.x):
  1. ABLATION FIX. transformers 5.x wraps the experts in `OlmoeExperts`, which is
     (a) not iterable — the old `for expert in self.experts` crashed — and
     (b) dispatched via a batched matmul, so per-expert `register_forward_hook`
     returning zeros NEVER fires (ablation was a silent no-op → everything
     "independent"). Fixed by a single forward_pre_hook on `moe_block.experts`
     that zeroes the ROUTING WEIGHTS of the ablated expert set (same approach as
     the RQ3 fix), which correctly removes their contribution to the weighted sum.
  2. bf16 instead of 4-bit (OLMoE ~14GB fits a 24GB 3090; bf16 ~2.5x faster than bnb-nf4).
  3. BATCHED forwards. One forward over a sequence under a given ablation set yields
     the loss at EVERY position, and sequences are padded into mini-batches — so the
     work drops from (positions x 4) batch-1 forwards to ~(unique_sequences/batch x 3)
     batched forwards per pair, with a global baseline cache. ~24h → ~2-3h for 16 layers.
  4. Full 16-layer sweep, per-layer resume, ONE consolidated rq2b_all.json,
     Bonferroni across the whole sweep, and a depth-summary figure with the
     low-coactivation controls plotted alongside the high pairs.
  5. verify_ablation now ABORTS on a zero-effect ablation (catches a broken hook
     before wasting hours).

Output: ./olmoe_rq2b_results/
  - rq2b_all.json                      (all layers, Bonferroni-corrected)
  - rq2b_depth_summary.png/pdf         (the money figure: complementarity vs depth)
  - interaction_summary_layer{L}.csv   (per-pair table per layer)
  - coactivation_matrix_layer{L}.csv   (64x64 co-activation per layer)
"""

import argparse
import gc
import json
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu, wilcoxon
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')

# ── Configuration ───────────────────────────────────────────────────
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
NUM_EXPERTS = 64
TOP_K = 8
NUM_SAMPLES = 200          # WikiText samples for routing capture
MAX_SEQ_LEN = 512
CAPTURE_BATCH = 8          # batch size for routing capture
FWD_BATCH = 12             # batch size for ablation loss forwards (bf16, fits 3090)
MIN_POSITIONS = 10         # need at least this many both-active positions to test a pair
INTERACTION_THRESHOLD = 0.001  # nats; |I| below this = "independent"
SEED = 42
RESULTS_DIR = Path(__file__).parent / 'olmoe_rq2b_results'
ALL_JSON = 'rq2b_all.json'


# =====================================================================
# Model Loading (bf16 on GPU — fits 24GB, no quantization needed)
# =====================================================================
def load_model_and_data(device: str, quantize: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    print(f"\n[load] {MODEL_NAME}  device={device}  quantize={quantize}")
    load_kwargs = dict(trust_remote_code=True)
    use_device_map = False
    if quantize and device == "cuda":
        try:
            from transformers import BitsAndBytesConfig
            load_kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
            load_kwargs['device_map'] = "auto"; use_device_map = True
            print("  4-bit quantization (bitsandbytes) — slower; prefer bf16 if VRAM allows")
        except ImportError:
            print("  bitsandbytes missing; using bf16")
            load_kwargs['torch_dtype'] = torch.bfloat16
    elif device == "cuda":
        load_kwargs['torch_dtype'] = torch.bfloat16
    else:
        load_kwargs['torch_dtype'] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **load_kwargs)
    if not use_device_map:
        model = model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    print(f"[load] WikiText-2 test, {NUM_SAMPLES} samples")
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    texts = [t for t in dataset['text'] if len(t.strip()) > 50][:NUM_SAMPLES]
    tok = tokenizer(texts, padding=True, truncation=True,
                    max_length=MAX_SEQ_LEN, return_tensors='pt')
    batches = []
    for i in range(0, len(texts), CAPTURE_BATCH):
        batches.append({'input_ids': tok['input_ids'][i:i + CAPTURE_BATCH],
                        'attention_mask': tok['attention_mask'][i:i + CAPTURE_BATCH]})
    print(f"  {len(texts)} samples, {len(batches)} capture-batches, seq_len={tok['input_ids'].shape[1]}")
    return model, tokenizer, batches


# =====================================================================
# Co-activation matrix  (routing capture — read only; tuple-safe for 5.x)
# =====================================================================
def compute_coactivation_matrix(model, batches, layer_idx, device):
    print(f"\n[coact] layer {layer_idx}")
    moe_block = model.model.layers[layer_idx].mlp
    coactivation = np.zeros((NUM_EXPERTS, NUM_EXPERTS), dtype=np.int64)
    expert_counts = np.zeros(NUM_EXPERTS, dtype=np.int64)
    per_token_data = []
    routing_cache = []

    def router_hook(module, inp, output):
        logits = output[0] if isinstance(output, tuple) else output  # 5.x gate returns tuple
        routing_cache.append(logits.detach().float().cpu())

    handle = moe_block.gate.register_forward_hook(router_hook)
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(batches, desc="routing capture", leave=False)):
            routing_cache.clear()
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            bs, sl = ids.shape
            _ = model(input_ids=ids, attention_mask=mask)
            if not routing_cache:
                continue
            gate_logits = torch.cat(routing_cache, dim=0)
            if gate_logits.dim() == 2:
                gate_logits = gate_logits.view(bs, sl, -1)
            _, topk = torch.topk(gate_logits, TOP_K, dim=-1)  # (bs, sl, k)
            am = batch['attention_mask']
            for b in range(bs):
                for s in range(sl):
                    if am[b, s].item() == 0:
                        continue
                    active = set(int(x) for x in topk[b, s].tolist())
                    al = sorted(active)
                    for e in al:
                        expert_counts[e] += 1
                    for ii in range(len(al)):
                        for jj in range(ii + 1, len(al)):
                            coactivation[al[ii], al[jj]] += 1
                            coactivation[al[jj], al[ii]] += 1
                    if s < sl - 1 and batch['input_ids'][b, s + 1].item() != model.config.pad_token_id:
                        per_token_data.append({'batch_idx': batch_idx, 'b': b, 's': s, 'active': active})
    handle.remove()

    coact_norm = np.zeros_like(coactivation, dtype=np.float64)
    for i in range(NUM_EXPERTS):
        if expert_counts[i] > 0:
            coact_norm[i, :] = coactivation[i, :] / expert_counts[i]
    print(f"  real tokens: {len(per_token_data)}  expert counts [{expert_counts.min()},{expert_counts.max()}]"
          f"  max coact {coact_norm.max():.3f}")
    return coact_norm, expert_counts, per_token_data


# =====================================================================
# Pair selection  (high co-activation + matched low-coactivation controls)
# =====================================================================
def select_pairs(coact_norm, expert_counts, num_high, num_low):
    print(f"\n[pairs] selecting {num_high} high + {num_low} low")
    symmetric = np.maximum(coact_norm, coact_norm.T)
    scores = []
    for i in range(NUM_EXPERTS):
        for j in range(i + 1, NUM_EXPERTS):
            if expert_counts[i] < 100 or expert_counts[j] < 100:
                continue
            scores.append((i, j, symmetric[i, j]))
    scores.sort(key=lambda x: x[2], reverse=True)
    high = [(i, j) for i, j, _ in scores[:num_high]]
    high_set = {e for p in high for e in p}
    med = np.median([s for *_, s in scores]) if scores else 0.0
    low_cand = [(i, j, s) for i, j, s in scores
                if s < med and i not in high_set and j not in high_set]
    low_cand.sort(key=lambda x: x[2])
    low = [(i, j) for i, j, _ in low_cand[:num_low]]
    print(f"  high (top {len(high)}): " + ", ".join(f"({i},{j}:{symmetric[i,j]:.2f})" for i, j in high[:6]) + " ...")
    print(f"  low  ({len(low)}): " + ", ".join(f"({i},{j}:{symmetric[i,j]:.2f})" for i, j in low[:6]) + " ...")
    return high, low


# =====================================================================
# Ablation: routing-weight-zeroing pre-hook on OlmoeExperts (5.x-correct)
# =====================================================================
class PairwiseAblator:
    def __init__(self, model, layer_idx):
        self.moe_block = model.model.layers[layer_idx].mlp
        self.ablated: Set[int] = set()
        self.handle = None

    def register(self):
        ablated = self.ablated

        def pre_hook(module, args):
            if not ablated or len(args) < 3:
                return args
            top_k_indices, routing_weights = args[1], args[2]
            if not (torch.is_tensor(top_k_indices) and torch.is_tensor(routing_weights)):
                return args
            abl = torch.tensor(list(ablated), device=top_k_indices.device)
            mask = torch.isin(top_k_indices, abl)
            if not mask.any():
                return args
            nw = routing_weights.clone()
            nw[mask] = 0.0
            new_args = list(args)
            new_args[2] = nw
            return tuple(new_args)

        self.handle = self.moe_block.experts.register_forward_pre_hook(pre_hook)

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def set_ablated(self, s):
        self.ablated.clear()
        self.ablated.update(int(x) for x in s)

    def clear(self):
        self.ablated.clear()


def position_losses(model, batches, items, ablated_set, ablator, device, fwd_batch):
    """CE loss at each (sequence, position) in `items`, under `ablated_set`.
    One forward per sequence yields all its positions; sequences are batched."""
    ablator.set_ablated(ablated_set)
    seq_map = defaultdict(list)
    for idx, it in enumerate(items):
        seq_map[(it['batch_idx'], it['b'])].append((idx, it['s']))
    losses = np.zeros(len(items), dtype=np.float64)
    keys = list(seq_map.keys())
    with torch.no_grad():
        for start in range(0, len(keys), fwd_batch):
            chunk = keys[start:start + fwd_batch]
            ids = torch.stack([batches[bi]['input_ids'][b] for (bi, b) in chunk]).to(device)
            mask = torch.stack([batches[bi]['attention_mask'][b] for (bi, b) in chunk]).to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits  # [C,L,V]
            ci_list, s_list, item_list, tgt_list = [], [], [], []
            for ci, (bi, b) in enumerate(chunk):
                for (item_idx, s) in seq_map[(bi, b)]:
                    ci_list.append(ci); s_list.append(s); item_list.append(item_idx)
                    tgt_list.append(int(batches[bi]['input_ids'][b, s + 1].item()))
            sel = logits[ci_list, s_list].float()
            tgt = torch.tensor(tgt_list, device=device)
            nll = F.cross_entropy(sel, tgt, reduction='none').cpu().numpy()
            for k, item_idx in enumerate(item_list):
                losses[item_idx] = nll[k]
            del logits, sel
    ablator.clear()
    return losses


class BaselineCache:
    """Baseline (no-ablation) CE loss per (sequence, position) — pair-independent."""
    def __init__(self):
        self.cache: Dict[tuple, float] = {}

    def get(self, model, batches, items, ablator, device, fwd_batch):
        need = [it for it in items if (it['batch_idx'], it['b'], it['s']) not in self.cache]
        if need:
            vals = position_losses(model, batches, need, set(), ablator, device, fwd_batch)
            for it, v in zip(need, vals):
                self.cache[(it['batch_idx'], it['b'], it['s'])] = float(v)
        return np.array([self.cache[(it['batch_idx'], it['b'], it['s'])] for it in items])


def run_pairwise_ablation(model, ablator, batches, per_token_data, pairs,
                          num_tokens, device, pair_label, fwd_batch, baseline_cache):
    results = []
    for pidx, (A, B) in enumerate(pairs):
        both = [td for td in per_token_data if A in td['active'] and B in td['active']]
        if len(both) < MIN_POSITIONS:
            print(f"  [{pair_label}] ({A},{B}) skip — only {len(both)} both-active")
            results.append({'expert_a': int(A), 'expert_b': int(B), 'pair_label': pair_label,
                            'skipped': True, 'reason': f'insufficient_positions({len(both)})'})
            continue
        n_test = min(num_tokens, len(both))
        sel = np.random.choice(len(both), size=n_test, replace=False)
        items = [both[i] for i in sel]

        base = baseline_cache.get(model, batches, items, ablator, device, fwd_batch)
        la = position_losses(model, batches, items, {A}, ablator, device, fwd_batch)
        lb = position_losses(model, batches, items, {B}, ablator, device, fwd_batch)
        lab = position_losses(model, batches, items, {A, B}, ablator, device, fwd_batch)
        dA, dB, dAB = la - base, lb - base, lab - base
        inter = dAB - (dA + dB)

        mean_I, std_I, med_I = float(inter.mean()), float(inter.std()), float(np.median(inter))
        cls = ('complementary' if mean_I > INTERACTION_THRESHOLD
               else 'redundant' if mean_I < -INTERACTION_THRESHOLD else 'independent')
        try:
            w_stat, w_p = wilcoxon(inter)
        except ValueError:
            w_stat, w_p = 0.0, 1.0
        d = mean_I / std_I if std_I > 0 else 0.0
        results.append({
            'expert_a': int(A), 'expert_b': int(B), 'pair_label': pair_label, 'skipped': False,
            'num_positions_available': len(both), 'num_positions_tested': int(n_test),
            'mean_interaction': mean_I, 'std_interaction': std_I, 'median_interaction': med_I,
            'classification': cls, 'cohens_d': float(d),
            'wilcoxon_stat': float(w_stat), 'wilcoxon_pval': float(w_p),
            'frac_redundant': float((inter < -INTERACTION_THRESHOLD).mean()),
            'frac_independent': float((np.abs(inter) <= INTERACTION_THRESHOLD).mean()),
            'frac_complementary': float((inter > INTERACTION_THRESHOLD).mean()),
            'mean_delta_a': float(dA.mean()), 'mean_delta_b': float(dB.mean()),
            'mean_delta_ab': float(dAB.mean()),
        })
        sig = '***' if w_p < .001 else '**' if w_p < .01 else '*' if w_p < .05 else 'ns'
        print(f"  [{pair_label}] ({A:2d},{B:2d}) I={mean_I:+.5f}±{std_I:.5f} d={d:+.2f} "
              f"p={w_p:.3g}{sig} → {cls}  (n={n_test})")
    return results


# =====================================================================
# Specialization divergence (token-type profile JSD per pair)
# =====================================================================
def compute_specialization_divergence(pair_results, batches, per_token_data, tokenizer):
    print(f"\n[spec] profile divergence")

    def classify(tok):
        t = tok.strip()
        if not t:
            return 'whitespace'
        if t in {'.', ',', ';', ':', '!', '?', '-', '(', ')', '[', ']'}:
            return 'punctuation'
        if t.isdigit():
            return 'number'
        inner = t.lstrip('ĠĊ▁ ')
        if not inner:
            return 'whitespace'
        if inner[0].isupper():
            return 'capitalized'
        fw = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has',
              'had', 'do', 'does', 'did', 'will', 'would', 'in', 'on', 'at', 'to', 'for',
              'of', 'with', 'by', 'from', 'and', 'or', 'but', 'not', 'that', 'this', 'it',
              'he', 'she', 'they', 'we', 'you', 'who', 'what', 'which', 'if', 'then'}
        return 'function_word' if inner.lower() in fw else 'content_word'

    cats = ['content_word', 'function_word', 'punctuation', 'capitalized', 'number', 'whitespace']
    counts = defaultdict(lambda: defaultdict(int))
    for td in per_token_data:
        tid = int(batches[td['batch_idx']]['input_ids'][td['b'], td['s']].item())
        tt = classify(tokenizer.decode([tid]))
        for e in td['active']:
            counts[e][tt] += 1
    dist = {}
    for e in range(NUM_EXPERTS):
        v = np.array([counts[e].get(c, 0) for c in cats], dtype=float)
        dist[e] = v / v.sum() if v.sum() > 0 else np.ones(len(cats)) / len(cats)
    for pr in pair_results:
        if pr.get('skipped'):
            continue
        pr['specialization_jsd'] = float(jensenshannon(dist[pr['expert_a']], dist[pr['expert_b']]))
    return pair_results


def verify_ablation(model, ablator, batches, per_token_data, device):
    """Abort the run if ablation has no effect (broken hook)."""
    print("\n[verify] ablation effect...")
    td = per_token_data[0]
    items = [td]
    expert = sorted(td['active'])[0]
    base = position_losses(model, batches, items, set(), ablator, device, FWD_BATCH)[0]
    abl = position_losses(model, batches, items, {expert}, ablator, device, FWD_BATCH)[0]
    delta = abl - base
    print(f"  baseline={base:.6f}  ablated={abl:.6f}  Δ={delta:+.6f}")
    if abs(delta) < 1e-7:
        print("  ❌ zero-effect ablation — the routing-weight pre-hook is not firing. ABORTING.")
        return False
    print("  ✅ ablation produces a real effect")
    return True


# =====================================================================
# Consolidation (Bonferroni across the whole sweep) + depth figure
# =====================================================================
def consolidate(all_results, results_dir, alpha=0.05):
    tested = []
    for lr in all_results.values():
        for pr in lr['pair_results']:
            if not pr.get('skipped'):
                tested.append(pr)
    m = len(tested)
    for pr in tested:
        pr['wilcoxon_p_bonf'] = min(1.0, pr['wilcoxon_pval'] * m) if m else 1.0
        pr['significant_bonf'] = bool(pr['wilcoxon_p_bonf'] < alpha)
    out = {
        'config': {'model': MODEL_NAME, 'num_experts': NUM_EXPERTS, 'top_k': TOP_K,
                   'num_samples': NUM_SAMPLES, 'interaction_threshold': INTERACTION_THRESHOLD,
                   'bonferroni_m': m, 'alpha': alpha, 'seed': SEED},
        'layers': all_results,
    }
    (results_dir / ALL_JSON).write_text(json.dumps(out, indent=2, default=str))
    n_sig = sum(pr['significant_bonf'] for pr in tested)
    print(f"\n[consolidate] {m} pairs tested across {len(all_results)} layers; "
          f"{n_sig} significant after Bonferroni (m={m}). Wrote {results_dir / ALL_JSON}")
    return out


def make_depth_figure(all_results, results_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 150,
                         'savefig.dpi': 300, 'savefig.bbox': 'tight'})

    layers = sorted(int(k) for k in all_results)

    def frac(label, cls):
        out = []
        for L in layers:
            prs = [p for p in all_results[str(L)]['pair_results']
                   if not p.get('skipped') and p['pair_label'] == label]
            out.append(np.mean([p['classification'] == cls for p in prs]) if prs else np.nan)
        return np.array(out)

    def mean_I(label):
        out = []
        for L in layers:
            prs = [p for p in all_results[str(L)]['pair_results']
                   if not p.get('skipped') and p['pair_label'] == label]
            out.append(np.mean([p['mean_interaction'] for p in prs]) if prs else np.nan)
        return np.array(out)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Panel 1: fraction COMPLEMENTARY vs depth, high vs low control
    ax1.plot(layers, frac('high', 'complementary'), '-o', color='#e74c3c', lw=2, label='High-coact (complementary)')
    ax1.plot(layers, frac('low', 'complementary'), '--s', color='#c0a0a0', lw=1.6, label='Low-coact control (complementary)')
    ax1.plot(layers, frac('high', 'redundant'), '-o', color='#3498db', lw=2, label='High-coact (redundant)')
    ax1.set_xlabel('Layer'); ax1.set_ylabel('Fraction of pairs')
    ax1.set_title('Interaction type vs depth')
    ax1.set_xticks(layers); ax1.set_ylim(-0.03, 1.03); ax1.grid(alpha=0.3); ax1.legend(fontsize=8)

    # Panel 2: mean interaction term vs depth, high vs low + Bonferroni-sig count
    ax2.axhline(0, color='#888', lw=0.8, ls='--')
    ax2.plot(layers, mean_I('high'), '-o', color='#e74c3c', lw=2, label='High-coact')
    ax2.plot(layers, mean_I('low'), '--s', color='#c0a0a0', lw=1.6, label='Low-coact control')
    for L in layers:
        prs = [p for p in all_results[str(L)]['pair_results']
               if not p.get('skipped') and p['pair_label'] == 'high']
        nsig = sum(p.get('significant_bonf', False) for p in prs)
        if prs:
            ax2.annotate(f'{nsig}/{len(prs)}', (L, mean_I("high")[layers.index(L)]),
                         textcoords='offset points', xytext=(0, 7), ha='center',
                         fontsize=6.5, color='#e74c3c')
    ax2.set_xlabel('Layer'); ax2.set_ylabel('Mean interaction  I(A,B)  [nats]')
    ax2.set_title('Mean interaction vs depth\n(labels: Bonferroni-sig / tested high pairs)')
    ax2.set_xticks(layers); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)

    fig.suptitle('RQ2-B: Expert Interaction Across Depth', fontweight='bold', y=1.02)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(results_dir / f'rq2b_depth_summary.{ext}')
    plt.close()
    print(f"[figure] wrote rq2b_depth_summary.png/pdf")


# =====================================================================
# Main
# =====================================================================
def parse_layers(spec: str) -> List[int]:
    out = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-'); out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser(description='RQ2-B Expert Interaction Ablation (fixed + full sweep)')
    ap.add_argument('--layers', type=str, default='0-15', help='e.g. "0-15" or "7,15" (default: all 16)')
    ap.add_argument('--num-high-pairs', type=int, default=15)
    ap.add_argument('--num-low-pairs', type=int, default=10)
    ap.add_argument('--num-tokens', type=int, default=300)
    ap.add_argument('--fwd-batch', type=int, default=FWD_BATCH)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--quantize', action='store_true', help='use 4-bit (default: bf16)')
    ap.add_argument('--resume', action='store_true', help='skip layers already in rq2b_all.json')
    args = ap.parse_args()

    layers = parse_layers(args.layers)
    RESULTS_DIR.mkdir(exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("  CUDA unavailable → CPU"); device = 'cpu'
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    print("=" * 70)
    print("RQ2-B: Expert Interaction Ablation")
    print(f"  layers={layers}  high={args.num_high_pairs} low={args.num_low_pairs} "
          f"tokens/pair={args.num_tokens}  fwd_batch={args.fwd_batch}  device={device}")
    print("=" * 70)

    # resume: load existing consolidated results
    all_results: Dict[str, dict] = {}
    all_path = RESULTS_DIR / ALL_JSON
    if args.resume and all_path.exists():
        prev = json.loads(all_path.read_text())
        all_results = prev.get('layers', {})
        done = sorted(int(k) for k in all_results)
        print(f"  resume: {len(done)} layers already done {done}")

    model, tokenizer, batches = load_model_and_data(device, quantize=args.quantize)

    for layer_idx in layers:
        if args.resume and str(layer_idx) in all_results:
            print(f"\n### LAYER {layer_idx} — already done, skipping")
            continue
        print(f"\n{'#'*70}\n# LAYER {layer_idx}\n{'#'*70}")
        t0 = time.time()

        coact_norm, expert_counts, per_token_data = compute_coactivation_matrix(
            model, batches, layer_idx, device)
        pd.DataFrame(coact_norm, index=[f'E{i}' for i in range(NUM_EXPERTS)],
                     columns=[f'E{i}' for i in range(NUM_EXPERTS)]).to_csv(
            RESULTS_DIR / f'coactivation_matrix_layer{layer_idx}.csv')

        high, low = select_pairs(coact_norm, expert_counts,
                                 args.num_high_pairs, args.num_low_pairs)

        ablator = PairwiseAblator(model, layer_idx)
        ablator.register()
        if not verify_ablation(model, ablator, batches, per_token_data, device):
            ablator.remove(); sys.exit(1)

        baseline_cache = BaselineCache()
        print(f"\n[ablate] high pairs")
        hi = run_pairwise_ablation(model, ablator, batches, per_token_data, high,
                                   args.num_tokens, device, 'high', args.fwd_batch, baseline_cache)
        print(f"\n[ablate] low control pairs")
        lo = run_pairwise_ablation(model, ablator, batches, per_token_data, low,
                                   args.num_tokens, device, 'low', args.fwd_batch, baseline_cache)
        ablator.remove()

        pair_results = compute_specialization_divergence(hi + lo, batches, per_token_data, tokenizer)
        active = [r for r in pair_results if not r.get('skipped')]
        nR = sum(r['classification'] == 'redundant' for r in active)
        nI = sum(r['classification'] == 'independent' for r in active)
        nC = sum(r['classification'] == 'complementary' for r in active)
        elapsed = time.time() - t0

        all_results[str(layer_idx)] = {
            'layer_idx': layer_idx, 'elapsed_seconds': elapsed,
            'num_high_pairs': len(high), 'num_low_pairs': len(low),
            'num_tested': len(active), 'n_redundant': nR, 'n_independent': nI,
            'n_complementary': nC, 'expert_counts': expert_counts.tolist(),
            'pair_results': pair_results,
        }
        pd.DataFrame([{k: v for k, v in r.items()} for r in active]).to_csv(
            RESULTS_DIR / f'interaction_summary_layer{layer_idx}.csv', index=False)

        # incremental consolidated write (crash-safe)
        consolidate(all_results, RESULTS_DIR)
        print(f"\n  layer {layer_idx} done in {elapsed:.0f}s — "
              f"R={nR} I={nI} C={nC}")

    # final consolidation + figure
    consolidate(all_results, RESULTS_DIR)
    make_depth_figure(all_results, RESULTS_DIR)

    print(f"\n{'='*70}\nRQ2-B COMPLETE\n{'='*70}")
    for L in sorted(int(k) for k in all_results):
        lr = all_results[str(L)]
        print(f"  L{L:>2}: R={lr['n_redundant']} I={lr['n_independent']} C={lr['n_complementary']}")
    print(f"\n  → {RESULTS_DIR / ALL_JSON}")
    print(f"  → {RESULTS_DIR / 'rq2b_depth_summary.png'}")

    del model; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
