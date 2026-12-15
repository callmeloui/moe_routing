#!/usr/bin/env python3
"""
run_lexical_vs_contextual.py — Is routing driven by token identity or context?
==============================================================================
Run: python run_lexical_vs_contextual.py

For the same token appearing in different contexts, does the router make
the same expert selections (lexical routing) or different ones (contextual)?

Two analyses:
  A) Large-scale: For every token type appearing 20+ times in WikiText-2,
     compute the routing distribution across all occurrences, then measure
     how much variance comes from the token identity vs. the context.
  
  B) Minimal pairs: Curated sentences where ambiguous tokens appear in
     distinct syntactic/semantic roles. Direct test of context sensitivity.

Both analyses run across layers 0, 7, 8, 15.
No ablation. Inference only. ~8 hours total on M3 Pro (~2h per layer).

Output: ./olmoe_rq1_results/
  - rq1_results.json           (full results for all layers)
  - rq1_variance_decomp.png    (variance decomposition figure)
  - rq1_jsd_distribution.png   (JSD distributions by token type)
  - rq1_minimal_pairs.png      (minimal pair routing comparison)
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import json
import gc
import sys
import warnings
from pathlib import Path
from collections import defaultdict, Counter
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, spearmanr
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')

# ── Configuration ───────────────────────────────────────────────────
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
LAYERS_TO_TEST = list(range(16))   # all 16 layers by default; override with --layers
NUM_SAMPLES = 100
TOP_K = 8
NUM_EXPERTS = 64
MIN_OCCURRENCES = 20       # tokens must appear this many times
RESULTS_DIR = Path(__file__).parent / 'olmoe_rq1_results'
SEED = 42

# ── Minimal Pairs ──────────────────────────────────────────────────
MINIMAL_PAIRS = [
    ("train", "I took the train to London early in the morning.",
             "We need to train the new model on more data.",
             "noun (vehicle) vs verb (teach)"),
    ("model", "The fashion model walked down the runway at the show.",
              "The language model predicted the next token accurately.",
              "noun (person) vs noun (ML system)"),
    ("bank", "She walked along the river bank in the afternoon sun.",
             "I deposited money at the bank before lunch today.",
             "noun (riverbank) vs noun (financial)"),
    ("plant", "The power plant generates electricity for the whole city.",
              "I need to plant these flowers in the garden today.",
              "noun (facility) vs verb (gardening)"),
    ("run", "She went for a run in the park every single morning.",
            "Please run the experiment again with different parameters.",
            "noun (exercise) vs verb (execute)"),
    ("light", "The light in the room was dim and hard to read by.",
              "This bag is very light and easy to carry around here.",
              "noun (illumination) vs adjective (not heavy)"),
    ("present", "The present situation requires immediate and careful attention.",
                "She will present her findings at the conference tomorrow.",
                "adjective (current) vs verb (show)"),
    ("lead", "The lead singer performed an incredible song at the concert.",
             "Too much lead in drinking water is dangerous for children.",
             "noun (front position) vs noun (metal)"),
    ("watch", "I bought a new watch for my birthday last weekend.",
              "Please watch the children while I go to the store.",
              "noun (timepiece) vs verb (observe)"),
    ("fire", "The camp fire kept everyone warm during the cold night.",
             "The company had to fire several employees last quarter.",
             "noun (flames) vs verb (dismiss)"),
    ("that", "I know that she is coming to the meeting later today.",
             "The book that I read last week was absolutely wonderful.",
             "complementizer vs relative pronoun"),
    ("to", "I want to go to the store and buy some groceries.",
            "She gave the book to her friend as a birthday gift.",
            "infinitive marker vs preposition"),
    ("the", "The cat sat on the mat in the warm sunny room.",
            "The president announced the new policy this morning.",
            "determiner in both — stable control"),
    (".", "The experiment was successful. We published the results quickly.",
          "She ran five miles today. Tomorrow she will rest completely.",
          "sentence-final period — stable control"),
    (",", "However, the results were surprising, unexpected, and novel.",
          "Paris, the capital of France, is known for its cuisine.",
          "comma in both — stable control"),
]


def load_model_and_data(num_samples=NUM_SAMPLES):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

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

    print(f"\n[2] Loading WikiText-2")
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    texts = [t for t in dataset['text'] if len(t.strip()) > 50][:num_samples]
    print(f"  {len(texts)} samples")

    return model, tokenizer, texts


def capture_routing_for_layer(model, input_ids, attention_mask, layer_idx):
    moe_block = model.model.layers[layer_idx].mlp
    captured = []

    def pre_hook(module, args):
        hidden_states = args[0]
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        router_logits = module.gate(flat)
        if isinstance(router_logits, tuple):   # transformers 5.x: gate() returns (logits, ...)
            router_logits = router_logits[0]
        weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        top_weights, top_indices = torch.topk(weights, TOP_K, dim=-1)
        norm_topk = getattr(module, 'norm_topk_prob',
                            getattr(module, 'normalize_router_weights', True))  # renamed in 5.x
        if norm_topk:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        captured.append({
            'indices': top_indices.cpu().numpy(),
            'weights': top_weights.cpu().numpy(),
        })

    hook = moe_block.register_forward_pre_hook(pre_hook)
    with torch.no_grad():
        _ = model(input_ids=input_ids, attention_mask=attention_mask)
    hook.remove()

    return captured[0] if captured else None


def token_routing_to_distribution(indices, weights, num_experts=64):
    dist = np.zeros(num_experts)
    for idx, w in zip(indices, weights):
        dist[int(idx)] = float(w)
    return dist


def safe_jsd(d1, d2):
    d1_safe = np.array(d1, dtype=np.float64) + 1e-10
    d2_safe = np.array(d2, dtype=np.float64) + 1e-10
    d1_safe /= d1_safe.sum()
    d2_safe /= d2_safe.sum()
    val = jensenshannon(d1_safe, d2_safe)
    if np.isnan(val) or np.isinf(val):
        return 0.0
    return float(val)


def run_large_scale_analysis(model, tokenizer, texts, layers):
    print(f"\n{'='*70}")
    print("PART A: Large-Scale Routing Variance Decomposition")
    print(f"{'='*70}")

    print("\n  Tokenizing corpus...")
    all_token_positions = []

    for text_idx, text in enumerate(texts):
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
        ids = enc['input_ids'][0].numpy()
        for pos in range(len(ids)):
            all_token_positions.append((text_idx, pos, int(ids[pos])))

    token_counts = Counter(tp[2] for tp in all_token_positions)
    frequent_tokens = {tid for tid, count in token_counts.items() if count >= MIN_OCCURRENCES}
    print(f"  Total token positions: {len(all_token_positions)}")
    print(f"  Unique tokens with {MIN_OCCURRENCES}+ occurrences: {len(frequent_tokens)}")

    token_classes = {}
    for tid in frequent_tokens:
        token_str = tokenizer.decode([tid])
        t = token_str.strip()
        if not t:
            token_classes[tid] = 'whitespace'
        elif t in {'.', ',', ';', ':', '!', '?', '-', '(', ')', '"', "'"}:
            token_classes[tid] = 'punctuation'
        elif t.isdigit():
            token_classes[tid] = 'number'
        else:
            inner = t.lstrip('ĠĊ▁ ')
            function_words = {'the','a','an','is','are','was','were','be','been','have','has',
                            'had','do','does','did','will','would','could','should','may',
                            'might','can','in','on','at','to','for','of','with','by','from',
                            'as','and','or','but','not','that','this','it','he','she','they',
                            'we','you','my','your','his','their','who','what','which','if'}
            if inner.lower() in function_words:
                token_classes[tid] = 'function_word'
            else:
                token_classes[tid] = 'content_word'

    class_counts = Counter(token_classes.values())
    print(f"  Token classes: {dict(class_counts)}")

    results_per_layer = {}

    for layer_idx in layers:
        print(f"\n  --- Layer {layer_idx} ---")

        token_routing_dists = defaultdict(list)

        for text_idx, text in enumerate(tqdm(texts, desc=f"Layer {layer_idx} routing")):
            enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
            input_ids = enc['input_ids'].to(model.device)
            attention_mask = enc['attention_mask'].to(model.device)

            cap = capture_routing_for_layer(model, input_ids, attention_mask, layer_idx)
            if cap is None:
                continue

            ids = input_ids[0].cpu().numpy()
            seq_len = len(ids)

            for pos in range(seq_len):
                tid = int(ids[pos])
                if tid not in frequent_tokens:
                    continue
                if attention_mask[0, pos].item() == 0:
                    continue

                dist = token_routing_to_distribution(cap['indices'][pos], cap['weights'][pos])
                token_routing_dists[tid].append(dist)

        print(f"  Computing variance decomposition...")

        token_results = []
        all_within_vars = []
        all_between_vars = []

        all_dists = []
        for tid, dists in token_routing_dists.items():
            all_dists.extend(dists)
        grand_mean = np.mean(all_dists, axis=0) if all_dists else np.zeros(NUM_EXPERTS)

        for tid, dists in token_routing_dists.items():
            if len(dists) < MIN_OCCURRENCES:
                continue

            dists_array = np.array(dists)
            token_mean = dists_array.mean(axis=0)

            within_var = np.mean(np.var(dists_array, axis=0))

            jsd_sq = safe_jsd(token_mean, grand_mean) ** 2

            all_within_vars.append(within_var)
            all_between_vars.append(jsd_sq)

            n = len(dists)
            sample_n = min(n, 50)
            sample_idx = np.random.choice(n, sample_n, replace=False)
            jsds = []
            for i in range(sample_n):
                for j in range(i+1, sample_n):
                    jsds.append(safe_jsd(dists[sample_idx[i]], dists[sample_idx[j]]))

            mean_within_jsd = float(np.nanmean(jsds)) if jsds else 0.0

            token_mean_safe = token_mean + 1e-10
            token_mean_safe /= token_mean_safe.sum()
            routing_entropy = float(entropy(token_mean_safe))

            effective_experts = int(np.sum(token_mean > 0.05))

            token_str = tokenizer.decode([tid])
            token_results.append({
                'token_id': int(tid),
                'token_str': token_str.strip()[:20],
                'token_class': token_classes.get(tid, 'unknown'),
                'num_occurrences': len(dists),
                'within_variance': float(within_var),
                'between_jsd': float(jsd_sq),
                'mean_within_jsd': mean_within_jsd,
                'routing_entropy': routing_entropy,
                'effective_experts': effective_experts,
            })

        mean_within = float(np.nanmean(all_within_vars)) if all_within_vars else 0
        mean_between = float(np.nanmean(all_between_vars)) if all_between_vars else 0
        total_var = mean_within + mean_between
        lexicality = 1 - (mean_within / total_var) if total_var > 0 else 0

        class_lexicality = {}
        for cls in set(token_classes.values()):
            cls_tokens = [r for r in token_results if r['token_class'] == cls]
            if not cls_tokens:
                continue
            cls_within = float(np.nanmean([r['within_variance'] for r in cls_tokens]))
            cls_jsd = float(np.nanmean([r['mean_within_jsd'] for r in cls_tokens]))
            cls_entropy = float(np.nanmean([r['routing_entropy'] for r in cls_tokens]))
            class_lexicality[cls] = {
                'count': len(cls_tokens),
                'mean_within_var': cls_within,
                'mean_within_jsd': cls_jsd,
                'mean_routing_entropy': cls_entropy,
            }

        results_per_layer[layer_idx] = {
            'num_tokens_analyzed': len(token_results),
            'mean_within_variance': mean_within,
            'mean_between_variance': mean_between,
            'lexicality_score': float(lexicality),
            'class_analysis': class_lexicality,
            'token_results': sorted(token_results, key=lambda x: x['mean_within_jsd'], reverse=True),
        }

        print(f"    Tokens analyzed: {len(token_results)}")
        print(f"    Mean within-token variance: {mean_within:.6f}")
        print(f"    Mean between-token JSD²:    {mean_between:.6f}")
        print(f"    Lexicality score:           {lexicality:.3f}")
        print(f"    Per-class mean within-JSD:")
        for cls, stats in sorted(class_lexicality.items(), key=lambda x: x[1]['mean_within_jsd']):
            print(f"      {cls:>15}: JSD={stats['mean_within_jsd']:.4f} (n={stats['count']})")

    return results_per_layer


def run_minimal_pairs(model, tokenizer, layers):
    print(f"\n{'='*70}")
    print("PART B: Minimal Pair Routing Comparison")
    print(f"{'='*70}")

    pair_results = {}

    for layer_idx in layers:
        print(f"\n  --- Layer {layer_idx} ---")
        layer_pairs = []

        for target, sent_a, sent_b, description in MINIMAL_PAIRS:
            enc_a = tokenizer(sent_a, return_tensors='pt', truncation=True, max_length=128)
            enc_b = tokenizer(sent_b, return_tensors='pt', truncation=True, max_length=128)

            ids_a = enc_a['input_ids'][0].numpy()
            ids_b = enc_b['input_ids'][0].numpy()

            target_enc = tokenizer.encode(target, add_special_tokens=False)
            target_enc_space = tokenizer.encode(" " + target, add_special_tokens=False)

            def find_target(ids, target_ids):
                for i in range(len(ids)):
                    if ids[i] in target_ids:
                        return i
                return None

            all_target_ids = set(target_enc + target_enc_space)
            pos_a = find_target(ids_a, all_target_ids)
            pos_b = find_target(ids_b, all_target_ids)

            if pos_a is None or pos_b is None:
                layer_pairs.append({
                    'target': target,
                    'description': description,
                    'status': 'target_not_found',
                    'jsd': None,
                })
                continue

            cap_a = capture_routing_for_layer(
                model, enc_a['input_ids'].to(model.device),
                enc_a['attention_mask'].to(model.device), layer_idx)
            cap_b = capture_routing_for_layer(
                model, enc_b['input_ids'].to(model.device),
                enc_b['attention_mask'].to(model.device), layer_idx)

            if cap_a is None or cap_b is None:
                continue

            dist_a = token_routing_to_distribution(cap_a['indices'][pos_a], cap_a['weights'][pos_a])
            dist_b = token_routing_to_distribution(cap_b['indices'][pos_b], cap_b['weights'][pos_b])

            jsd = safe_jsd(dist_a, dist_b)

            experts_a = set(cap_a['indices'][pos_a].tolist())
            experts_b = set(cap_b['indices'][pos_b].tolist())
            overlap = len(experts_a & experts_b)

            layer_pairs.append({
                'target': target,
                'description': description,
                'status': 'ok',
                'jsd': jsd,
                'expert_overlap': overlap,
                'experts_a': sorted(list(experts_a)),
                'experts_b': sorted(list(experts_b)),
                'shared_experts': sorted(list(experts_a & experts_b)),
            })

        pair_results[layer_idx] = layer_pairs

        print(f"    {'Target':>10} {'JSD':>8} {'Overlap':>8} {'Type':>30}")
        for p in sorted(layer_pairs, key=lambda x: x.get('jsd', 0) or 0, reverse=True):
            if p['status'] != 'ok':
                print(f"    {p['target']:>10} {'N/A':>8} {'N/A':>8} {p['description']:>30}")
            else:
                print(f"    {p['target']:>10} {p['jsd']:8.4f} {p['expert_overlap']:>5}/8   {p['description']:>30}")

    return pair_results


def make_figures(large_scale, minimal_pairs, results_dir):
    """Single depth-sweep figure (one PNG): lexicality line, per-class within-JSD
    lines, and a target x layer minimal-pair JSD heatmap."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 150, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    })

    layers = sorted(large_scale.keys())
    classes = ['punctuation', 'function_word', 'content_word']
    colors = {'punctuation': '#2ecc71', 'function_word': '#3498db', 'content_word': '#e74c3c'}

    fig = plt.figure(figsize=(16, 5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    fig.suptitle('RQ1: Lexical vs Contextual Routing (full layer sweep)',
                 fontweight='bold', y=1.03)

    # Panel 1 - lexicality score vs depth
    ax = fig.add_subplot(gs[0, 0])
    lex = [large_scale[l]['lexicality_score'] for l in layers]
    ax.plot(layers, lex, '-o', color='#2c3e50', lw=2, ms=5)
    ax.set_xlabel('Layer'); ax.set_ylabel('Lexicality score')
    ax.set_title('Lexicality by depth\n(1 = lexical, 0 = contextual)')
    ax.set_ylim(0, 1); ax.set_xticks(layers); ax.grid(alpha=0.3)

    # Panel 2 - within-token JSD by class vs depth
    ax = fig.add_subplot(gs[0, 1])
    for cls in classes:
        vals = [large_scale[l].get('class_analysis', {}).get(cls, {}).get('mean_within_jsd', np.nan)
                for l in layers]
        ax.plot(layers, vals, '-o', color=colors[cls], lw=2, ms=4, label=cls)
    ax.set_xlabel('Layer'); ax.set_ylabel('Mean within-token JSD')
    ax.set_title('Routing variability by class\n(higher = more contextual)')
    ax.set_xticks(layers); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 3 - minimal-pair JSD heatmap (targets x layers)
    ax = fig.add_subplot(gs[0, 2])
    drew_heatmap = False
    if minimal_pairs and layers:
        base = minimal_pairs.get(layers[0], [])
        targets = [p['target'] for p in base]
        is_ctrl = ['stable control' in p['description'] for p in base]
        # non-controls first, controls (stable) at the bottom
        order = [i for i in range(len(targets)) if not is_ctrl[i]] + \
                [i for i in range(len(targets)) if is_ctrl[i]]
        tlabels = [targets[i] + (' *' if is_ctrl[i] else '') for i in order]
        M = np.full((len(order), len(layers)), np.nan)
        for li, l in enumerate(layers):
            pr = {p['target']: p for p in minimal_pairs.get(l, [])}
            for ri, oi in enumerate(order):
                p = pr.get(targets[oi])
                if p and p.get('status') == 'ok' and p.get('jsd') is not None:
                    M[ri, li] = p['jsd']
        if np.isfinite(M).any():
            vmax = float(np.nanmax(M))
            im = ax.imshow(M, aspect='auto', cmap='magma', vmin=0, vmax=vmax if vmax > 0 else 1)
            ax.set_xticks(range(len(layers))); ax.set_xticklabels(layers)
            ax.set_yticks(range(len(tlabels))); ax.set_yticklabels(tlabels, fontsize=8)
            ax.set_xlabel('Layer')
            ax.set_title('Minimal-pair JSD\n(* = stable control)')
            fig.colorbar(im, ax=ax, label='JSD', fraction=0.046, pad=0.04)
            drew_heatmap = True
    if not drew_heatmap:
        ax.axis('off')

    plt.tight_layout()
    fp = results_dir / 'rq1_summary.png'
    fig.savefig(fp)
    plt.close()
    print(f"  Saved figure {fp}")


def main():
    parser = argparse.ArgumentParser(
        description="RQ1: Lexical vs Contextual Routing (full layer sweep)")
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(16)),
                        help="Layer indices to analyze (default: all 16)")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES,
                        help=f"WikiText-2 samples (default: {NUM_SAMPLES})")
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("RQ1: LEXICAL vs CONTEXTUAL ROUTING")
    print(f"Layers: {args.layers}  Samples: {args.num_samples}  Device: {DEVICE}")
    print("=" * 70)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, tokenizer, texts = load_model_and_data(args.num_samples)

    large_scale = run_large_scale_analysis(model, tokenizer, texts, args.layers)
    minimal_pairs = run_minimal_pairs(model, tokenizer, args.layers)

    # Single consolidated output file: all layers in one rq1_results.json
    results = {
        'config': {
            'layers': args.layers, 'num_samples': args.num_samples,
            'model': MODEL_NAME, 'device': DEVICE, 'dtype': str(DTYPE), 'seed': args.seed,
        },
        'large_scale': {},
        'minimal_pairs': {},
    }
    for l in args.layers:
        if l in large_scale:
            ls = large_scale[l].copy()
            ls['token_results'] = ls['token_results'][:100]
            results['large_scale'][str(l)] = ls
        if l in minimal_pairs:
            results['minimal_pairs'][str(l)] = minimal_pairs[l]

    out = results_dir / 'rq1_results.json'
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved {out}")

    print(f"\nGenerating figure...")
    make_figures(large_scale, minimal_pairs, results_dir)

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for l in args.layers:
        if l in large_scale:
            ls = large_scale[l]
            print(f"  Layer {l:>2}: lexicality={ls['lexicality_score']:.3f}, "
                  f"within_var={ls['mean_within_variance']:.6f}, "
                  f"between_var={ls['mean_between_variance']:.6f}")

    print(f"\nDONE")
    del model
    gc.collect()


if __name__ == '__main__':
    main()
