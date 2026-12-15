#!/usr/bin/env python3
"""
run_linguistic_specialization.py  -  RQ3: Do Experts Specialize by Linguistic Function?
=======================================================================================
Designed for: Windows + RTX 3090 (24GB VRAM), OLMoE-1B-7B-0924 in fp16

Four phases (run individually or together):
  python run_linguistic_specialization.py --phase all          # everything
  python run_linguistic_specialization.py --phase annotate      # Phase 1: corpus prep + spaCy
  python run_linguistic_specialization.py --phase capture       # Phase 2: routing capture
  python run_linguistic_specialization.py --phase analyze       # Phase 3: specialization analysis
  python run_linguistic_specialization.py --phase ablate        # Phase 4: selective ablation

Options:
  --layers 8            # single layer (default)
  --layers 0 7 8 15     # multiple layers
  --num-samples 200     # number of WikiText samples (default 200)
  --ablation-tokens 200 # tokens per category for ablation (default 200)
  --results-dir ./rq3_results
  --seed 42

Reuses infrastructure patterns from run_experiments.py (routing capture,
ablation hooks on individual OlmoeMLP modules, post-softmax weight capture).

Corpus: WikiText-2 (close to training distribution, same as RQ1).
Annotation: spaCy en_core_web_sm  -  all linguistic categories derived from
a single pipeline on naturalistic text.

Dependencies:
  pip install torch transformers datasets spacy scipy scikit-learn matplotlib seaborn
  python -m spacy download en_core_web_sm
"""

import argparse
import json
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Windows compatibility
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")

# ====================================================================
# CONFIGURATION
# ====================================================================

MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
TOP_K = 8
NUM_EXPERTS = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ====================================================================
# LINGUISTIC CATEGORY DEFINITIONS
# ====================================================================

# We define 6 categories from spaCy annotations.
# Every token gets exactly one category (priority order handles overlaps).

CATEGORY_DEFINITIONS = {
    "punctuation": {
        "description": "Punctuation tokens (PUNCT POS tag)",
        "pos_tags": {"PUNCT"},
        "priority": 1,  # highest priority
    },
    "function_word": {
        "description": "Determiners, prepositions, conjunctions, auxiliaries",
        "pos_tags": {"DET", "ADP", "CCONJ", "SCONJ", "AUX", "PART"},
        "priority": 2,
    },
    "named_entity": {
        "description": "Tokens inside spaCy NER spans (any entity type)",
        "pos_tags": set(),  # determined by NER, not POS
        "priority": 3,
    },
    "numeric": {
        "description": "Number tokens (NUM POS tag)",
        "pos_tags": {"NUM"},
        "priority": 4,
    },
    "syntactic_head": {
        "description": "Tokens with ROOT, nsubj, or dobj dependency relations",
        "pos_tags": set(),  # determined by dep label
        "dep_labels": {"ROOT", "nsubj", "nsubjpass", "dobj", "obj"},
        "priority": 5,
    },
    "content_word": {
        "description": "Nouns, verbs, adjectives, adverbs not in above categories",
        "pos_tags": {"NOUN", "VERB", "ADJ", "ADV", "PROPN"},
        "priority": 6,  # catch-all for remaining content
    },
}

# Fallback for tokens that don't match any category
FALLBACK_CATEGORY = "other"

ALL_CATEGORIES = list(CATEGORY_DEFINITIONS.keys()) + [FALLBACK_CATEGORY]


def assign_category(pos: str, dep: str, ent_type: str) -> str:
    """
    Assign a single linguistic category to a token based on spaCy annotations.
    Uses priority ordering  -  first match wins.
    """
    # Priority 1: Punctuation
    if pos in CATEGORY_DEFINITIONS["punctuation"]["pos_tags"]:
        return "punctuation"

    # Priority 2: Function words
    if pos in CATEGORY_DEFINITIONS["function_word"]["pos_tags"]:
        return "function_word"

    # Priority 3: Named entities (any NER tag present)
    if ent_type and ent_type != "NONE" and ent_type != "":
        return "named_entity"

    # Priority 4: Numeric
    if pos in CATEGORY_DEFINITIONS["numeric"]["pos_tags"]:
        return "numeric"

    # Priority 5: Syntactic heads (by dependency label)
    if dep in CATEGORY_DEFINITIONS["syntactic_head"].get("dep_labels", set()):
        return "syntactic_head"

    # Priority 6: Content words
    if pos in CATEGORY_DEFINITIONS["content_word"]["pos_tags"]:
        return "content_word"

    return FALLBACK_CATEGORY


# ====================================================================
# PHASE 1: CORPUS PREPARATION + SPACY ANNOTATION
# ====================================================================

def load_corpus(num_samples: int) -> List[str]:
    """Load WikiText-2 validation set texts."""
    from datasets import load_dataset

    print(f"  Loading WikiText-2 (validation split, {num_samples} samples)...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    texts = [t for t in ds["text"] if len(t.strip()) > 50]
    texts = texts[:num_samples]
    print(f"  Got {len(texts)} texts ({sum(len(t) for t in texts):,} chars total)")
    return texts


def align_subwords_to_spacy(
    text: str, tokenizer, nlp
) -> List[Dict]:
    """
    Align OLMoE subword tokens to spaCy word-level annotations.

    Returns one dict per subword token with:
      - token_id, token_text
      - pos, tag, dep, dep_depth, ent_type
      - is_word_initial
      - sentence_position (relative 0-1)
      - linguistic_category (assigned by priority rules)

    Uses character-offset alignment (same approach as RQ1 experiment).
    Improved: searches range [start, end) for a matching spaCy word
    instead of only checking the start character. Falls back to nearest
    word if no direct match found.
    """
    doc = nlp(text)
    encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoding["offset_mapping"]
    input_ids = encoding["input_ids"]

    # Build char-->word index
    char_to_word = [None] * (len(text) + 1)
    for word in doc:
        for ci in range(word.idx, word.idx + len(word.text)):
            if ci < len(char_to_word):
                char_to_word[ci] = word

    # Build char-->entity mapping
    char_to_ent = [""] * (len(text) + 1)
    for ent in doc.ents:
        for ci in range(ent.start_char, ent.end_char):
            if ci < len(char_to_ent):
                char_to_ent[ci] = ent.label_

    # Build sorted list of word start positions for nearest-word fallback
    word_starts = [(w.idx, w) for w in doc if w.pos_ != "SPACE"]
    word_starts.sort(key=lambda x: x[0])

    def find_nearest_word(pos: int):
        """Find the nearest spaCy word to character position pos."""
        if not word_starts:
            return None
        # Binary search for nearest
        import bisect
        idx = bisect.bisect_left([ws[0] for ws in word_starts], pos)
        candidates = []
        if idx < len(word_starts):
            candidates.append(word_starts[idx])
        if idx > 0:
            candidates.append(word_starts[idx - 1])
        return min(candidates, key=lambda x: abs(x[0] - pos))[1]

    features = []

    for idx, (start, end) in enumerate(offsets):
        feat = {
            "token_id": input_ids[idx],
            "token_text": tokenizer.decode([input_ids[idx]]),
            "char_start": start,
            "char_end": end,
        }

        # Try to find spaCy word: check all chars in [start, end)
        word = None
        for ci in range(start, min(end, len(char_to_word))):
            if char_to_word[ci] is not None:
                word = char_to_word[ci]
                break

        # If still None (e.g. whitespace-only token), try nearest word
        if word is None and start < len(text):
            word = find_nearest_word(start)

        if word is not None and word.pos_ != "SPACE":
            feat["pos"] = word.pos_
            feat["tag"] = word.tag_
            feat["dep"] = word.dep_
            feat["dep_depth"] = _dep_depth(word)
            feat["ent_type"] = ""
            # Check entity across the token span
            for ci in range(start, min(end, len(char_to_ent))):
                if char_to_ent[ci]:
                    feat["ent_type"] = char_to_ent[ci]
                    break
            feat["is_word_initial"] = start == word.idx
            feat["word_text"] = word.text

            # Sentence-relative position (0.0 = start, 1.0 = end)
            sent = word.sent
            sent_len = len(sent)
            word_pos_in_sent = word.i - sent.start
            feat["sentence_position"] = word_pos_in_sent / max(sent_len - 1, 1)
        else:
            feat["pos"] = "SPACE"
            feat["tag"] = "SP"
            feat["dep"] = "space"
            feat["dep_depth"] = 0
            feat["ent_type"] = ""
            feat["is_word_initial"] = True
            feat["word_text"] = ""
            feat["sentence_position"] = 0.0

        # Assign linguistic category
        feat["category"] = assign_category(
            feat["pos"], feat["dep"], feat["ent_type"]
        )

        features.append(feat)

    return features


def _dep_depth(token) -> int:
    """Depth in dependency tree (root = 0)."""
    depth = 0
    current = token
    while current.head != current:
        depth += 1
        current = current.head
        if depth > 50:
            break
    return depth


def run_phase1_annotate(texts: List[str], tokenizer, results_dir: Path) -> List[Dict]:
    """
    Phase 1: Annotate all tokens in the corpus with linguistic categories.
    Saves annotation data for reproducibility.
    """
    import spacy

    print("\n" + "=" * 70)
    print("PHASE 1: Corpus Annotation")
    print("=" * 70)

    nlp = spacy.load("en_core_web_sm")
    print(f"  spaCy model: en_core_web_sm")

    all_features = []
    text_boundaries = []  # (start_idx, end_idx) per text for tokenization alignment

    global_idx = 0
    for text_idx, text in enumerate(texts):
        if text_idx % 50 == 0:
            print(f"  Annotating text {text_idx}/{len(texts)}...")

        feats = align_subwords_to_spacy(text, tokenizer, nlp)

        # Add global index and text_idx
        for f in feats:
            f["global_idx"] = global_idx
            f["text_idx"] = text_idx
            global_idx += 1

        text_boundaries.append((global_idx - len(feats), global_idx))
        all_features.extend(feats)

    # Category distribution
    cat_counts = Counter(f["category"] for f in all_features)
    print(f"\n  Total tokens annotated: {len(all_features)}")
    print(f"  Category distribution:")
    for cat in ALL_CATEGORIES:
        count = cat_counts.get(cat, 0)
        pct = 100.0 * count / len(all_features) if all_features else 0
        print(f"    {cat:20s}: {count:6d} ({pct:5.1f}%)")

    # Save annotations
    anno_path = results_dir / "annotations.json"
    # Save lightweight version (no full feature dicts  -  just what we need)
    save_data = {
        "n_tokens": len(all_features),
        "n_texts": len(texts),
        "category_counts": dict(cat_counts),
        "text_boundaries": text_boundaries,
        "tokens": [
            {
                "global_idx": f["global_idx"],
                "text_idx": f["text_idx"],
                "token_id": f["token_id"],
                "token_text": f["token_text"],
                "pos": f["pos"],
                "dep": f["dep"],
                "ent_type": f["ent_type"],
                "category": f["category"],
                "is_word_initial": f["is_word_initial"],
                "sentence_position": f["sentence_position"],
            }
            for f in all_features
        ],
    }

    with open(anno_path, "w", encoding="utf-8") as fh:
        json.dump(save_data, fh, indent=1)
    print(f"  Saved annotations to {anno_path} ({anno_path.stat().st_size / 1e6:.1f} MB)")

    return all_features


# ====================================================================
# PHASE 2: ROUTING CAPTURE
# ====================================================================

def tokenize_corpus(texts: List[str], tokenizer, max_length: int = 512) -> List[Dict]:
    """Tokenize texts into batches for model inference.

    IMPORTANT: Uses add_special_tokens=False to match the annotation
    alignment in align_subwords_to_spacy. This ensures token index N
    in the routing capture corresponds to annotation index N.
    """
    batches = []
    for text in texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        )
        batches.append(enc)
    return batches


def run_phase2_capture(
    model, tokenizer, texts: List[str], layer_idx: int, results_dir: Path
) -> Dict:
    """
    Phase 2: Capture per-token routing decisions at the target layer.

    Uses the post-softmax, renormalized routing weights (matching
    run_experiments.py infrastructure). Hooks the MoE block pre-forward
    and replicates the exact routing logic from OLMoE source.
    """
    print(f"\n{'=' * 70}")
    print(f"PHASE 2: Routing Capture (Layer {layer_idx})")
    print("=" * 70)

    moe_block = model.model.layers[layer_idx].mlp

    all_routing_indices = []
    all_routing_weights = []
    all_token_ids = []
    all_attention_masks = []

    captured_data = []

    def moe_pre_hook(module, args):
        """
        Capture routing by intercepting MoE block input and replicating
        the exact routing computation from OLMoE source code:
            router_logits = gate(hidden)
            routing_weights = softmax(router_logits, dim=1)
            top_weights, top_indices = topk(routing_weights, TOP_K)
            if norm_topk_prob:
                top_weights /= top_weights.sum(dim=-1, keepdim=True)
        """
        hidden_states = args[0]
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat_hidden = hidden_states.view(-1, hidden_dim)

        router_logits = module.gate(flat_hidden)
        if isinstance(router_logits, tuple):
            router_logits = router_logits[0]
        routing_weights_full = F.softmax(router_logits, dim=1, dtype=torch.float)
        top_weights, top_indices = torch.topk(routing_weights_full, TOP_K, dim=-1)

        norm_topk = getattr(module, 'norm_topk_prob', getattr(module, 'normalize_router_weights', True))
        if norm_topk:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)

        captured_data.append({
            "indices": top_indices.detach().cpu().numpy(),
            "weights": top_weights.detach().cpu().numpy(),
        })

    hook = moe_block.register_forward_pre_hook(moe_pre_hook)

    batches = tokenize_corpus(texts, tokenizer)
    n_total = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(batches):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            captured_data.clear()
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

            if not captured_data:
                continue

            cap = captured_data[0]
            bs, sl = input_ids.shape
            flat_ids = input_ids.view(-1).cpu().numpy()
            flat_mask = attention_mask.view(-1).cpu().numpy()

            for flat_idx in range(bs * sl):
                all_routing_indices.append(cap["indices"][flat_idx])
                all_routing_weights.append(cap["weights"][flat_idx])
                all_token_ids.append(int(flat_ids[flat_idx]))
                all_attention_masks.append(int(flat_mask[flat_idx]))

            n_total += bs * sl

            if (batch_idx + 1) % 50 == 0:
                print(f"  Processed {batch_idx + 1}/{len(batches)} batches ({n_total:,} tokens)")

    hook.remove()

    n_real = sum(all_attention_masks)
    print(f"  Captured {len(all_routing_indices):,} token positions ({n_real:,} non-padding)")

    # Save routing data
    routing_data = {
        "layer": layer_idx,
        "n_tokens": len(all_routing_indices),
        "n_real_tokens": n_real,
        "indices": [r.tolist() for r in all_routing_indices],
        "weights": [r.tolist() for r in all_routing_weights],
        "token_ids": all_token_ids,
        "masks": all_attention_masks,
    }

    routing_path = results_dir / f"routing_layer{layer_idx}.json"
    with open(routing_path, "w") as fh:
        json.dump(routing_data, fh)
    print(f"  Saved routing data to {routing_path} ({routing_path.stat().st_size / 1e6:.1f} MB)")

    return routing_data


# ====================================================================
# PHASE 3: SPECIALIZATION ANALYSIS
# ====================================================================

def run_phase3_analyze(
    annotations: List[Dict],
    routing_data: Dict,
    layer_idx: int,
    results_dir: Path,
) -> Dict:
    """
    Phase 3: Analyze whether experts route preferentially by linguistic category.

    Computes:
      - Per-expert activation rate per category
      - Chi-squared test of independence (expert x category)
      - Cramer's V (effect size)
      - Per-expert specialization score (Gini of category vector)
      - Hierarchical clustering of experts by function profile
    """
    print(f"\n{'=' * 70}")
    print(f"PHASE 3: Specialization Analysis (Layer {layer_idx})")
    print("=" * 70)

    masks = routing_data["masks"]
    indices_list = routing_data["indices"]
    weights_list = routing_data["weights"]

    # Match annotations to routing data (both ordered by corpus position)
    n_anno = len(annotations)
    n_routing = len(indices_list)

    if n_anno != n_routing:
        print(f"  WARNING: annotation count ({n_anno}) != routing count ({n_routing})")
        print(f"  Using min of both: {min(n_anno, n_routing)}")
    n_use = min(n_anno, n_routing)

    # -- Build contingency data --
    # For each token, record which experts were selected and the token's category
    category_to_idx = {c: i for i, c in enumerate(ALL_CATEGORIES)}
    n_categories = len(ALL_CATEGORIES)

    # Activation count matrix: [expert, category]
    activation_counts = np.zeros((NUM_EXPERTS, n_categories), dtype=np.int64)
    # Weighted activation matrix: [expert, category] (sum of routing weights)
    weighted_activation = np.zeros((NUM_EXPERTS, n_categories), dtype=np.float64)
    # Category token counts
    category_token_counts = np.zeros(n_categories, dtype=np.int64)
    # Global expert activation counts
    expert_total_counts = np.zeros(NUM_EXPERTS, dtype=np.int64)

    n_used = 0
    for i in range(n_use):
        if not masks[i]:
            continue  # skip padding

        cat = annotations[i]["category"]
        cat_idx = category_to_idx.get(cat, category_to_idx[FALLBACK_CATEGORY])

        top_experts = indices_list[i]
        top_weights = weights_list[i]

        # Handle both list and numpy array formats
        if isinstance(top_experts, list):
            experts = top_experts
            weights = top_weights
        else:
            experts = top_experts.tolist() if hasattr(top_experts, "tolist") else list(top_experts)
            weights = top_weights.tolist() if hasattr(top_weights, "tolist") else list(top_weights)

        category_token_counts[cat_idx] += 1
        for e, w in zip(experts, weights):
            activation_counts[e, cat_idx] += 1
            weighted_activation[e, cat_idx] += w
            expert_total_counts[e] += 1

        n_used += 1

    print(f"  Analyzed {n_used:,} real tokens across {n_categories} categories")

    # -- Chi-squared test of independence --
    # Contingency table: experts x categories (activation counts)
    # Exclude "other" category if it's tiny
    active_cats = [i for i in range(n_categories) if category_token_counts[i] >= 20]
    active_cat_names = [ALL_CATEGORIES[i] for i in active_cats]
    contingency = activation_counts[:, active_cats]

    # Remove experts with zero total activations (shouldn't happen, but safety)
    active_experts = np.where(contingency.sum(axis=1) > 0)[0]
    contingency_filtered = contingency[active_experts, :]

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency_filtered)
    n_obs = contingency_filtered.sum()
    k = min(contingency_filtered.shape)
    cramers_v = np.sqrt(chi2 / (n_obs * (k - 1))) if n_obs > 0 and k > 1 else 0.0

    print(f"\n  -- Global Chi-Squared Test --")
    print(f"  chi2 = {chi2:,.1f}  (dof={dof})")
    print(f"  p  = {p_value:.2e}")
    print(f"  Cramer's V = {cramers_v:.4f}")
    print(f"  Categories used: {active_cat_names}")
    print(f"  Active experts: {len(active_experts)}")

    # -- Per-expert specialization profiles --
    # Normalize: for each expert, compute activation rate per category
    # relative to how many tokens of that category exist
    # activation_rate[e, c] = (count of cat-c tokens where e is active) / (total cat-c tokens)
    activation_rate = np.zeros((NUM_EXPERTS, n_categories), dtype=np.float64)
    for e in range(NUM_EXPERTS):
        for c in range(n_categories):
            if category_token_counts[c] > 0:
                activation_rate[e, c] = activation_counts[e, c] / category_token_counts[c]

    # Specialization score per expert: Gini coefficient of activation rate vector
    # High Gini = concentrated on few categories = more specialized
    expert_specialization = {}
    for e in range(NUM_EXPERTS):
        rates = activation_rate[e, active_cats]
        if rates.sum() > 0:
            # Normalize to proportions
            proportions = rates / rates.sum()
            # Gini coefficient
            n = len(proportions)
            sorted_p = np.sort(proportions)
            index = np.arange(1, n + 1)
            gini = (2 * np.sum(index * sorted_p) - (n + 1) * np.sum(sorted_p)) / (
                n * np.sum(sorted_p)
            ) if np.sum(sorted_p) > 0 else 0.0
            expert_specialization[e] = {
                "gini": float(gini),
                "profile": {ALL_CATEGORIES[c]: float(activation_rate[e, c]) for c in active_cats},
                "total_activations": int(expert_total_counts[e]),
            }

    # Top specialists
    sorted_by_gini = sorted(expert_specialization.items(), key=lambda x: -x[1]["gini"])

    print(f"\n  -- Top 10 Most Specialized Experts (by Gini) --")
    for e, info in sorted_by_gini[:10]:
        top_cat = max(info["profile"], key=info["profile"].get)
        top_rate = info["profile"][top_cat]
        base_rate = TOP_K / NUM_EXPERTS  # expected if uniform: 8/64 = 0.125
        enrichment = top_rate / base_rate if base_rate > 0 else 0
        print(
            f"  Expert {e:2d}: Gini={info['gini']:.3f}  "
            f"Top={top_cat} (rate={top_rate:.3f}, {enrichment:.1f}x base)  "
            f"Total acts={info['total_activations']}"
        )

    # -- Per-expert, per-category enrichment test --
    # For each expertxcategory pair, test if activation rate differs from
    # the expert's overall rate (binomial test or chi2 per expert)
    print(f"\n  -- Significant Expert-Category Associations --")
    print(f"  (Bonferroni-corrected alpha = 0.05 / {NUM_EXPERTS * len(active_cats)})")

    alpha_corrected = 0.05 / (NUM_EXPERTS * len(active_cats))
    significant_pairs = []

    for e in range(NUM_EXPERTS):
        if expert_total_counts[e] == 0:
            continue
        overall_rate = expert_total_counts[e] / n_used  # base rate for this expert

        for ci, c in enumerate(active_cats):
            if category_token_counts[c] < 20:
                continue

            observed = activation_counts[e, c]
            expected_count = overall_rate * category_token_counts[c] * TOP_K
            # This is the expected number of times expert e appears in top-8
            # for category c tokens, assuming independence

            if expected_count < 5:
                continue

            # One-sample chi-squared (observed vs expected)
            # or equivalently, z-test for proportion
            n_trials = int(category_token_counts[c])
            # Under null: P(expert e active | category c) = P(expert e active | any token)
            p_null = expert_total_counts[e] / (n_used * TOP_K)
            if p_null <= 0 or p_null >= 1:
                continue

            # Exact binomial test (two-sided)
            try:
                binom_p = stats.binomtest(observed, n_trials, p_null).pvalue
            except Exception:
                continue

            if binom_p < alpha_corrected:
                direction = "OVER" if observed > n_trials * p_null else "UNDER"
                enrichment = observed / (n_trials * p_null) if n_trials * p_null > 0 else 0
                significant_pairs.append({
                    "expert": e,
                    "category": ALL_CATEGORIES[c],
                    "observed": int(observed),
                    "expected": float(n_trials * p_null),
                    "enrichment": float(enrichment),
                    "direction": direction,
                    "p_value": float(binom_p),
                })

    significant_pairs.sort(key=lambda x: -abs(x["enrichment"] - 1.0))
    print(f"  Found {len(significant_pairs)} significant expert-category associations")
    for sp in significant_pairs[:20]:
        print(
            f"    Expert {sp['expert']:2d} x {sp['category']:20s}: "
            f"{sp['direction']} {sp['enrichment']:.2f}x (obs={sp['observed']}, "
            f"exp={sp['expected']:.1f}, p={sp['p_value']:.2e})"
        )

    # -- Hierarchical clustering --
    # Cluster experts by their normalized category activation profile
    profile_matrix = np.zeros((NUM_EXPERTS, len(active_cats)))
    for e in range(NUM_EXPERTS):
        rates = activation_rate[e, active_cats]
        total = rates.sum()
        if total > 0:
            profile_matrix[e] = rates / total
        else:
            profile_matrix[e] = 1.0 / len(active_cats)  # uniform if no data

    # Distance: Jensen-Shannon divergence between expert profiles
    from scipy.spatial.distance import jensenshannon

    n_exp = len(active_experts)
    dist_matrix = np.zeros((n_exp, n_exp))
    for i in range(n_exp):
        for j in range(i + 1, n_exp):
            jsd = jensenshannon(
                profile_matrix[active_experts[i]],
                profile_matrix[active_experts[j]],
            )
            dist_matrix[i, j] = jsd
            dist_matrix[j, i] = jsd

    # Condensed distance for linkage
    condensed = pdist(profile_matrix[active_experts], metric="jensenshannon")
    Z = linkage(condensed, method="ward")

    # Cut at k=5 clusters (interpretable)
    cluster_labels = fcluster(Z, t=5, criterion="maxclust")
    expert_clusters = defaultdict(list)
    for idx, cl in enumerate(cluster_labels):
        expert_clusters[cl].append(int(active_experts[idx]))

    print(f"\n  -- Expert Clusters (k=5 by Ward linkage on JSD) --")
    for cl_id in sorted(expert_clusters.keys()):
        members = expert_clusters[cl_id]
        # Average profile for this cluster
        cluster_profile = profile_matrix[members].mean(axis=0)
        top_cat_idx = np.argmax(cluster_profile)
        top_cat = active_cat_names[top_cat_idx]
        print(
            f"  Cluster {cl_id}: {len(members)} experts  "
            f"Top category={top_cat} ({cluster_profile[top_cat_idx]:.3f})  "
            f"Members={members[:10]}{'...' if len(members) > 10 else ''}"
        )

    # -- Save results --
    results = {
        "layer": layer_idx,
        "n_tokens_analyzed": n_used,
        "chi2": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "cramers_v": float(cramers_v),
        "categories_used": active_cat_names,
        "category_token_counts": {ALL_CATEGORIES[c]: int(category_token_counts[c]) for c in active_cats},
        "expert_specialization": {
            str(e): info for e, info in expert_specialization.items()
        },
        "significant_pairs": significant_pairs,
        "clusters": {str(k): v for k, v in expert_clusters.items()},
        "activation_rate_matrix": activation_rate[:, active_cats].tolist(),
    }

    results_path = results_dir / f"analysis_layer{layer_idx}.json"
    with open(results_path, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\n  Saved analysis to {results_path}")

    # -- Plots --
    _plot_heatmap(activation_rate, active_cats, active_cat_names, layer_idx, results_dir)
    _plot_dendrogram(Z, active_experts, cluster_labels, layer_idx, results_dir)
    _plot_specialization_distribution(expert_specialization, layer_idx, results_dir)

    return results


def _plot_heatmap(activation_rate, active_cats, active_cat_names, layer_idx, results_dir):
    """Heatmap of expert x category activation rates."""
    fig, ax = plt.subplots(figsize=(10, 16))
    data = activation_rate[:, active_cats]

    # Sort experts by max specialization for readability
    max_spec = data.max(axis=1)
    sort_order = np.argsort(-max_spec)

    sns.heatmap(
        data[sort_order],
        xticklabels=active_cat_names,
        yticklabels=sort_order,
        cmap="YlOrRd",
        ax=ax,
    )
    ax.set_xlabel("Linguistic Category")
    ax.set_ylabel("Expert ID (sorted by max specialization)")
    ax.set_title(f"Expert x Category Activation Rate  -  Layer {layer_idx}")
    plt.tight_layout()

    path = results_dir / f"heatmap_layer{layer_idx}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved heatmap: {path}")


def _plot_dendrogram(Z, active_experts, cluster_labels, layer_idx, results_dir):
    """Dendrogram of expert clustering by linguistic function profile."""
    fig, ax = plt.subplots(figsize=(16, 6))
    dendrogram(
        Z,
        labels=[f"E{e}" for e in active_experts],
        leaf_rotation=90,
        leaf_font_size=6,
        ax=ax,
    )
    ax.set_title(f"Expert Clustering by Linguistic Function Profile  -  Layer {layer_idx}")
    ax.set_ylabel("Ward Distance (JSD)")
    plt.tight_layout()

    path = results_dir / f"dendrogram_layer{layer_idx}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved dendrogram: {path}")


def _plot_specialization_distribution(expert_specialization, layer_idx, results_dir):
    """Distribution of expert Gini specialization scores."""
    ginis = [info["gini"] for info in expert_specialization.values()]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ginis, bins=20, edgecolor="black", alpha=0.7)
    ax.axvline(np.median(ginis), color="red", linestyle="--", label=f"Median={np.median(ginis):.3f}")
    ax.set_xlabel("Gini Specialization Score")
    ax.set_ylabel("Number of Experts")
    ax.set_title(f"Expert Linguistic Specialization Distribution  -  Layer {layer_idx}")
    ax.legend()
    plt.tight_layout()

    path = results_dir / f"gini_dist_layer{layer_idx}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved Gini distribution: {path}")


# ====================================================================
# PHASE 4: SELECTIVE ABLATION VALIDATION
# ====================================================================

def run_phase4_ablate(
    model,
    tokenizer,
    texts: List[str],
    annotations: List[Dict],
    routing_data: Dict,
    analysis_results: Dict,
    layer_idx: int,
    n_ablation_tokens: int,
    results_dir: Path,
) -> Dict:
    """
    Phase 4: Ablation validation of linguistic specialization.

    For the top-N most category-specialized experts:
      1. Collect token positions from the expert's preferred category
      2. Collect control token positions from a different category
      3. Ablate the expert, measure per-token loss delta on both sets
      4. Compare: selectivity_index = (DL_pref - DL_ctrl) / (DL_pref + DL_ctrl)

    If expert truly specializes by linguistic function, DL_pref > DL_ctrl.

    Uses the confirmed ablation infrastructure: hooks on individual
    OlmoeMLP modules returning torch.zeros_like(output).
    """
    print(f"\n{'=' * 70}")
    print(f"PHASE 4: Selective Ablation Validation (Layer {layer_idx})")
    print("=" * 70)

    # -- Select experts to test --
    # Top 5 most specialized experts (by Gini) that have a clear preferred
    # category that is NOT "other" (since "other" is the fallback bucket).
    # Control category = largest non-preferred category (ensures enough tokens).
    spec = analysis_results["expert_specialization"]
    cat_token_counts = analysis_results.get("category_token_counts", {})
    candidates = []
    for e_str, info in spec.items():
        e = int(e_str)
        if info["total_activations"] < 100:
            continue  # need enough data
        profile = info["profile"]
        top_cat = max(profile, key=profile.get)
        if top_cat == FALLBACK_CATEGORY:
            continue  # skip experts whose top is "other"
        # Control = largest category by corpus token count, excluding preferred and "other"
        valid_ctrl = {
            c: cat_token_counts.get(c, 0)
            for c in profile
            if c != FALLBACK_CATEGORY and c != top_cat and cat_token_counts.get(c, 0) >= 50
        }
        if not valid_ctrl:
            continue
        ctrl_cat = max(valid_ctrl, key=valid_ctrl.get)
        candidates.append({
            "expert": e,
            "gini": info["gini"],
            "preferred_category": top_cat,
            "preferred_rate": profile[top_cat],
            "control_category": ctrl_cat,
            "control_rate": profile.get(ctrl_cat, 0.0),
        })

    candidates.sort(key=lambda x: -x["gini"])
    test_experts = candidates[:5]

    if not test_experts:
        print("  No sufficiently specialized experts found for ablation testing.")
        return {"layer": layer_idx, "results": [], "error": "no_candidates"}

    print(f"  Testing {len(test_experts)} experts:")
    for te in test_experts:
        print(
            f"    Expert {te['expert']:2d}: Gini={te['gini']:.3f}  "
            f"Preferred={te['preferred_category']} ({te['preferred_rate']:.3f})  "
            f"Control={te['control_category']} ({te['control_rate']:.3f})"
        )

    # -- Group tokens by category --
    # Preferred tokens: expert IS active AND category matches preferred
    # Control tokens: category matches control, regardless of expert activity
    #   (If expert isn't active on control tokens, ablating it should cause
    #    ~zero loss delta, which is exactly the control baseline we want)
    masks = routing_data["masks"]
    indices_list = routing_data["indices"]
    n_use = min(len(annotations), len(indices_list))

    # Build lookup: for each expert, which tokens (by global idx) have it active?
    expert_active_tokens = defaultdict(set)  # expert_id -> set of global_idx
    token_categories = {}  # global_idx -> category

    for i in range(n_use):
        if not masks[i]:
            continue
        cat = annotations[i]["category"]
        token_categories[i] = cat
        top_experts = indices_list[i]
        if isinstance(top_experts, list):
            experts = top_experts
        else:
            experts = top_experts.tolist() if hasattr(top_experts, "tolist") else list(top_experts)
        for e in experts:
            expert_active_tokens[e].add(i)

    # -- Ablation infrastructure --
    moe_block = model.model.layers[layer_idx].mlp
    ablation_hooks = []
    ablated_expert_set: Set[int] = set()

    # In transformers 5.x, OlmoeExperts dispatches all experts via batched matmul,
    # so individual expert module forward() hooks never fire.
    # Fix: hook OlmoeExperts itself with a pre-hook that zeros the routing weight
    # for the ablated expert — this zeroes its contribution without needing to
    # intercept individual module forward calls.
    def make_experts_pre_hook(ablated_set: Set[int]):
        def hook(module, args):
            if not ablated_set:
                return args
            expert_id = next(iter(ablated_set))
            # Expected args: (hidden_states, top_k_indices, routing_weights, ...)
            if len(args) < 3:
                return args
            top_k_indices = args[1]
            routing_weights = args[2]
            if not (torch.is_tensor(top_k_indices) and torch.is_tensor(routing_weights)):
                return args
            mask = (top_k_indices == expert_id)
            if not mask.any():
                return args
            new_weights = routing_weights.clone()
            new_weights[mask] = 0.0
            new_args = list(args)
            new_args[2] = new_weights
            return tuple(new_args)
        return hook

    h = moe_block.experts.register_forward_pre_hook(make_experts_pre_hook(ablated_expert_set))
    ablation_hooks.append(h)

    # -- Run ablation tests --
    # We need to compute per-token loss with and without the expert ablated.
    # Strategy: for each text, run baseline and ablated forward pass,
    # then extract per-token cross-entropy at the target positions.

    batches = tokenize_corpus(texts, tokenizer)

    # Build text_idx -> list of (local_seq_pos, global_idx) mapping
    text_token_map = defaultdict(list)
    global_idx = 0
    for text_idx, batch in enumerate(batches):
        seq_len = batch["input_ids"].shape[1]
        for s in range(seq_len):
            if global_idx < n_use:
                text_token_map[text_idx].append((s, global_idx))
            global_idx += 1

    ablation_results = []

    for te in test_experts:
        expert_id = te["expert"]
        pref_cat = te["preferred_category"]
        ctrl_cat = te["control_category"]

        # Find token positions:
        # - Preferred: expert IS active AND category matches preferred
        # - Control: category matches control (expert activity irrelevant)
        active_set = expert_active_tokens[expert_id]

        pref_positions = []  # (text_idx, seq_pos, global_idx)
        ctrl_positions = []

        for text_idx, mappings in text_token_map.items():
            for seq_pos, gidx in mappings:
                cat = token_categories.get(gidx)
                if cat == pref_cat and gidx in active_set and len(pref_positions) < n_ablation_tokens:
                    pref_positions.append((text_idx, seq_pos, gidx))
                elif cat == ctrl_cat and len(ctrl_positions) < n_ablation_tokens:
                    ctrl_positions.append((text_idx, seq_pos, gidx))

        n_pref = len(pref_positions)
        n_ctrl = len(ctrl_positions)
        print(f"\n  Expert {expert_id}: {n_pref} preferred tokens ({pref_cat}), {n_ctrl} control tokens ({ctrl_cat})")

        if n_pref < 10 or n_ctrl < 10:
            print(f"    SKIP: insufficient tokens (need >=10 per condition)")
            ablation_results.append({
                "expert": expert_id,
                "preferred_category": pref_cat,
                "control_category": ctrl_cat,
                "error": "insufficient_tokens",
                "n_preferred": n_pref,
                "n_control": n_ctrl,
            })
            continue

        # Collect per-token loss deltas
        all_positions = pref_positions + ctrl_positions
        condition_labels = ["preferred"] * n_pref + ["control"] * n_ctrl

        # Group by text_idx for efficient batching
        text_groups = defaultdict(list)
        for pos_idx, (text_idx, seq_pos, gidx) in enumerate(all_positions):
            text_groups[text_idx].append((seq_pos, pos_idx))

        loss_deltas = np.zeros(len(all_positions))

        for text_idx, positions_in_text in text_groups.items():
            batch = batches[text_idx]
            input_ids = batch["input_ids"].to(DEVICE)

            # Need next-token targets for loss
            if input_ids.shape[1] < 2:
                continue

            # Baseline forward pass
            ablated_expert_set.clear()
            with torch.no_grad():
                baseline_out = model(input_ids=input_ids)
                baseline_logits = baseline_out.logits

            # Ablated forward pass
            ablated_expert_set.add(expert_id)
            with torch.no_grad():
                ablated_out = model(input_ids=input_ids)
                ablated_logits = ablated_out.logits

            ablated_expert_set.clear()

            # Per-token cross entropy
            # logits shape: [1, seq_len, vocab]
            # targets: shifted input_ids
            targets = input_ids[0, 1:]  # [seq_len - 1]
            baseline_ce = F.cross_entropy(
                baseline_logits[0, :-1], targets, reduction="none"
            )  # [seq_len - 1]
            ablated_ce = F.cross_entropy(
                ablated_logits[0, :-1], targets, reduction="none"
            )

            for seq_pos, pos_idx in positions_in_text:
                # Loss at position seq_pos predicts token at seq_pos+1
                if seq_pos < len(baseline_ce):
                    delta = (ablated_ce[seq_pos] - baseline_ce[seq_pos]).item()
                    loss_deltas[pos_idx] = delta

        # -- Statistical comparison --
        pref_deltas = loss_deltas[:n_pref]
        ctrl_deltas = loss_deltas[n_pref:]

        # Filter out zeros (positions that couldn't be evaluated)
        pref_valid = pref_deltas[pref_deltas != 0]
        ctrl_valid = ctrl_deltas[ctrl_deltas != 0]

        if len(pref_valid) < 5 or len(ctrl_valid) < 5:
            print(f"    SKIP: too few valid measurements")
            ablation_results.append({
                "expert": expert_id,
                "preferred_category": pref_cat,
                "control_category": ctrl_cat,
                "error": "insufficient_valid",
            })
            continue

        # Wilcoxon rank-sum (independent samples, different sizes)
        stat, p_wilcoxon = stats.mannwhitneyu(pref_valid, ctrl_valid, alternative="greater")

        # Effect size: rank-biserial correlation
        n1, n2 = len(pref_valid), len(ctrl_valid)
        rank_biserial = 1 - (2 * stat) / (n1 * n2)

        # Selectivity index
        mean_pref = np.mean(pref_valid)
        mean_ctrl = np.mean(ctrl_valid)
        denom = abs(mean_pref) + abs(mean_ctrl)
        selectivity = (mean_pref - mean_ctrl) / denom if denom > 0 else 0.0

        print(f"    DLoss preferred:  mean={mean_pref:.6f} (n={len(pref_valid)})")
        print(f"    DLoss control:    mean={mean_ctrl:.6f} (n={len(ctrl_valid)})")
        print(f"    Selectivity index: {selectivity:.4f}")
        print(f"    Mann-Whitney U: stat={stat:.1f}, p={p_wilcoxon:.4e} (one-sided: pref > ctrl)")
        print(f"    Rank-biserial r: {rank_biserial:.4f}")

        ablation_results.append({
            "expert": expert_id,
            "preferred_category": pref_cat,
            "control_category": ctrl_cat,
            "n_preferred": int(len(pref_valid)),
            "n_control": int(len(ctrl_valid)),
            "mean_delta_preferred": float(mean_pref),
            "mean_delta_control": float(mean_ctrl),
            "selectivity_index": float(selectivity),
            "mannwhitney_stat": float(stat),
            "mannwhitney_p": float(p_wilcoxon),
            "rank_biserial_r": float(rank_biserial),
        })

    # Cleanup hooks
    for h in ablation_hooks:
        h.remove()

    # -- Summary --
    print(f"\n  -- Ablation Summary --")
    tested = [r for r in ablation_results if "error" not in r]
    if tested:
        significant = [r for r in tested if r["mannwhitney_p"] < 0.05]
        positive_selectivity = [r for r in tested if r["selectivity_index"] > 0]
        print(f"  Tested: {len(tested)} experts")
        print(f"  Significant (p < 0.05): {len(significant)}")
        print(f"  Positive selectivity: {len(positive_selectivity)}")
        mean_sel = np.mean([r["selectivity_index"] for r in tested])
        print(f"  Mean selectivity index: {mean_sel:.4f}")
    else:
        print("  No experts successfully tested.")

    # Save
    ablation_path = results_dir / f"ablation_layer{layer_idx}.json"
    with open(ablation_path, "w") as fh:
        json.dump({"layer": layer_idx, "results": ablation_results}, fh, indent=1)
    print(f"  Saved ablation results to {ablation_path}")

    return {"layer": layer_idx, "results": ablation_results}


# ====================================================================
# PHASE 4-GRID: consistent layer x category ablation design
# ====================================================================
# Motivation: the original phase4 tested the top-5-most-specialized experts
# (by Gini) at each layer. Which categories those experts covered varied by
# layer (e.g. L7/L8 happened to be all-punctuation), so "significant effects
# are all punctuation" was an artifact of the sampled set, not a finding.
#
# The grid design removes that confound: for EVERY layer and EVERY linguistic
# category, ablate the single top expert for that category and run the same
# preferred-vs-control test with the same target n. This yields a full
# layer x category grid of comparable cells that pairs 1:1 with the routing-
# enrichment heatmap from phase3.

def select_top_expert_per_category(analysis_results, categories, min_activations=100):
    """
    For each category, pick the single expert with the highest activation rate
    on that category:  argmax_e  P(expert e active | token is category c).

    This is exactly the per-category column-max of the routing-enrichment
    heatmap (profile[c] == activation_rate[e, c] from phase3), so the ablation
    grid lines up cell-for-cell with the enrichment figure.

    Returns: dict  category -> (expert_id | None, rate)
    """
    spec = analysis_results["expert_specialization"]
    top_by_cat = {}
    for cat in categories:
        best_e, best_rate = None, 0.0
        for e_str, info in spec.items():
            if info["total_activations"] < min_activations:
                continue
            rate = info["profile"].get(cat, 0.0)  # absent => category had <20 tokens
            if rate > best_rate:
                best_rate = rate
                best_e = int(e_str)
        top_by_cat[cat] = (best_e, best_rate)  # best_e is None if no eligible expert
    return top_by_cat


def run_phase4_grid(
    model,
    tokenizer,
    texts: List[str],
    annotations: List[Dict],
    routing_data: Dict,
    analysis_results: Dict,
    layer_idx: int,
    n_ablation_tokens: int,
    results_dir: Path,
) -> Dict:
    """
    Phase 4 (grid): ablate the top expert of each linguistic category at this
    layer, measuring preferred-vs-control per-token loss delta.

    Control = content_word (fixed) for comparability across cells; for the
    content_word cell itself, control = the largest *other* category by corpus
    token count. Raw Mann-Whitney p-values are stored per cell; Bonferroni over
    the whole grid is applied afterwards by combine_ablation_grid().
    """
    GRID_CATEGORIES = list(CATEGORY_DEFINITIONS.keys())  # 6 real categories, no fallback
    DEFAULT_CTRL = "content_word"

    print(f"\n{'=' * 70}")
    print(f"PHASE 4-GRID: Per-Category Ablation (Layer {layer_idx})")
    print("=" * 70)

    cat_token_counts = analysis_results.get("category_token_counts", {})
    top_by_cat = select_top_expert_per_category(analysis_results, GRID_CATEGORIES)

    print("  Top expert per category (by activation rate = heatmap column-max):")
    for c in GRID_CATEGORIES:
        e, r = top_by_cat[c]
        base = TOP_K / NUM_EXPERTS
        if e is None:
            print(f"    {c:16s}: (no eligible expert)")
        else:
            print(f"    {c:16s}: expert {e:2d}  rate={r:.3f}  ({r / base:.1f}x base)")

    # -- Per-token routing lookup (identical to phase4) --
    masks = routing_data["masks"]
    indices_list = routing_data["indices"]
    n_use = min(len(annotations), len(indices_list))

    expert_active_tokens = defaultdict(set)
    token_categories = {}
    for i in range(n_use):
        if not masks[i]:
            continue
        token_categories[i] = annotations[i]["category"]
        top_experts = indices_list[i]
        if isinstance(top_experts, list):
            experts = top_experts
        else:
            experts = top_experts.tolist() if hasattr(top_experts, "tolist") else list(top_experts)
        for e in experts:
            expert_active_tokens[e].add(i)

    # -- Ablation infra: same routing-weight-zeroing pre-hook on OlmoeExperts --
    moe_block = model.model.layers[layer_idx].mlp
    ablation_hooks = []
    ablated_expert_set: Set[int] = set()

    def make_experts_pre_hook(ablated_set: Set[int]):
        def hook(module, args):
            if not ablated_set:
                return args
            expert_id = next(iter(ablated_set))
            if len(args) < 3:
                return args
            top_k_indices = args[1]
            routing_weights = args[2]
            if not (torch.is_tensor(top_k_indices) and torch.is_tensor(routing_weights)):
                return args
            mask = (top_k_indices == expert_id)
            if not mask.any():
                return args
            new_weights = routing_weights.clone()
            new_weights[mask] = 0.0
            new_args = list(args)
            new_args[2] = new_weights
            return tuple(new_args)
        return hook

    h = moe_block.experts.register_forward_pre_hook(make_experts_pre_hook(ablated_expert_set))
    ablation_hooks.append(h)

    # -- Build text_idx -> [(local_seq_pos, global_idx)] map (identical to phase4) --
    batches = tokenize_corpus(texts, tokenizer)
    text_token_map = defaultdict(list)
    global_idx = 0
    for text_idx, batch in enumerate(batches):
        seq_len = batch["input_ids"].shape[1]
        for s in range(seq_len):
            if global_idx < n_use:
                text_token_map[text_idx].append((s, global_idx))
            global_idx += 1

    grid_results = []

    for pref_cat in GRID_CATEGORIES:
        expert_id, pref_rate = top_by_cat[pref_cat]

        # Choose control category
        if pref_cat == DEFAULT_CTRL:
            ctrl_pool = {
                c: cat_token_counts.get(c, 0)
                for c in GRID_CATEGORIES
                if c != pref_cat and cat_token_counts.get(c, 0) >= 50
            }
            ctrl_cat = max(ctrl_pool, key=ctrl_pool.get) if ctrl_pool else None
        else:
            ctrl_cat = DEFAULT_CTRL

        cell = {
            "layer": layer_idx,
            "preferred_category": pref_cat,
            "control_category": ctrl_cat,
            "expert": expert_id,
            "preferred_rate": float(pref_rate),
        }

        if expert_id is None:
            cell["error"] = "no_expert"
            print(f"\n  [{pref_cat}] n/a — no eligible expert (category too rare at this layer)")
            grid_results.append(cell)
            continue
        if ctrl_cat is None:
            cell["error"] = "no_control"
            print(f"\n  [{pref_cat}] n/a — no valid control category")
            grid_results.append(cell)
            continue

        # Collect positions
        active_set = expert_active_tokens[expert_id]
        pref_positions, ctrl_positions = [], []
        for text_idx, mappings in text_token_map.items():
            for seq_pos, gidx in mappings:
                cat = token_categories.get(gidx)
                if cat == pref_cat and gidx in active_set and len(pref_positions) < n_ablation_tokens:
                    pref_positions.append((text_idx, seq_pos, gidx))
                elif cat == ctrl_cat and len(ctrl_positions) < n_ablation_tokens:
                    ctrl_positions.append((text_idx, seq_pos, gidx))

        n_pref, n_ctrl = len(pref_positions), len(ctrl_positions)
        cell["n_preferred"] = n_pref
        cell["n_control"] = n_ctrl
        print(f"\n  [{pref_cat}] expert {expert_id}: {n_pref} pref tokens, "
              f"{n_ctrl} control ({ctrl_cat})")

        if n_pref < 10 or n_ctrl < 10:
            cell["error"] = "insufficient_tokens"
            print("    n/a — insufficient tokens (need >=10 per condition)")
            grid_results.append(cell)
            continue

        # Measure per-token loss deltas (identical to phase4)
        all_positions = pref_positions + ctrl_positions
        text_groups = defaultdict(list)
        for pos_idx, (text_idx, seq_pos, gidx) in enumerate(all_positions):
            text_groups[text_idx].append((seq_pos, pos_idx))

        loss_deltas = np.zeros(len(all_positions))
        for text_idx, positions_in_text in text_groups.items():
            batch = batches[text_idx]
            input_ids = batch["input_ids"].to(DEVICE)
            if input_ids.shape[1] < 2:
                continue

            ablated_expert_set.clear()
            with torch.no_grad():
                baseline_logits = model(input_ids=input_ids).logits

            ablated_expert_set.add(expert_id)
            with torch.no_grad():
                ablated_logits = model(input_ids=input_ids).logits
            ablated_expert_set.clear()

            targets = input_ids[0, 1:]
            baseline_ce = F.cross_entropy(baseline_logits[0, :-1], targets, reduction="none")
            ablated_ce = F.cross_entropy(ablated_logits[0, :-1], targets, reduction="none")
            for seq_pos, pos_idx in positions_in_text:
                if seq_pos < len(baseline_ce):
                    loss_deltas[pos_idx] = (ablated_ce[seq_pos] - baseline_ce[seq_pos]).item()

        pref_deltas = loss_deltas[:n_pref]
        ctrl_deltas = loss_deltas[n_pref:]
        pref_valid = pref_deltas[pref_deltas != 0]
        ctrl_valid = ctrl_deltas[ctrl_deltas != 0]

        if len(pref_valid) < 5 or len(ctrl_valid) < 5:
            cell["error"] = "insufficient_valid"
            cell["n_pref_valid"] = int(len(pref_valid))
            cell["n_ctrl_valid"] = int(len(ctrl_valid))
            print("    n/a — insufficient valid measurements")
            grid_results.append(cell)
            continue

        stat, p_raw = stats.mannwhitneyu(pref_valid, ctrl_valid, alternative="greater")
        n1, n2 = len(pref_valid), len(ctrl_valid)
        rank_biserial = 1 - (2 * stat) / (n1 * n2)
        mean_pref = float(np.mean(pref_valid))
        mean_ctrl = float(np.mean(ctrl_valid))
        denom = abs(mean_pref) + abs(mean_ctrl)
        selectivity = (mean_pref - mean_ctrl) / denom if denom > 0 else 0.0

        cell.update({
            "n_pref_valid": n1,
            "n_ctrl_valid": n2,
            "mean_delta_preferred": mean_pref,
            "mean_delta_control": mean_ctrl,
            "signed_effect": mean_pref - mean_ctrl,  # >0 => ablation hurts pref more
            "selectivity_index": float(selectivity),
            "mannwhitney_stat": float(stat),
            "mannwhitney_p_raw": float(p_raw),
            "rank_biserial_r": float(rank_biserial),
        })
        print(f"    Dpref={mean_pref:.5f}  Dctrl={mean_ctrl:.5f}  "
              f"signed={mean_pref - mean_ctrl:+.5f}  sel={selectivity:.3f}  "
              f"p_raw={p_raw:.3e}")
        grid_results.append(cell)

    for h in ablation_hooks:
        h.remove()

    n_measured = sum("mannwhitney_p_raw" in c for c in grid_results)
    n_na = sum("error" in c for c in grid_results)
    print(f"\n  Layer {layer_idx} grid done: {len(grid_results)} cells "
          f"({n_measured} measured, {n_na} n/a)")
    # No per-layer file is written; results are consolidated by
    # combine_ablation_grid() into a single ablation_grid_all.json.
    return {"layer": layer_idx, "control_default": DEFAULT_CTRL, "results": grid_results}


def _plot_ablation_grid(per_layer, layers, categories, results_dir):
    """Matched side-by-side heatmaps: routing enrichment vs causal ablation effect."""
    base_rate = TOP_K / NUM_EXPERTS
    L = [l for l in layers if l in per_layer]
    enrich = np.full((len(L), len(categories)), np.nan)
    effect = np.full((len(L), len(categories)), np.nan)
    sig = np.zeros((len(L), len(categories)), dtype=bool)

    for i, l in enumerate(L):
        row = per_layer[l]
        for j, c in enumerate(categories):
            cell = row.get(c)
            if not cell:
                continue
            if cell.get("preferred_rate", 0) > 0:
                enrich[i, j] = cell["preferred_rate"] / base_rate
            if "signed_effect" in cell:
                effect[i, j] = cell["signed_effect"]
                sig[i, j] = cell.get("significant_bonf", False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 3.2 + 0.5 * len(L)))
    sns.heatmap(
        enrich, ax=axes[0], xticklabels=categories, yticklabels=L,
        cmap="viridis", annot=True, fmt=".1f",
        cbar_kws={"label": "activation rate / base (x)"},
    )
    axes[0].set_title("Routing enrichment\n(top expert per category)")
    axes[0].set_ylabel("layer")
    axes[0].set_xlabel("category")

    sns.heatmap(
        effect, ax=axes[1], xticklabels=categories, yticklabels=L,
        cmap="RdBu_r", center=0, annot=True, fmt=".3f",
        cbar_kws={"label": "dloss(pref) - dloss(ctrl)"},
    )
    for i in range(len(L)):
        for j in range(len(categories)):
            if sig[i, j]:
                axes[1].text(j + 0.5, i + 0.72, "*", ha="center", va="center",
                             color="black", fontsize=18, fontweight="bold")
    axes[1].set_title("Causal ablation effect\n(* = Bonferroni p < 0.05)")
    axes[1].set_ylabel("layer")
    axes[1].set_xlabel("category")

    plt.tight_layout()
    fp = Path(results_dir) / "ablation_grid_matched_heatmap.png"
    plt.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [combine] saved figure {fp}")


def combine_ablation_grid(layer_results, results_dir, alpha=0.05):
    """
    Consolidate the per-layer grid results into ONE file.

    `layer_results` is a list of per-layer dicts (as returned by run_phase4_grid).
    Pass None to reload the existing ablation_grid_all.json from disk instead
    (used by --phase combine-grid to regenerate Bonferroni + figure).

    Emits a single ablation_grid_all.json (flat table of all layer x category
    cells, errors included as n/a rows) plus the matched routing-vs-ablation
    heatmap. Bonferroni is applied over all measured cells (m = count of cells
    with a p-value), matching RQ2.
    """
    GRID_CATEGORIES = list(CATEGORY_DEFINITIONS.keys())
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Reload from the single consolidated file if nothing was passed in memory
    if layer_results is None:
        allpath = results_dir / "ablation_grid_all.json"
        if not allpath.exists():
            print(f"  [combine] no {allpath} found — run --phase grid first.")
            return None
        with open(allpath) as fh:
            prev = json.load(fh)
        by_layer = defaultdict(list)
        for c in prev.get("cells", []):
            by_layer[c["layer"]].append(c)
        layer_results = [{"layer": L, "results": by_layer[L]} for L in sorted(by_layer)]

    # Flatten
    per_layer = {}
    all_cells = []
    layers = []
    for lr in layer_results:
        L = lr["layer"]
        layers.append(L)
        per_layer[L] = {c["preferred_category"]: c for c in lr["results"]}
        all_cells.extend(lr["results"])

    if not all_cells:
        print("  [combine] no grid cells to combine — nothing written.")
        return None

    # Bonferroni over all measured cells (those with a raw p-value)
    measured = [c for c in all_cells if "mannwhitney_p_raw" in c]
    m = len(measured)
    for c in measured:
        c["mannwhitney_p_bonf"] = min(1.0, c["mannwhitney_p_raw"] * m)
        c["significant_bonf"] = bool(c["mannwhitney_p_bonf"] < alpha)

    def _cell_sort_key(c):
        cat = c.get("preferred_category", "")
        ci = GRID_CATEGORIES.index(cat) if cat in GRID_CATEGORIES else 99
        return (c.get("layer", 99), ci)

    summary = {
        "layers": sorted(layers),
        "categories": GRID_CATEGORIES,
        "control_default": "content_word",
        "bonferroni_m": m,
        "alpha": alpha,
        "n_cells_total": len(all_cells),
        "n_cells_measured": m,
        "n_cells_na": len(all_cells) - m,
        "n_significant": int(sum(c.get("significant_bonf", False) for c in measured)),
        "cells": sorted(all_cells, key=_cell_sort_key),
    }
    out = results_dir / "ablation_grid_all.json"
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"  [combine] wrote {out}")
    print(f"  [combine] {len(all_cells)} cells total across {len(per_layer)} layers "
          f"({m} measured, {len(all_cells) - m} n/a); "
          f"{summary['n_significant']}/{m} significant after Bonferroni (m={m})")

    _plot_ablation_grid(per_layer, sorted(layers), GRID_CATEGORIES, results_dir)
    return summary


# ====================================================================
# RQ3 ASSOCIATION SUMMARY: chi2 / Cramer's V over depth (one CSV + figure)
# ====================================================================
def write_association_summary(rows, results_dir):
    """
    Consolidate per-layer chi2 / Cramer's V / significant-pair counts into a
    single CSV plus a Cramer's-V-over-depth curve (pairs visually with the
    ablation grid). `rows` is a list of dicts with keys: layer, chi2, cramers_v,
    n_sig_pairs, n_tokens.
    """
    import csv
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["layer"])

    csv_path = results_dir / "rq3_association_summary.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "chi2", "cramers_v", "n_sig_pairs", "n_tokens"])
        for r in rows:
            w.writerow([r["layer"], f"{r['chi2']:.4f}", f"{r['cramers_v']:.6f}",
                        r["n_sig_pairs"], r.get("n_tokens", "")])
    print(f"  [assoc] wrote {csv_path}  ({len(rows)} layers)")

    layers = [r["layer"] for r in rows]
    V = [r["cramers_v"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(layers, V, "-o", color="#8e44ad", lw=2, ms=5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cramer's V")
    ax.set_title("Expert-category association by depth (Cramer's V)")
    ax.set_xticks(layers)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    for x, y in zip(layers, V):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7)
    plt.tight_layout()
    fig_path = results_dir / "rq3_cramers_v_depth.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [assoc] wrote {fig_path}")

    # quick console table
    print(f"  {'layer':>5} {'chi2':>14} {'cramers_v':>10} {'n_sig_pairs':>12}")
    for r in rows:
        print(f"  {r['layer']:>5} {r['chi2']:>14.1f} {r['cramers_v']:>10.4f} {r['n_sig_pairs']:>12}")
    return csv_path


def _assoc_row_from_analysis(layer_idx, analysis_results):
    return {
        "layer": layer_idx,
        "chi2": float(analysis_results["chi2"]),
        "cramers_v": float(analysis_results["cramers_v"]),
        "n_sig_pairs": int(len(analysis_results.get("significant_pairs", []))),
        "n_tokens": int(analysis_results.get("n_tokens_analyzed", 0)),
    }


# ====================================================================
# MAIN
# ====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="RQ3: Linguistic Function Specialization in OLMoE Experts"
    )
    parser.add_argument(
        "--phase",
        default="all",
        choices=["all", "annotate", "capture", "analyze", "ablate",
                 "grid", "grid-full", "combine-grid", "assoc-summary"],
        help="Which phase to run (default: all). 'grid' = consistent per-category "
             "ablation (needs routing+analysis on disk); 'grid-full' = capture -> "
             "analyze -> grid for every --layers in one pass (annotations from cache); "
             "'combine-grid' = Bonferroni + matched heatmap from existing grid files; "
             "'assoc-summary' = consolidate chi2/Cramer's V over --layers into one "
             "CSV + depth curve from existing analysis_layer{N}.json files.",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=[8],
        help="Layer indices to analyze (default: 8)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=500,
        help="Number of WikiText samples (default: 500)",
    )
    parser.add_argument(
        "--ablation-tokens",
        type=int,
        default=200,
        help="Tokens per category for ablation (default: 200)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./rq3_results",
        help="Results output directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    run_all = args.phase == "all"
    phases = set()
    if run_all:
        phases = {"annotate", "capture", "analyze", "ablate"}
    elif args.phase == "grid-full":
        # Convenience: capture -> analyze -> grid for every requested layer in a
        # single model-loading pass. Annotations are loaded from cache (run
        # --phase annotate once first if annotations.json does not exist).
        phases = {"capture", "analyze", "grid"}
    else:
        phases = {args.phase}

    # 'combine-grid' is a no-model aggregation step: combine existing per-layer
    # grid files, apply Bonferroni, emit the matched heatmap, and exit.
    if args.phase == "combine-grid":
        print("=" * 70)
        print("RQ3 GRID COMBINE: Bonferroni + matched routing-vs-ablation heatmap")
        print("=" * 70)
        combine_ablation_grid(None, results_dir)  # reloads ablation_grid_all.json
        print("\nDONE (combine-grid)")
        return

    # 'assoc-summary' is a no-model step: read existing analysis_layer{N}.json for
    # the requested layers and consolidate chi2 / Cramer's V / n_sig_pairs into a
    # single CSV + depth curve.
    if args.phase == "assoc-summary":
        print("=" * 70)
        print("RQ3 ASSOCIATION SUMMARY: Cramer's V over depth")
        print("=" * 70)
        rows = []
        for L in args.layers:
            candidates = [
                results_dir / f"layer_{L}" / f"analysis_layer{L}.json",
                results_dir / f"analysis_layer{L}.json",
            ]
            p = next((c for c in candidates if c.exists()), None)
            if p is None:
                print(f"  missing analysis for layer {L} (looked in {candidates[0]})")
                continue
            with open(p) as fh:
                a = json.load(fh)
            rows.append(_assoc_row_from_analysis(L, a))
        if rows:
            write_association_summary(rows, results_dir)
        else:
            print("  No analysis files found — run --phase analyze first.")
        print("\nDONE (assoc-summary)")
        return

    # Save run config
    config = {
        "model": MODEL_NAME,
        "device": DEVICE,
        "dtype": str(DTYPE),
        "layers": args.layers,
        "num_samples": args.num_samples,
        "ablation_tokens": args.ablation_tokens,
        "seed": args.seed,
        "phases": list(phases),
        "categories": {k: v["description"] for k, v in CATEGORY_DEFINITIONS.items()},
    }
    with open(results_dir / "config.json", "w") as fh:
        json.dump(config, fh, indent=2)

    print("=" * 70)
    print("RQ3: LINGUISTIC FUNCTION SPECIALIZATION IN OLMoE EXPERTS")
    print("=" * 70)
    print(f"  Model:   {MODEL_NAME}")
    print(f"  Device:  {DEVICE}")
    print(f"  Dtype:   {DTYPE}")
    print(f"  Layers:  {args.layers}")
    print(f"  Samples: {args.num_samples}")
    print(f"  Phases:  {sorted(phases)}")
    print(f"  Output:  {results_dir}")

    # -- Load model + tokenizer (needed for capture and ablation) --
    need_model = bool(phases & {"capture", "ablate", "grid"})

    tokenizer = None
    model = None

    if need_model or "annotate" in phases:
        from transformers import AutoTokenizer
        print(f"\n  Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    if need_model:
        from transformers import AutoModelForCausalLM
        print(f"  Loading model to {DEVICE} ({DTYPE})...")
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=DTYPE,
            device_map=DEVICE if DEVICE == "cuda" else None,
        )
        if DEVICE == "cpu":
            model = model.to(DEVICE)
        model.eval()
        print(f"  Model loaded in {time.time() - t0:.1f}s")
        if DEVICE == "cuda":
            mem = torch.cuda.memory_allocated() / 1e9
            print(f"  GPU memory: {mem:.1f} GB")

    # -- Load corpus --
    texts = load_corpus(args.num_samples)

    # ==================================================
    # PHASE 1: ANNOTATE
    # ==================================================
    annotations = None
    if "annotate" in phases:
        annotations = run_phase1_annotate(texts, tokenizer, results_dir)
    else:
        # Try loading from disk
        anno_path = results_dir / "annotations.json"
        if anno_path.exists():
            print(f"\n  Loading cached annotations from {anno_path}...")
            with open(anno_path, "r", encoding="utf-8") as fh:
                anno_data = json.load(fh)
            annotations = anno_data["tokens"]
            print(f"  Loaded {len(annotations)} token annotations")
        else:
            print(f"\n  WARNING: No annotations found. Run --phase annotate first.")
            if "capture" not in phases:
                sys.exit(1)

    # ==================================================
    # PER-LAYER LOOP
    # ==================================================
    grid_all = []    # accumulates per-layer grid results for a single combined file
    assoc_rows = []  # accumulates per-layer chi2 / Cramer's V for one summary CSV
    for layer_idx in args.layers:
        print(f"\n{'#' * 70}")
        print(f"# LAYER {layer_idx}")
        print(f"{'#' * 70}")

        layer_dir = results_dir / f"layer_{layer_idx}"
        layer_dir.mkdir(exist_ok=True)

        # -- Phase 2: Capture --
        routing_data = None
        if "capture" in phases:
            routing_data = run_phase2_capture(model, tokenizer, texts, layer_idx, layer_dir)
        else:
            routing_path = layer_dir / f"routing_layer{layer_idx}.json"
            if routing_path.exists():
                print(f"\n  Loading cached routing from {routing_path}...")
                with open(routing_path, "r") as fh:
                    routing_data = json.load(fh)
                print(f"  Loaded routing for {routing_data['n_tokens']:,} tokens")
            else:
                print(f"\n  WARNING: No routing data for layer {layer_idx}. Run --phase capture first.")
                continue

        # -- Phase 3: Analyze --
        analysis_results = None
        if "analyze" in phases:
            if annotations is None or routing_data is None:
                print("  SKIP analysis: missing annotations or routing data.")
            else:
                analysis_results = run_phase3_analyze(
                    annotations, routing_data, layer_idx, layer_dir
                )
        else:
            analysis_path = layer_dir / f"analysis_layer{layer_idx}.json"
            if analysis_path.exists():
                print(f"\n  Loading cached analysis from {analysis_path}...")
                with open(analysis_path, "r") as fh:
                    analysis_results = json.load(fh)
            elif (phases & {"ablate", "grid"}) and annotations is not None and routing_data is not None:
                # Self-heal: a downstream phase needs analysis but it's not on
                # disk. Compute it now from the existing routing (CPU, fast, no
                # recapture) so --phase grid is a single fire-and-forget run.
                print(f"\n  analysis_layer{layer_idx}.json not found — computing it "
                      f"now from cached routing...")
                analysis_results = run_phase3_analyze(
                    annotations, routing_data, layer_idx, layer_dir
                )

        # Capture the association stats for a single consolidated CSV at the end
        if analysis_results is not None and "chi2" in analysis_results:
            assoc_rows.append(_assoc_row_from_analysis(layer_idx, analysis_results))

        # -- Phase 4: Ablate (original top-5-by-Gini design) --
        if "ablate" in phases:
            if annotations is None or routing_data is None or analysis_results is None:
                print("  SKIP ablation: missing prerequisites.")
            else:
                run_phase4_ablate(
                    model, tokenizer, texts, annotations, routing_data,
                    analysis_results, layer_idx, args.ablation_tokens, layer_dir,
                )

        # -- Phase 4-GRID: consistent per-category ablation design --
        if "grid" in phases:
            if annotations is None or routing_data is None or analysis_results is None:
                print("  SKIP grid ablation: missing prerequisites "
                      "(need annotations + routing + analysis on disk).")
            else:
                grid_all.append(run_phase4_grid(
                    model, tokenizer, texts, annotations, routing_data,
                    analysis_results, layer_idx, args.ablation_tokens, layer_dir,
                ))

    # -- Combine grid across all layers into ONE file (Bonferroni + heatmap) --
    if "grid" in phases and grid_all:
        print(f"\n{'=' * 70}")
        print("COMBINING GRID ACROSS LAYERS -> ablation_grid_all.json")
        print("=" * 70)
        combine_ablation_grid(grid_all, results_dir)

    # -- Consolidate association stats into ONE CSV + depth curve --
    if ("analyze" in phases) and assoc_rows:
        print(f"\n{'=' * 70}")
        print("CONSOLIDATING ASSOCIATION STATS -> rq3_association_summary.csv")
        print("=" * 70)
        write_association_summary(assoc_rows, results_dir)

    print(f"\n{'=' * 70}")
    print("DONE")
    print(f"Results saved to: {results_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
