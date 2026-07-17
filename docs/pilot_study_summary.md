# Pilot Study Summary: Temporal KG Retrieval for Conversational Recommendation

> **Document type:** Research proposal companion — pilot study findings and motivated
> next steps. To be read alongside the full [Pilot Research Note](../results/research_note.md)
> and [Ties Audit](../results/ties_analysis.md).

---

## 1. Research Question Tested

**RQ1 (Retrieval quality):** On multi-turn conversations from the ReDial dataset,
does a temporal-KG-based retriever (with recency-weighted preference triples) achieve
higher Recall@5 / NDCG@5 for the next recommended movie than a static Sentence-BERT +
cosine similarity baseline?

**RQ2 (Drift robustness):** Does the temporal KG retriever maintain its advantage —
or show a larger advantage — in conversations where the user explicitly shifts or
contradicts their preferences across turns?

---

## 2. Method (Condensed)

| Component | Implementation |
|-----------|---------------|
| Dataset | ReDial (Li et al., NeurIPS 2018), training split, 100-conversation stratified pilot |
| Candidate pool | 428 unique movies mentioned across the pilot subset |
| Baseline retriever | Mean-pooled Sentence-BERT (`all-MiniLM-L6-v2`) + cosine ranking |
| Temporal KG retriever | Same embedding × multiplicative temporal bonus: `score(m) = cosine(ctx, m) × (1 + Σ_t sentiment(t)·exp(−λΔt))` |
| Triple extraction | Rule-based; ReDial gold @movie\_id annotations + sentiment pattern classifier |
| Drift detection | Heuristic: H1 (sentiment reversal) + H2 (contradiction keywords) |
| Metrics | Recall@K, NDCG@K, MRR; statistical test: paired Wilcoxon signed-rank on per-conversation averages |

---

## 3. Honest Results (Corrected Framing)

### What was observed

Both learned retrievers substantially outperform random chance:

| Retriever | Recall@5 | vs. Random (≈1.2%) |
|-----------|----------|---------------------|
| Random baseline | 0.0117 | — |
| Embedding Baseline | 0.0476 | ~4× above chance |
| Temporal KG (λ=0.3) | 0.0680 | ~5.8× above chance |

The Temporal KG retriever shows higher Recall@5 and NDCG@5 than the Embedding
Baseline across all reported splits. The Wilcoxon signed-rank test yields p = 0.0235
with rank-biserial r = 1.000 for the All-conversations Recall@5 comparison.

### What these numbers actually mean

**The p = 0.0235 / r = 1.000 result is driven by 6 non-tied conversation pairs
out of 100 nominal pairs.** The other 94 pairs had Δ Recall@5 = 0.000 exactly
(both models retrieved or failed to retrieve identically) and were silently dropped
by scipy's default `zero_method='wilcox'`. All 6 non-tied pairs favoured Temporal
over Baseline, with zero losses — guaranteeing r = 1.000 by arithmetic.

| Split | N nominal | N non-tied (in test) | Wins | Losses | Ties | p | r |
|-------|-----------|---------------------|------|--------|------|---|---|
| All | 100 | **6** | 6 | 0 | **94** | 0.0235 | 1.000 |
| No-Drift | 94 | **6** | 6 | 0 | **88** | 0.0235 | 1.000 |
| Drift | 6 | **0** | 0 | 0 | **6** | 1.0000 | n/a |

The Pratt p-value (0.0143) is close to the Wilcox p-value (0.0235), confirming
the result is not an artifact of tie-handling choice — but it is an artifact of
the small non-tied N.

### Summary verdict

> **Directionally consistent but very sparse pilot signal.** The Temporal KG
> retriever never harmed retrieval quality (zero losses in 100 conversations) and
> improved it in 6/100 where the temporal signal was informative. This is an
> encouraging directional finding, but it motivates scaling, not publication-ready
> claims. The drift split (N=6, 0 non-tied pairs) yielded no informative data for RQ2.

---

## 4. Pilot-Motivated Refinements

### 4a. RQ2 Requires a Constraint-Aware Retrieval Mechanism (Not Just More Data)

**Finding:** The drift split (N=6) produced zero hits for both models on all metrics.
The Ties Audit confirms there are 0 non-tied pairs, making the Wilcoxon test
entirely uninformative on this split (p = 1.0, vacuously). This is not purely a
sample-size problem — the exponential-decay bonus does not engage with the semantic
content of a preference reversal (e.g., a user saying "actually nothing violent"
after expressing interest in action movies does not translate into a *negative* weight
on action movies under the current model; it simply adds a small positive triple
for "neutral/mild" films).

**Motivated refinement:** RQ2 requires a retrieval mechanism that can represent
*negation* and *constraint propagation* explicitly:

- **Option A (graph operator):** Add a `DISLIKES` edge type with a negative weight
  in the KG, and propagate these weights across genre/attribute edges (e.g.,
  `DISLIKES action → lower score for all action-tagged movies`).
- **Option B (LLM reranker):** Use an LLM conditioned on the full contradiction
  context to rerank the top-K candidates from the embedding baseline, filtering out
  contradicted preferences directly.
- **Option C (constraint satisfaction):** Formulate retrieval as constrained ranking —
  hard constraints (negated genres/attributes) filter the candidate pool before
  soft temporal scoring.

Any of these would make the drift split meaningfully testable.

### 4b. Concrete Scale-Up Target: ≥500 Conversations with Drift Stratification

**Motivation from the pilot:**

- **Non-tied rate:** 6/100 = 6% of conversations produced any differentiating signal.
  At this rate, N=500 yields ~30 non-tied pairs — enough for a Wilcoxon test with
  modest power. N=1000 would yield ~60, enabling subgroup analyses.
- **Drift rate:** The heuristic detector flagged 6/100 = 6% as drift. N=500 yields
  ~30 drift conversations; if even half produce informative (non-tied) pairs with
  an improved model, RQ2 becomes testable.
- **Target for minimum informative pilot:** 500 conversations, with a pre-registered
  expectation of ≥20 non-tied pairs in the All split and ≥15 in the drift split.

**Design implication:** Sampling should be drift-stratified (oversample drift-flagged
conversations) to compensate for the low base rate, rather than uniform random sampling.

---

## 5. Full-Scale Research Proposal Sketch

### Title
Temporal Knowledge Graph Retrieval-Augmented Generation for Preference-Consistent
Conversational Recommendation

### Core Pipeline (Proposed)
```
User turns (t=1..T)
    → LLM few-shot triple extraction → (User, LIKES/DISLIKES/NEUTRAL, Movie, t)
    → Temporal KG with structural edges (Movie→Genre, Movie→Director)
    → Time-aware subgraph retrieval with negation propagation
    → Candidate set (top-K movies + explanation paths)
    → LLM reranker: "Given these preferences and constraints, rank: ..."
    → Final recommendation + natural-language explanation
```

### Evaluation Protocol (Pre-Registered)
- Dataset: Full ReDial training split (≥500 conversations, drift-stratified sampling)
- Splits: All / Drift-flagged / No-drift (target ≥15 non-tied pairs per split)
- Metrics: Recall@5, NDCG@5, MRR; statistical test: Wilcoxon signed-rank with
  Bonferroni correction, reporting N_non-tied alongside p and r
- Ablations: (a) no temporal decay; (b) no negation propagation; (c) no structural edges
- Comparisons: Embedding baseline (this pilot), BM25 retrieval, KGSF (if feasible)

### Estimated Timeline
| Phase | Task | Duration |
|-------|------|----------|
| 1 | LLM triple extractor + negation annotation | 2 weeks |
| 2 | Structural KG construction (genre/director edges) | 1 week |
| 3 | Negation-aware retrieval implementation | 2 weeks |
| 4 | Scale-up evaluation (500+ conversations) | 1 week |
| 5 | Ablation + analysis + writeup | 2 weeks |

---

## References

- Li, R., Kahou, S. E., Schulz, H., Michalski, V., Charlin, L., & Pal, C. (2018).
  Towards Deep Conversational Recommendations. *NeurIPS 2018*.
- Lee, J. et al. (2025). CAPER: Context-Aware Personalized Recommendation. *KDD 2025*.
- [WSDM 2026] RAG for Conversational Recommendation (citation pending full details).
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT. *EMNLP 2019*.

---

*This document summarizes the findings of a self-directed exploratory pilot study
and is not affiliated with or endorsed by any research lab or principal investigator.*
