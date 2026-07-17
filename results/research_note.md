# Pilot Research Note

**Title:** Temporal KG Retrieval vs. Embedding Baseline for Conversational Movie Recommendation

**Date:** 2026-07-16  
**Status:** Exploratory pilot — preliminary signal only. See [Ties Audit](ties_analysis.md) before citing results.

---

## Research Question

On multi-turn conversations from the ReDial dataset, does a temporal-KG-based
retriever achieve higher Recall@5 / NDCG@5 for the next recommended movie than
a static Sentence-BERT + cosine similarity baseline — particularly in
conversations where the user's preferences shift across turns?

---

## Method (Condensed)

**Dataset:** ReDial (Li et al., 2018) — Wizard-of-Oz movie recommendation dialogues.  
**Pilot subset:** 100 conversations (≥5 turns, stratified by length; seed=42).  
**Total retrieval queries:** 294 (one per recommender turn that has a ground-truth movie).  
**Candidate pool:** 428 unique movies from the subset vocabulary (closed pool).

**Baseline:** All seeker utterances up to turn *t* encoded as a mean-pooled
Sentence-BERT embedding (`all-MiniLM-L6-v2`, 384-dim). Movies ranked by cosine similarity.

**Temporal KG Retriever:** Same embedding rescored by a multiplicative temporal bonus:

> score(m) = cosine\_sim(context, movie) × (1 + Σₜ \[sentiment(t) × exp(−λ × Δt)\])

Three λ values tested: [0.1, 0.3, 0.7]. Results below use λ=0.3 unless noted.  
Sentiment triples extracted rule-based from gold @movie\_id annotations (no LLM).

**Drift detection:** Heuristic — H1 (sentiment reversal on same movie) + H2 (contradiction
keywords). Flagged 6 conversations as drift, 94 as no-drift.

**Evaluation:** Recall@K, NDCG@K, MRR. Statistical test: paired Wilcoxon signed-rank
(per-conversation averages, non-parametric). Effect size: rank-biserial correlation *r*.
Bonferroni threshold for 6 tests: p < 0.0083.

---

## Results

### Table 1 — Retrieval Metrics (λ=0.3) with Random-Baseline Reference

> **Random baseline** (expected values for uniform random ranking over 428 candidates):
> Recall@K = K/428. These serve as a chance-level reference; all learned models beat chance.

| Group | Retriever | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | MRR |
|-------|-----------|----------|----------|-----------|--------|-----|
| — | **Random (chance)** | 0.0023 | 0.0117 | 0.0234 | 0.0069 | 0.0142 |
| All | Embedding Baseline | 0.0170 | 0.0476 | 0.0918 | 0.0263 | 0.0332 |
| All | Temporal KG (λ=0.3) | 0.0272 | 0.0680 | 0.1088 | 0.0413 | 0.0477 |
| Drift †† | Embedding Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Drift †† | Temporal KG (λ=0.3) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| No-Drift | Embedding Baseline | 0.0183 | 0.0513 | 0.0989 | 0.0283 | 0.0357 |
| No-Drift | Temporal KG (λ=0.3) | 0.0293 | 0.0733 | 0.1172 | 0.0445 | 0.0513 |

**††** Drift split (N=6 conversations) is shown for transparency only; it is statistically
uninformative in this pilot. See [Section: Drift-Split Note](#drift-split-note).

*Random Recall@5 = 5/428 ≈ 0.0117; Recall@10 = 10/428 ≈ 0.0234; NDCG@5 ≈ 0.0069
(expected DCG under uniform rank, normalized); MRR ≈ H(428)/428 ≈ 0.0142.*

---

### Table 2 — Statistical Significance (All Conversations, λ=0.3)

> **Critical context (read before Table 2):** The Wilcoxon test operates on
> **conversation-level** average Recall@5 (100 pairs). Of these 100 pairs,
> **94 are exact ties** (Δ = 0.000) and are silently dropped by
> `scipy.stats.wilcoxon` under its default `zero_method='wilcox'`.
> The significance result and r=1.000 are computed on the remaining **6 non-tied pairs**,
> all of which favored the Temporal KG retriever. This must be read as
> "consistent signal in a very sparse subset," not "broad dataset-wide improvement."
> Full tie audit: see [ties_analysis.md](ties_analysis.md).

| Metric | Mean Δ (Temporal−Baseline) | p-value (wilcox) | p-value (pratt) | Effect Size r | N non-tied |
|--------|---------------------------|-----------------|----------------|---------------|------------|
| Recall@5 | +0.0203 | 0.0235 | 0.0143 | 1.000 [large] | **6 / 100** |
| NDCG@5  | +0.0115 | 0.1518 | — | 0.995 [large] | — |

*p (wilcox) = default scipy zero\_method, drops tied zeros before ranking.
p (pratt) = retains zeros in rank assignment — both methods agree on direction
(Δp = 0.009), confirming the result is not an artifact of tie-handling choice,
but it IS an artifact of the small non-tied N = 6.*

---

### Table 3 — Ties Audit Summary (Recall@5 per Split)

*From [ties_analysis.md](ties_analysis.md). Required reading alongside Table 2.*

| Split | N nominal | N non-tied (used in test) | Wins (T>B) | Losses (T<B) | Ties dropped | p-value | r |
|-------|-----------|--------------------------|------------|--------------|--------------|---------|---|
| All | 100 | **6** | 6 | 0 | **94** | 0.0235 | 1.000 |
| No-Drift | 94 | **6** | 6 | 0 | **88** | 0.0235 | 1.000 |
| Drift | 6 | **0** | 0 | 0 | **6** | 1.0000 | n/a |

**Rank-biserial arithmetic (All split):**  
All 6 non-tied pairs favoured Temporal; W⁺ = 21, W⁻ = 0.  
r = (21 − 0) / (21 + 0) = **1.000** — guaranteed by unanimity of 6 pairs, not by breadth.

---

### Table 4 — Lambda Sensitivity (Recall@5, All Conversations)

| λ | Mean Δ Recall@5 | p-value | Effect r | Significant? (α=0.05) |
|---|----------------|---------|----------|-----------------------|
| 0.1 | +0.0203 | 0.0235 | 1.000 | Yes |
| 0.3 | +0.0203 | 0.0235 | 1.000 | Yes |
| 0.7 | +0.0117 | 0.1025 | 1.000 | No |

*Note: This comparison is also built on N_non-tied = 6 pairs per split.
The λ=0.1 vs λ=0.7 ordering is directionally consistent but not statistically
distinguishable at this sample size. See Limitations.*

---

## Interpretation

### Overall Finding

The Temporal KG retriever consistently outperformed the Embedding Baseline in every
conversation where any metric difference was observed (6 out of 100 conversations,
all 6 favouring Temporal with zero losses). Both retrievers produced identical
Recall@5 in the remaining 94 conversations — most of these are cases where neither
system retrieved the target movie in the top 5, and the exponential-decay bonus
provided no lift.

**The Wilcoxon test's significant result (p = 0.0235) and r = 1.000 effect size
are driven by only 6 non-tied conversations out of 100 (94 were exact ties, mostly
both-zero, silently dropped by scipy's default zero_method). All 6 non-tied cases
favored the Temporal KG retriever with zero losses — a consistent but very sparse
signal, not a broad-based improvement across the dataset.**

The Pratt vs. Wilcox p-values (0.0143 vs 0.0235, Δ = 0.009) are close,
confirming this is not an artifact of tie-handling choice specifically. It is,
however, an artifact of a small non-tied N: with N_non-tied = 6, any unanimity
guarantees r = 1.000 by arithmetic, regardless of the magnitude of differences.

**Overall verdict: Directionally consistent but very sparse pilot signal.** This
motivates scaling to a larger dataset before drawing firm conclusions, rather than
serving as strong evidence on its own.

---

### Drift-Split Note

The heuristic drift detector flagged 6 conversations as preference-shifting.
Both retrievers scored 0.000 on all metrics for all 6 drift conversations.
As the Ties Audit confirms, there are **0 non-tied pairs** in this split —
meaning the Wilcoxon test is entirely uninformative (p = 1.000 is vacuous,
not "no effect"). This is not evidence that drift conversations are harder,
or that exponential decay fails on drift specifically; it is simply a consequence
of the tiny sample (N=6) and the overall sparsity of hits in this closed pool.

**The drift subset in this pilot is too small and produced no informative pairs.
It cannot support any conclusion about drift-handling. Scaling the drift-flagged
sample is a prerequisite for RQ2, not a conclusion this pilot can support.**

---

### Lambda Sensitivity

Moderate temporal memory (λ = 0.1–0.3) outperforms aggressive recency-only
weighting (λ = 0.7) directionally. This is consistent with the hypothesis that
earlier preference mentions retain predictive value. However, this comparison is
also based on the same 6 non-tied pairs per split, and the difference does not
reach significance at any correction threshold. It should be read as a weak
directional indicator, not a calibrated finding.

---

## Figure Notes

**`performance_comparison.png`** — Shows Recall@1/5/10 and NDCG@5 bar charts
by split. Note: The Drift split (N=6, 0 non-tied pairs, all zeros) is shown for
completeness only and is statistically uninformative. Both models are substantially
above the random-chance baseline (~1.2% Recall@5) in the All and No-Drift splits.

**`score_distributions.png`** — Score distribution plots (baseline vs. temporal).
Note: The large mass at score = 0.000 for both retrievers is expected and consistent
with the Ties Audit — most per-query Recall@5 values are zero (the target movie is
not retrieved in the top 5), which is why 94% of conversation-level pairs are tied.
Relative-improvement percentages should be read against this background sparsity.

**`lambda_sensitivity.png`** — Recall@5 gain across λ values. Note: This comparison
is built on the same 6 non-tied conversation pairs per λ. The ordering (λ=0.1 ≈
λ=0.3 > λ=0.7) is directionally consistent but not statistically distinguishable
within this pilot.

---

## Limitations

1. **Sparse non-tied signal (critical):**
   94 of 100 conversation-level Recall@5 pairs are exact ties (Δ = 0); the Wilcoxon
   test runs on N_non-tied = 6 only. The significant p-value and r=1.000 reflect
   consistent direction in a very small subset — not broad dataset coverage. Any
   claim of "temporal KG retrieval improves over embedding baseline" must be conditioned
   on this. See [ties_analysis.md](ties_analysis.md) for the full breakdown.

2. **Small drift sample (N=6, 0 informative pairs):**
   Drift conversations produce zero hits for both models, yielding no non-tied pairs
   and a vacuous Wilcoxon result. No conclusion about drift-handling can be made.
   A minimum of ~50 drift conversations with measurable hits would be needed.

3. **Closed, small candidate pool (428 movies):**
   The candidate pool is limited to movies mentioned in the 100-conversation subset.
   A real deployment would rank against all 50K+ ReDial movies (or a genre-filtered
   subset), making the task substantially harder and the absolute hit rates lower.

4. **Heuristic triple extraction (no LLM):**
   Rule-based sentiment classification has known failure modes: ambiguous phrasing,
   third-party references ("my friend loved it"), irony/sarcasm. An LLM-based
   extractor would likely improve triple precision.

5. **Heuristic drift detection (unvalidated):**
   H1 (sentiment reversal) and H2 (contradiction keywords) have not been evaluated
   against human annotations. False positives inflate the drift count without
   corresponding to real preference shifts.

6. **Single dataset:**
   ReDial is structured (Wizard-of-Oz), making it easier for keyword-based methods
   than organic conversation data. Cross-validation with INSPIRED2 or OpenDialKG
   would strengthen generalizability claims.

7. **No genre/attribute graph edges:**
   Movies are matched by title embedding only. Structural KG edges (genre, director,
   cast) would enable 2-hop preference propagation and richer retrieval signals.

---

## Next Steps (Motivated by This Pilot)

1. **Scale to ≥500 conversations** — to obtain enough non-tied and drift-flagged
   pairs for statistically meaningful tests. The 6% non-tied rate at N=100 means
   ~30 informative pairs at N=500; the 6% drift rate means ~30 drift conversations,
   enabling a usable Wilcoxon on that split.
2. **Negation-aware retrieval for drift conversations** — the current exponential-decay
   model does not engage with constraint/contradiction semantics. A negation-aware
   graph operator (or LLM reranker conditioned on the contradicted movies) is needed
   to make the drift split informative.
3. **Replace rule-based NER with LLM few-shot triple extraction.**
4. **Add genre/director structural edges** for 2-hop temporal propagation.
5. **Validate drift labels** with human annotators (Fleiss' κ target ≥ 0.6).
6. **Test on INSPIRED2** for cross-dataset generalization.
7. **Extend to Graph-RAG**: TKG subgraph → LLM reasoning → explanation generation.

---

## References

- Li, R. et al. (2018). Towards Deep Conversational Recommendations. *NeurIPS 2018*.
- Lee, J. et al. (2025). CAPER: Context-Aware Personalized Recommendation. *KDD 2025*.
- [WSDM 2026] RAG for Conversational Recommendation (citation pending).

---

*This note was originally auto-generated by `main_experiment.py` and subsequently
revised for statistical accuracy. All computed metric values are unchanged from the
original run. Interpretation has been corrected to reflect the Ties Audit findings
in [ties_analysis.md](ties_analysis.md). No scores were post-hoc adjusted or
selectively omitted.*
