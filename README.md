# Temporal Knowledge Graph CRS Pilot Study

This repository contains the code and artifacts for the research pilot project: **Temporal Knowledge Graph Retrieval for Conversational Recommendation: A Toy Research Prototype using the ReDial Dataset**.

> **⚠️ CRITICAL NOTICE:** This project is an independent, exploratory pilot study. It is not affiliated with, sponsored by, or endorsed by any research laboratory, university, or Principal Investigator. 
> 
> **Results are preliminary and based on a small, highly sparse signal. Please read the [Ties Audit Analysis](results/ties_analysis.md) and the [Limitations Section](#limitations-and-caveats) before drawing or citing any conclusions.**

---

## 📌 Project Overview
The objective of this pilot study is to evaluate whether incorporating temporal knowledge into a graph-based retrieval pipeline improves conversational recommendation quality compared to a conventional embedding-based retriever. 

We construct user preferences as a dynamic Temporal Knowledge Graph (TKG) and rank candidate items using a combination of semantic similarity and exponential recency decay.

---

## 📊 Core Findings & Ties Audit

A Wilcoxon signed-rank test comparing the Temporal KG retriever against the Sentence-BERT baseline yielded a statistically significant improvement in Recall@5 ($p = 0.0235$, $r = 1.000$). However, our detailed **[Ties Audit (results/ties_analysis.md)](results/ties_analysis.md)** reveals:

1. **High Sparsity:** 94 out of 100 conversation-level pairs are **exact ties** ($\Delta = 0.000$) where both systems performed identically.
2. **True Sample Size:** Scipy's default Wilcoxon test drops tied pairs. Thus, the significance test and $r = 1.000$ effect size were computed on **only 6 non-tied conversations**.
3. **Consistency:** All 6 non-tied conversations favored the Temporal KG retriever (6 wins, 0 losses). While this consistency mathematically guarantees $r = 1.000$ on the non-tied subset, the signal is extremely sparse and confined to a small minority of the data.
4. **Drift split uninformative:** The Drift split ($N=6$ conversations) produced zero hits and zero non-tied pairs, meaning no statistical conclusions can be drawn about drift handling from this pilot.

For a full breakdown of the statistics, mathematical steps, and Pratt vs. Wilcox tie-handling sensitivity analysis, see the **[Ties Analysis Report](results/ties_analysis.md)**.
Detailed findings, random baselines, and sensitivity studies are in the **[Pilot Research Note](results/research_note.md)**.

---

## 🛠️ Codebase Structure

The project has a modular 6-part architecture:
* `main_experiment.py`: Main orchestrator executing the 11-step evaluation pipeline.
* `src/data_loader.py`: Handles downloading the ReDial dataset directly from the source and parsing it into length-stratified splits.
* `src/triple_extractor.py`: Extracts user preference triples (`LIKES`, `DISLIKES`, `NEUTRAL`) using gold ReDial movie mentions and rule-based sentiment patterns.
* `src/drift_detector.py`: Heuristically classifies conversations into preference-drift and no-drift splits.
* `src/retrievers.py`: Computes semantic matching using Sentence-Transformers and applies the dynamic recency decay bonus.
* `src/evaluation.py`: Computes metrics including Recall@K, NDCG@K, and MRR.
* `src/stats.py`: Executes Wilcoxon signed-rank significance tests and rank-biserial effect sizes.

---

## 🚀 Setup & Execution

### 1. Prerequisites
Ensure Python 3.10+ is installed. Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Running the Experiment
To run the evaluation pipeline with the default settings (100 conversation subset, seed 42):
```bash
python main_experiment.py --n_conv 100 --seed 42 --min_turns 5
```
*Note: The dataset will be downloaded directly from HuggingFace Hub during the first run and cached locally in `data/raw/`.*

---

## 🛑 Limitations and Caveats
* **Very Small N:** The statistical significance is based on 6 non-tied pairs. A much larger sample size (e.g. $N \ge 500$) is required to verify if these gains replicate.
* **No Negotiation/Negation Modeling:** Simple exponential decay is unable to resolve complex user contradictions (e.g., *"actually, nothing violent"*), leading to zero hits on drift-flagged dialogues.
* **Closed Candidate Pool:** Candidate retrieval is performed over the subset vocabulary (428 movies) rather than the full 50K+ ReDial movie catalog, which artificially inflates absolute hit rates.
* **Rule-based NLP:** Preference triples and sentiments are extracted via regular expressions, which can miss complex conversational nuances.

For detailed discussion on these points, refer to the **[Pilot Research Note Limitations Section](results/research_note.md#limitations)**.

---

## 📚 References & Acknowledgments
If you extend this work, please cite the foundational papers:
1. **ReDial Dataset:** Li, R., Kahou, S. E., Schulz, H., Michalski, V., Charlin, L., & Pal, C. (2018). *Towards Deep Conversational Recommendations.* Advances in Neural Information Processing Systems (NeurIPS 2018).
2. **CAPER Model:** Lee, J. et al. (2025). *Context-Aware Personalized Recommendation.* Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2025).
3. **RAG-CRS Guidance:** *RAG for Conversational Recommendation.* Proceedings of the ACM International Conference on Web Search and Data Mining (WSDM 2026).

---

## 📄 License
This codebase is released under the [MIT License](LICENSE). The ReDial dataset itself is governed by its own terms and license (refer to the [ReDial Website](https://redialdata.github.io/website/)).
