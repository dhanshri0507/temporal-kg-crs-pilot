"""
src/stats.py
------------
Statistical significance testing for the pilot study.

Tests used:
  - Wilcoxon signed-rank test (non-parametric, paired)
      Chosen over paired t-test because:
        (a) sample size is small (N ≤ 100 conversations)
        (b) metric distributions (Recall@K) are non-Gaussian (bimodal: 0 or 1)
        (c) Wilcoxon is more robust under these conditions

  - Rank-biserial correlation (r_rb) as effect size
      Interprets the magnitude of the Wilcoxon result.
      Values: |r_rb| < 0.1 negligible, 0.1-0.3 small, 0.3-0.5 medium, >0.5 large
      Formula: r_rb = 1 - (2 * W) / (n * (n+1))
      where W = Wilcoxon test statistic, n = number of pairs

  Note on multiple comparisons:
      We test three λ values and two metrics (Recall@5, NDCG@5), giving 6 tests.
      A Bonferroni correction would require p < 0.05/6 ≈ 0.0083 for significance.
      We report uncorrected and Bonferroni-corrected thresholds both.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class SignificanceResult:
    metric_name      : str
    n_pairs          : int
    mean_diff        : float       # mean(temporal - baseline)
    std_diff         : float
    wilcoxon_stat    : float
    p_value          : float
    effect_size_r    : float       # rank-biserial correlation
    effect_label     : str         # "negligible", "small", "medium", "large"
    significant_005  : bool        # p < 0.05
    significant_bon  : bool        # p < 0.05 / n_tests (Bonferroni)
    n_tests          : int = 6     # total number of comparisons

    def __str__(self) -> str:
        lines = [
            f"\n  Metric        : {self.metric_name}",
            f"  N pairs       : {self.n_pairs}",
            f"  Mean diff     : {self.mean_diff:+.4f}  (temporal - baseline)",
            f"  Std diff      : {self.std_diff:.4f}",
            f"  Wilcoxon W    : {self.wilcoxon_stat:.3f}",
            f"  p-value       : {self.p_value:.4f}",
            f"  Effect size r : {self.effect_size_r:.3f}  [{self.effect_label}]",
            f"  Sig (α=0.05)  : {'YES ***' if self.significant_005 else 'no'}",
            f"  Sig (Bonf.)   : {'YES ***' if self.significant_bon  else 'no'}",
        ]
        return "\n".join(lines)


def _rank_biserial_correlation(statistic: float, n: int) -> float:
    """
    Rank-biserial correlation from Wilcoxon signed-rank test statistic.
    r_rb = 1 - (2 * W) / (n * (n + 1))
    """
    denom = n * (n + 1)
    if denom == 0:
        return 0.0
    return 1.0 - (2.0 * statistic) / denom


def _effect_label(r: float) -> str:
    a = abs(r)
    if a < 0.10:
        return "negligible"
    elif a < 0.30:
        return "small"
    elif a < 0.50:
        return "medium"
    else:
        return "large"


def wilcoxon_test(
    baseline_scores : List[float],
    temporal_scores : List[float],
    metric_name     : str,
    n_tests         : int = 6,
) -> SignificanceResult:
    """
    Run paired Wilcoxon signed-rank test between two score arrays.
    Handles edge cases: all-zero differences, too few pairs, etc.
    """
    b = np.array(baseline_scores, dtype=float)
    t = np.array(temporal_scores, dtype=float)
    diffs = t - b
    n = len(diffs)

    mean_diff = float(np.mean(diffs))
    std_diff  = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    # Edge case: all differences are zero → no test possible
    if np.all(diffs == 0) or n < 5:
        return SignificanceResult(
            metric_name   = metric_name,
            n_pairs       = n,
            mean_diff     = mean_diff,
            std_diff      = std_diff,
            wilcoxon_stat = 0.0,
            p_value       = 1.0,
            effect_size_r = 0.0,
            effect_label  = "negligible",
            significant_005 = False,
            significant_bon = False,
            n_tests       = n_tests,
        )

    try:
        result = stats.wilcoxon(
            t, b,
            alternative="two-sided",
            zero_method="wilcox",   # discard zero-difference pairs
        )
        W  = float(result.statistic)
        pv = float(result.pvalue)
    except ValueError:
        # Too few non-zero differences
        W, pv = 0.0, 1.0

    r_rb = _rank_biserial_correlation(W, n)

    return SignificanceResult(
        metric_name   = metric_name,
        n_pairs       = n,
        mean_diff     = mean_diff,
        std_diff      = std_diff,
        wilcoxon_stat = W,
        p_value       = pv,
        effect_size_r = r_rb,
        effect_label  = _effect_label(r_rb),
        significant_005 = pv < 0.05,
        significant_bon = pv < (0.05 / n_tests),
        n_tests       = n_tests,
    )


def run_all_tests(
    conv_scores_baseline : Dict[int, float],   # conv_id -> mean score
    conv_scores_temporal : Dict[int, float],
    metric_name          : str,
    n_tests              : int = 6,
) -> SignificanceResult:
    """
    Align conversation-level scores and run Wilcoxon test.
    Only conversations present in BOTH dicts are tested (paired).
    """
    common_ids = sorted(set(conv_scores_baseline) & set(conv_scores_temporal))
    b_arr = [conv_scores_baseline[i] for i in common_ids]
    t_arr = [conv_scores_temporal[i] for i in common_ids]
    return wilcoxon_test(b_arr, t_arr, metric_name, n_tests=n_tests)
