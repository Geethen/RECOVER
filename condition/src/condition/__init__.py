"""Condition and trajectory of abandoned cropland from AlphaEarth annual embeddings.

The package behind the RECOVER article (abandoned cropland in South Africa).

  condition   degree of regeneration (DoR): mean cosine distance to the k nearest
              near-natural and transformed reference points in a shrunk-whitened
              metric, with a bootstrap 95% interval and a class
              (condition.core, condition.whiten; the deployed South African
              version is workflow/common/scorer.py). condition.core is copied unchanged from
              DegreeofRecovery/paper_release/src/degree_of_recovery.

  trajectory  Theil-Sen slope and Mann-Kendall test on annual series
              (condition.trend).

The package began as a forest-condition pipeline for Norway. condition/README.md
lists the modules the article uses and the ones it does not.
"""

from condition.core import (
    EPS,
    bootstrap_ci,
    classify,
    cosine_dist,
    cosine_dists_to_set,
    knn_score,
    median_score,
)
from condition.trend import theil_sen_mann_kendall, classify_trend

__all__ = [
    "EPS",
    "bootstrap_ci",
    "classify",
    "cosine_dist",
    "cosine_dists_to_set",
    "knn_score",
    "median_score",
    "theil_sen_mann_kendall",
    "classify_trend",
]
