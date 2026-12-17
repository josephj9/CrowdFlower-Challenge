from math import log2
from statistics import mean


CUTOFF = 10
NDCG_TOLERANCE = 1e-12


def dcg_at_10(ranked_relevances):
    total = 0.0
    for rank, relevance in enumerate(ranked_relevances[:CUTOFF], start=1):
        total += (2 ** relevance - 1) / log2(rank + 1)
    return total


def idcg_at_10(all_relevances):
    return dcg_at_10(sorted(all_relevances, reverse=True))


def ndcg_at_10(ranked_relevances):
    """Use the full ranked candidate list to calculate the ideal ordering."""
    ideal = idcg_at_10(ranked_relevances)
    if ideal == 0:
        return 0.0
    return dcg_at_10(ranked_relevances) / ideal


def reciprocal_rank_at_10(ranked_relevances):
    for rank, relevance in enumerate(ranked_relevances[:CUTOFF], start=1):
        if relevance >= 1:
            return 1 / rank
    return 0.0


def macro_average(per_query):
    return {
        "ndcg_at_10": mean(result["ndcg_at_10"] for result in per_query.values()),
        "mrr_at_10": mean(result["mrr_at_10"] for result in per_query.values()),
    }


def compare_ndcg(system_scores, baseline_scores):
    """Compare two mappings from query IDs to unrounded nDCG@10 values."""
    if system_scores.keys() != baseline_scores.keys():
        raise ValueError("Both systems must have scores for the same query IDs.")

    counts = {"wins": 0, "ties": 0, "losses": 0}
    for query_id, score in system_scores.items():
        difference = score - baseline_scores[query_id]
        if difference > NDCG_TOLERANCE:
            counts["wins"] += 1
        elif difference < -NDCG_TOLERANCE:
            counts["losses"] += 1
        else:
            counts["ties"] += 1
    return counts
