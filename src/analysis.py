from statistics import mean

from metrics import macro_average
from scoring import proximity_feature


def query_coverage(candidates):
    """Measure coverage using distinct query terms and the original candidate pool."""
    terms = set(candidates[0]["query_terms"])
    count = len(candidates)
    missing = 0
    complete = 0
    title_matches = 0
    zero_proximity = 0

    for candidate in candidates:
        hits = candidate["body_hits"]
        if not candidate["cleaned_description"]:
            missing += 1
        if terms and all(hits.get(term) for term in terms):
            complete += 1
        title_matches += len(terms.intersection(candidate["title_tokens"]))
        if proximity_feature(terms, hits) == 0:
            zero_proximity += 1

    # Each candidate contributes its fraction of distinct terms found in the title.
    title_coverage = title_matches / (count * len(terms)) if terms else 0.0
    return {
        "group": "A" if complete else "B",
        "query_length": len(terms),
        "candidate_count": count,
        "missing_description_count": missing,
        "missing_description_percentage": 100 * missing / count,
        "complete_body_count": complete,
        "complete_body_proportion": complete / count,
        "mean_title_term_coverage": title_coverage,
        "zero_proximity_proportion": zero_proximity / count,
    }


def query_diagnostics(groups, systems):
    rows = []
    for query_id, candidates in sorted(groups.items()):
        ndcg = {
            name: result["per_query"][query_id]["ndcg_at_10"]
            for name, result in systems.items()
        }
        rows.append({
            "query_id": query_id,
            "query": candidates[0]["query"],
            **query_coverage(candidates),
            "s1_minus_s0_ndcg_at_10": ndcg["S1"] - ndcg["S0"],
            "s2_minus_s1_ndcg_at_10": ndcg["S2"] - ndcg["S1"],
        })
    return rows


def group_summary(diagnostics, systems, comparisons):
    rows = []
    for group in ("A", "B"):
        query_ids = [row["query_id"] for row in diagnostics if row["group"] == group]
        summary = {"group": group, "num_queries": len(query_ids)}

        # A group with no queries has undefined means, written as blank CSV fields.
        for name, result in systems.items():
            metrics = {qid: result["per_query"][qid] for qid in query_ids}
            averages = macro_average(metrics) if metrics else {}
            summary[f"{name.lower()}_mean_ndcg_at_10"] = averages.get("ndcg_at_10")
            summary[f"{name.lower()}_mrr_at_10"] = averages.get("mrr_at_10")

        for system, baseline in comparisons:
            differences = []
            for query_id in query_ids:
                score = systems[system]["per_query"][query_id]["ndcg_at_10"]
                reference = systems[baseline]["per_query"][query_id]["ndcg_at_10"]
                differences.append(score - reference)

            label = f"{system.lower()}_minus_{baseline.lower()}_ndcg_at_10"
            summary[f"mean_{label}"] = mean(differences) if differences else None
            summary[f"mean_absolute_{label}"] = (
                mean(abs(value) for value in differences) if differences else None
            )
        rows.append(summary)
    return rows
