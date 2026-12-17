import csv
import json
from functools import partial
from pathlib import Path

from metrics import (
    NDCG_TOLERANCE,
    compare_ndcg,
    macro_average,
    ndcg_at_10,
    reciprocal_rank_at_10,
)
from scoring import rank_candidates, score_s0, score_s1, score_s2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVELOPMENT_PATH = PROJECT_ROOT / "data" / "processed" / "development.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evaluation"
DATASET = "CF"
SPLIT = "development"
QUERY_COUNT = 50
TITLE_WEIGHTS = (0.5, 1, 2)
ANCHOR_WEIGHT = 0
PROXIMITY_LAMBDAS = (0, 0.5, 1)


def load_development(input_path):
    groups = {}
    with input_path.open(encoding="utf-8") as source:
        for line in source:
            candidate = json.loads(line)
            if not isinstance(candidate["document_id"], str):
                raise ValueError("Development document IDs must be strings.")
            groups.setdefault(candidate["query_id"], []).append(candidate)

    expected_ids = {f"D{number:03d}" for number in range(1, QUERY_COUNT + 1)}
    if groups.keys() != expected_ids:
        raise ValueError("Development data must contain exactly D001 through D050.")
    return groups


def run_system(groups, score_candidate):
    rankings = {}
    per_query = {}
    for query_id in sorted(groups):
        ranking = rank_candidates(groups[query_id], score_candidate)
        relevances = [item["candidate"]["relevance"] for item in ranking]
        rankings[query_id] = ranking
        per_query[query_id] = {
            "ndcg_at_10": ndcg_at_10(relevances),
            "mrr_at_10": reciprocal_rank_at_10(relevances),
        }

    return {
        "rankings": rankings,
        "per_query": per_query,
        "means": macro_average(per_query),
    }


def select_parameter(trials):
    means = {
        parameter: result["means"]["ndcg_at_10"]
        for parameter, result in trials.items()
    }
    highest = max(means.values())
    return min(
        parameter for parameter, score in means.items()
        if highest - score <= NDCG_TOLERANCE
    )


def write_csv(output_dir, filename, columns, rows):
    with (output_dir / filename).open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("dataset", "split", *columns))
        for row in rows:
            writer.writerow((DATASET, SPLIT, *row))


def write_results(output_dir, systems, trials):
    ranking_rows = []
    metric_rows = []
    summary_rows = []
    ndcg_by_system = {}
    for system, result in systems.items():
        for query_id, ranking in result["rankings"].items():
            for item in ranking:
                ranking_rows.append((
                    query_id, system, item["rank"],
                    item["candidate"]["document_id"], item["score"],
                ))

        ndcg_by_system[system] = {}
        for query_id, metrics in result["per_query"].items():
            ndcg = metrics["ndcg_at_10"]
            ndcg_by_system[system][query_id] = ndcg
            metric_rows.append((query_id, system, ndcg, metrics["mrr_at_10"]))

        means = result["means"]
        summary_rows.append((
            system, len(result["per_query"]), means["ndcg_at_10"], means["mrr_at_10"],
        ))

    comparison_rows = []
    for system, baseline in (("S1", "S0"), ("S2", "S1")):
        counts = compare_ndcg(ndcg_by_system[system], ndcg_by_system[baseline])
        comparison_rows.append((
            f"{system} - {baseline}", len(ndcg_by_system[system]),
            counts["wins"], counts["ties"], counts["losses"],
        ))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir, "rankings.csv", (
        "query_id", "system", "rank", "doc_id", "score",
    ), ranking_rows)
    write_csv(output_dir, "per_query.csv", (
        "query_id", "system", "ndcg_at_10", "mrr_at_10",
    ), metric_rows)
    write_csv(output_dir, "development_trials.csv", (
        "system", "title_weight", "anchor_weight", "proximity_lambda",
        "num_queries", "mean_ndcg_at_10", "selected",
    ), trials)
    write_csv(output_dir, "summary.csv", (
        "system", "num_queries", "mean_ndcg_at_10", "mrr_at_10",
    ), summary_rows)
    write_csv(output_dir, "comparisons.csv", (
        "comparison", "num_queries", "wins", "ties", "losses",
    ), comparison_rows)


def main():
    groups = load_development(DEVELOPMENT_PATH)
    s0 = run_system(groups, score_s0)

    title_trials = {}
    for weight in TITLE_WEIGHTS:
        scorer = partial(score_s1, title_weight=weight)
        title_trials[weight] = run_system(groups, scorer)
    title_weight = select_parameter(title_trials)

    proximity_trials = {}
    for trial_lambda in PROXIMITY_LAMBDAS:
        scorer = partial(
            score_s2, title_weight=title_weight, proximity_lambda=trial_lambda
        )
        proximity_trials[trial_lambda] = run_system(groups, scorer)
    proximity_lambda = select_parameter(proximity_trials)

    trials = []
    for weight, result in title_trials.items():
        trials.append((
            "S1", weight, ANCHOR_WEIGHT, "", len(result["per_query"]),
            result["means"]["ndcg_at_10"], weight == title_weight,
        ))
    for trial_lambda, result in proximity_trials.items():
        trials.append((
            "S2", title_weight, ANCHOR_WEIGHT, trial_lambda, len(result["per_query"]),
            result["means"]["ndcg_at_10"], trial_lambda == proximity_lambda,
        ))

    systems = {
        "S0": s0,
        "S1": title_trials[title_weight],
        "S2": proximity_trials[proximity_lambda],
    }
    write_results(RESULTS_DIR, systems, trials)

    print(f"Development results for {len(groups)} queries")
    print(f"Selected title weight {title_weight} and proximity lambda {proximity_lambda}")
    for system, result in systems.items():
        means = result["means"]
        print(
            f"{system}  nDCG@10 {means['ndcg_at_10']:.4f}"
            f"  MRR@10 {means['mrr_at_10']:.4f}"
        )


if __name__ == "__main__":
    main()
