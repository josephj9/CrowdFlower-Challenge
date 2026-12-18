import argparse
import csv
import hashlib
import json
import shutil
from functools import partial
from pathlib import Path

from analysis import group_summary, query_diagnostics
from bonus import BONUS_COMPARISONS, score_title_only
from metrics import (
    NDCG_TOLERANCE,
    compare_ndcg,
    macro_average,
    ndcg_at_10,
    reciprocal_rank_at_10,
)
from scoring import rank_candidates, score_s0, score_s1, score_s2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation"
DATASET = "CF"
SPLIT_PREFIXES = {"development": "D", "evaluation": "E"}
COMPARISONS = (("S1", "S0"), ("S2", "S1"))
QUERY_COUNT = 50
TITLE_WEIGHTS = (0.5, 1, 2)
ANCHOR_WEIGHT = 0
PROXIMITY_LAMBDAS = (0, 0.5, 1)


def expected_query_ids(split):
    prefix = SPLIT_PREFIXES[split]
    return {f"{prefix}{number:03d}" for number in range(1, QUERY_COUNT + 1)}


def load_split(split):
    input_path = PROCESSED_DIR / f"{split}.jsonl"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    groups = {}
    with input_path.open(encoding="utf-8") as source:
        for line in source:
            candidate = json.loads(line)
            if not isinstance(candidate["document_id"], str):
                raise ValueError("Document IDs must be strings.")
            groups.setdefault(candidate["query_id"], []).append(candidate)

    if groups.keys() != expected_query_ids(split):
        raise ValueError(f"Unexpected query IDs for {split}.")
    candidate_count = sum(len(candidates) for candidates in groups.values())
    if candidate_count != manifest["candidate_counts"][split]:
        raise ValueError(f"Candidate count differs from the manifest for {split}.")
    for query_id, candidates in groups.items():
        document_ids = {candidate["document_id"] for candidate in candidates}
        if len(document_ids) != len(candidates):
            raise ValueError(f"Duplicate document ID in {query_id}.")
    return groups


def verify_dataset_checksum(config):
    provenance = config["provenance"]
    raw_path = PROJECT_ROOT / provenance["file"]
    checksum = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if checksum != provenance["sha256"]:
        raise ValueError(f"Raw dataset SHA-256 for {raw_path} differs from config.json.")
    if checksum != manifest["sha256"]:
        raise ValueError(f"Raw dataset SHA-256 for {raw_path} differs from manifest.json.")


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


def write_csv(output_dir, split, filename, columns, rows):
    with (output_dir / filename).open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("dataset", "split", *columns))
        for row in rows:
            writer.writerow((DATASET, split, *row))


def write_diagnostics(output_dir, split, filename, rows):
    columns = list(rows[0])
    values = ([row[column] for column in columns] for row in rows)
    write_csv(output_dir, split, filename, columns, values)


def write_results(output_dir, split, systems, comparisons):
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
    for system, baseline in comparisons:
        counts = compare_ndcg(ndcg_by_system[system], ndcg_by_system[baseline])
        comparison_rows.append((
            f"{system} - {baseline}", len(ndcg_by_system[system]),
            counts["wins"], counts["ties"], counts["losses"],
        ))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir, split, "rankings.csv", (
        "query_id", "system", "rank", "doc_id", "score",
    ), ranking_rows)
    write_csv(output_dir, split, "per_query.csv", (
        "query_id", "system", "ndcg_at_10", "mrr_at_10",
    ), metric_rows)
    write_csv(output_dir, split, "summary.csv", (
        "system", "num_queries", "mean_ndcg_at_10", "mrr_at_10",
    ), summary_rows)
    write_csv(output_dir, split, "comparisons.csv", (
        "comparison", "num_queries", "wins", "ties", "losses",
    ), comparison_rows)


def run_development(groups):
    if groups.keys() != expected_query_ids("development"):
        raise ValueError("Only development queries can be used for tuning.")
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
    return systems, trials, title_weight, proximity_lambda


def run_frozen(groups, config):
    title_weight = config["title_weight"]
    fields = partial(score_s1, title_weight=title_weight)
    proximity = partial(
        score_s2, title_weight=title_weight, proximity_lambda=config["proximity_lambda"]
    )
    return {
        "S0": run_system(groups, score_s0),
        "S1": run_system(groups, fields),
        "S2": run_system(groups, proximity),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Ranking Lab experiments.")
    parser.add_argument("--split", choices=SPLIT_PREFIXES, default="development")
    split = parser.parse_args().split
    config = json.loads((RESULTS_DIR / "config.json").read_text(encoding="utf-8"))
    if config["anchor_weight"] != ANCHOR_WEIGHT:
        raise ValueError("CrowdFlower requires an anchor weight of zero.")

    if split == "evaluation":
        verify_dataset_checksum(config)

    groups = load_split(split)
    output_dir = RESULTS_DIR / split
    if split == "development":
        systems, trials, weight, proximity_lambda = run_development(groups)
        frozen_parameters = (config["title_weight"], config["proximity_lambda"])
        if (weight, proximity_lambda) != frozen_parameters:
            raise ValueError("Development winners differ from the frozen configuration.")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir, split, "development_trials.csv", (
            "system", "title_weight", "anchor_weight", "proximity_lambda",
            "num_queries", "mean_ndcg_at_10", "selected",
        ), trials)
    else:
        systems = run_frozen(groups, config)

    diagnostics = query_diagnostics(groups, systems)
    summaries = group_summary(diagnostics, systems, COMPARISONS)
    write_results(output_dir, split, systems, COMPARISONS)
    write_diagnostics(output_dir, split, "query_diagnostics.csv", diagnostics)
    write_diagnostics(output_dir, split, "diagnostic_groups.csv", summaries)

    # Reuse both baseline rankings and the same Q3 membership for the ablation.
    bonus_dir = RESULTS_DIR / "bonus" / split
    bonus = {
        "S0": systems["S0"],
        "S1": systems["S1"],
        "title_only": run_system(groups, score_title_only),
    }
    bonus_summaries = group_summary(diagnostics, bonus, BONUS_COMPARISONS)
    write_results(bonus_dir, split, bonus, BONUS_COMPARISONS)
    write_diagnostics(bonus_dir, split, "diagnostic_groups.csv", bonus_summaries)
    shutil.copyfile(MANIFEST_PATH, RESULTS_DIR / "manifest.json")

    print(f"{split.capitalize()} results for {len(groups)} queries")
    print(f"Title weight {config['title_weight']} and lambda {config['proximity_lambda']}")
    all_systems = {**systems, "title_only": bonus["title_only"]}
    for system, result in all_systems.items():
        means = result["means"]
        print(
            f"{system}  nDCG@10 {means['ndcg_at_10']:.4f}"
            f"  MRR@10 {means['mrr_at_10']:.4f}"
        )


if __name__ == "__main__":
    main()
