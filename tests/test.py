import csv
import json
import sys
from functools import partial
from math import inf, isclose, log, log2, nextafter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import group_summary, query_coverage, query_diagnostics
from bonus import BONUS_COMPARISONS, score_title_only
from experiments import (COMPARISONS, RESULTS_DIR, load_split, run_development,
                         run_frozen, run_system, select_parameter, verify_dataset_checksum)
from metrics import NDCG_TOLERANCE, compare_ndcg, macro_average, ndcg_at_10, reciprocal_rank_at_10
from preprocess import clean_html, collect_splits, process_candidate, tokenize
from scoring import explain_scores, proximity_feature, rank_candidates, score_s0, score_s1, score_s2, title_feature


def test_preprocessing():
    assert clean_html("Red<b>Hat</b><br>Sale") == "Red Hat Sale"
    assert clean_html("<p>A &amp; B &#33; &lt;x&gt; &nbsp; C</p>") == "A & B ! <x> \xa0 C"
    assert clean_html("<script>hidden</script>Red<style>.hidden {color:red}</style>Hat") == "Red Hat"
    assert clean_html("") == ""
    assert clean_html(None) == ""
    assert tokenize("  The RED,\tHat!\nAND red  ") == ["the", "red,", "hat!", "and", "red"]

    row = {"id": "007", "product_title": "<b>Red</b> Hat!", "product_description": "Red <b>the</b> hat red, RED",
           "median_relevance": "4", "relevance_variance": "0.25"}
    candidate = process_candidate(row, "D001", "red hat red", ["red", "hat"])
    assert candidate["document_id"] == "007"
    assert candidate["original_description"] == row["product_description"]
    assert candidate["cleaned_title"] == "Red Hat!"
    assert candidate["title_tokens"] == ["red", "hat!"]
    assert candidate["cleaned_description"] == "Red the hat red, RED"
    assert candidate["body_length"] == 5
    assert candidate["body_hits"] == {"red": [0, 4], "hat": [2]}
    assert candidate["anchors"] == []
    assert candidate["median_relevance"] == 4
    assert candidate["relevance"] == 3

    for description in ("", None):
        missing = process_candidate(dict(row, product_description=description), "D001", "red hat red", ["red", "hat"])
        assert missing["original_description"] == missing["cleaned_description"] == ""
        assert missing["body_length"] == 0
        assert missing["body_hits"] == {}
        assert missing["document_id"] == "007"
        assert missing["median_relevance"] == 4
        assert missing["relevance"] == 3


def test_splits():
    row = {"product_title": "Red Hat", "product_description": "", "median_relevance": "2", "relevance_variance": "0"}
    query_texts = ["red hat red"] + [f"query {i}" for i in range(99, -1, -1)]
    rows = [dict(row, id=str(i), query=f" {query} ") for i, query in enumerate(query_texts)]
    rows.insert(2, dict(row, id="early", query=query_texts[0]))
    rows.extend([dict(row, id="late_dev", query=query_texts[49]), dict(row, id="late_eval", query=query_texts[50])])
    candidates, queries, missing_counts = collect_splits(rows)

    for split, prefix, start in (("development", "D", 0), ("evaluation", "E", 50)):
        expected = [{"query_id": f"{prefix}{i + 1:03d}", "query": query}
                    for i, query in enumerate(query_texts[start:start + 50])]
        assert queries[split] == expected
        selected = {query["query"] for query in expected}
        expected_ids = [row["id"] for row in rows if row["query"].strip() in selected]
        assert [candidate["document_id"] for candidate in candidates[split]] == expected_ids
        assert missing_counts[split] == {"title": 0, "description": len(expected_ids)}
    assert len(candidates["development"]) == 52
    assert len(candidates["evaluation"]) == 51
    assert candidates["development"][0]["query_terms"] == ["red", "hat"]
    assert candidates["development"][-1]["query_id"] == "D050"
    assert candidates["evaluation"][-1]["query_id"] == "E001"
    assert set(c["query"] for c in candidates["development"]).isdisjoint(c["query"] for c in candidates["evaluation"])

    root = RESULTS_DIR.parent
    with (root / "data" / "raw" / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        raw_candidates, raw_queries, raw_missing = collect_splits(csv.DictReader(source))
    manifest = json.loads((root / "data" / "processed" / "manifest.json").read_text(encoding="utf-8"))
    assert raw_queries == manifest["queries"]
    assert raw_missing == manifest["missing_text_counts"]

    for split, prefix, count, missing in (("development", "D", 2100, 520), ("evaluation", "E", 2051, 479)):
        groups = load_split(split)
        assert list(groups) == [f"{prefix}{i:03d}" for i in range(1, 51)]
        assert len(raw_candidates[split]) == sum(len(group) for group in groups.values()) == count
        assert sum(not c["cleaned_description"] for group in groups.values() for c in group) == missing
        for query in raw_queries[split]:
            qid = query["query_id"]
            assert all(c["query"] == query["query"] for c in groups[qid])
            assert [c for c in raw_candidates[split] if c["query_id"] == qid] == groups[qid]
    assert set(q["query"] for q in raw_queries["development"]).isdisjoint(q["query"] for q in raw_queries["evaluation"])
    assert set(c["document_id"] for c in raw_candidates["development"]).isdisjoint(
        c["document_id"] for c in raw_candidates["evaluation"])


def test_parameter_selection():
    trials = {0.5: {"means": {"ndcg_at_10": 0.7}},
              1.0: {"means": {"ndcg_at_10": 0.8}},
              2.0: {"means": {"ndcg_at_10": 0.75}}}
    assert select_parameter(trials) == 1.0

    trials[0.5]["means"]["ndcg_at_10"] = 0.8
    assert select_parameter(trials) == 0.5

    # Start from zero to test the exact floating-point tolerance boundary.
    for difference, expected in ((nextafter(1e-12, 0), 0.5), (1e-12, 0.5),
                                 (nextafter(1e-12, inf), 1.0)):
        boundary = {1.0: {"means": {"ndcg_at_10": difference}},
                    0.5: {"means": {"ndcg_at_10": 0.0}}}
        assert select_parameter(boundary) == expected
        comparison = compare_ndcg({"D001": difference}, {"D001": 0.0})
        assert comparison == ({"wins": 0, "ties": 1, "losses": 0} if expected == 0.5
                              else {"wins": 1, "ties": 0, "losses": 0})
    assert NDCG_TOLERANCE == 1e-12

    evaluation = load_split("evaluation")
    mixed = load_split("development")
    mixed["E001"] = evaluation["E001"]
    for groups in (evaluation, mixed):
        try:
            run_development(groups)
        except ValueError as error:
            assert "Only development queries" in str(error)
        else:
            assert False, "Development tuning accepted evaluation queries."


def test_scoring():
    candidate = {
        "query_terms": ["red", "hat", "red"],
        "body_length": 14,
        "body_hits": {"red": [0, 13, 13], "hat": [10]},
        "title_tokens": ["red", "red", "cap"],
    }

    scores = explain_scores(candidate, 0.5, 0.5)
    body = (log(3) + log(2)) / 514
    title = log(3) / 13

    assert scores["body_frequencies"] == {"red": 2, "hat": 1}
    assert scores["title_missing_terms"] == ["hat"]
    assert scores["shortest_window"] == {"start": 10, "end": 13, "length": 4}
    assert isclose(scores["C"], 0.5, rel_tol=1e-12, abs_tol=1e-15)
    assert isclose(scores["S0"], body, rel_tol=1e-12, abs_tol=1e-15)
    assert isclose(scores["S1"], body + 0.5 * title, rel_tol=1e-12, abs_tol=1e-15)
    assert isclose(scores["S2"], (body + 0.5 * title) * 1.25, rel_tol=1e-12, abs_tol=1e-15)

    assert isclose(score_title_only(candidate), title, rel_tol=1e-12, abs_tol=1e-15)
    assert score_title_only(candidate) == scores["T"] == scores["title_only"]
    assert score_title_only(dict(candidate, title_tokens=[])) == 0

    assert proximity_feature(["red"], {"red": [0]}) == 0
    assert proximity_feature(["a", "b", "c"], {"a": [0], "c": [1]}) == 0
    hits = {"a": [0, 9], "b": [5, 8], "c": [7]}
    assert proximity_feature(["a", "b", "c"], hits) == 1


def test_coverage_and_rankings():
    empty = {
        "document_id": "2", "query_terms": ["red", "hat"], "title_tokens": ["hat"],
        "cleaned_description": "", "body_length": 0, "body_hits": {}, "relevance": 1,
    }
    partial = dict(empty, document_id="10", cleaned_description="red", body_length=1, body_hits={"red": [0]}, relevance=0)
    complete = dict(empty, document_id="3", cleaned_description="red hat", body_length=2, body_hits={"red": [0], "hat": [1]})

    assert score_s0(empty) == 0
    assert isclose(score_s0(partial), log(2) / 501, rel_tol=1e-12, abs_tol=1e-15)

    coverage = query_coverage([empty, partial])
    assert coverage["group"] == "B"
    assert isclose(coverage["missing_description_percentage"], 50, rel_tol=1e-12, abs_tol=1e-15)
    assert isclose(coverage["mean_title_term_coverage"], 0.5, rel_tol=1e-12, abs_tol=1e-15)
    assert coverage["zero_proximity_proportion"] == 1
    assert query_coverage([empty, complete])["group"] == "A"
    assert query_coverage([dict(partial, query_terms=["red"])])["group"] == "A"

    ranking = rank_candidates([empty, partial], score_title_only)
    assert [item["candidate"]["document_id"] for item in ranking] == ["10", "2"]

    groups = {"D001": [empty, partial]}
    results = run_frozen(groups, {"title_weight": 0.5, "proximity_lambda": 0.5})
    assert results["S1"] == results["S2"]

    bonus = run_system(groups, score_title_only)
    assert isclose(bonus["means"]["ndcg_at_10"], 1 / log2(3), rel_tol=1e-12, abs_tol=1e-15)
    assert isclose(bonus["means"]["mrr_at_10"], 0.5, rel_tol=1e-12, abs_tol=1e-15)

    diagnostics = [{"query_id": "D001", **coverage}]
    summaries = group_summary(diagnostics, results, [("S2", "S1")])
    assert summaries[0]["num_queries"] == 0
    assert summaries[0]["s0_mean_ndcg_at_10"] is None
    assert summaries[1]["mean_s2_minus_s1_ndcg_at_10"] == 0


def test_metrics():
    assert ndcg_at_10([3, 2, 1]) == 1
    assert ndcg_at_10([0, 0]) == 0
    #the best candidate is outside the top ten still contributes to IDCG
    assert isclose(ndcg_at_10([1] + [0] * 9 + [3]), 1 / (7 + 1 / log2(3)), rel_tol=1e-12, abs_tol=1e-15)

    assert isclose(reciprocal_rank_at_10([0, 0, 1]), 1 / 3, rel_tol=1e-12, abs_tol=1e-15)
    assert reciprocal_rank_at_10([0] * 10 + [3]) == 0

    averages = macro_average({
        "D001": {"ndcg_at_10": 1, "mrr_at_10": 0.5},
        "D002": {"ndcg_at_10": 0, "mrr_at_10": 0},
    })
    assert averages == {"ndcg_at_10": 0.5, "mrr_at_10": 0.25}


def test_development_results():
    config = json.loads((RESULTS_DIR / "config.json").read_text(encoding="utf-8"))
    groups = load_split("development")
    systems, trials, weight, proximity_lambda = run_development(groups)
    assert weight == config["title_weight"]
    assert proximity_lambda == config["proximity_lambda"]

    expected_grid = [("S1", 0.5, 0, ""), ("S1", 1, 0, ""), ("S1", 2, 0, ""),
                     ("S2", weight, 0, 0), ("S2", weight, 0, 0.5), ("S2", weight, 0, 1)]
    assert [trial[:4] for trial in trials] == expected_grid
    assert [trial[6] for trial in trials] == [True, False, False, False, True, False]
    assert all(trial[4] == 50 for trial in trials)

    directory = RESULTS_DIR / "development"
    saved = read_artifact(directory, "development_trials.csv")
    assert len(saved) == len(trials) == 6
    for row, trial in zip(saved, trials):
        system, title_weight, anchor_weight, lam, count, ndcg, selected = trial
        assert row["dataset"] == "CF"
        assert row["split"] == "development"
        assert row["system"] == system
        assert float(row["title_weight"]) == title_weight
        assert float(row["anchor_weight"]) == anchor_weight
        assert (float(row["proximity_lambda"]) if row["proximity_lambda"] else "") == lam
        assert int(row["num_queries"]) == count
        scorer = (partial(score_s1, title_weight=title_weight) if system == "S1" else
                  partial(score_s2, title_weight=title_weight, proximity_lambda=lam))
        reproduced = run_system(groups, scorer)["means"]["ndcg_at_10"]
        assert isclose(reproduced, float(row["mean_ndcg_at_10"]), rel_tol=1e-12, abs_tol=1e-15)
        assert isclose(ndcg, reproduced, rel_tol=1e-12, abs_tol=1e-15)
        assert row["selected"] == str(selected)

    expected = {
        "S0": (0.7373361120284375, 0.98),
        "S1": (0.8061130390404453, 0.95),
        "S2": (0.8158638145279676, 0.97),
    }
    for system, (ndcg, mrr) in expected.items():
        assert isclose(systems[system]["means"]["ndcg_at_10"], ndcg, rel_tol=1e-12, abs_tol=1e-15)
        assert isclose(systems[system]["means"]["mrr_at_10"], mrr, rel_tol=1e-12, abs_tol=1e-15)

    verify_result_artifacts(directory, groups, systems, COMPARISONS)
    systems = run_frozen(groups, config)
    verify_result_artifacts(directory, groups, systems, COMPARISONS)
    diagnostics = query_diagnostics(groups, systems)
    verify_rows(directory, "query_diagnostics.csv", diagnostics, ("query_id",))
    verify_rows(directory, "diagnostic_groups.csv",
                group_summary(diagnostics, systems, COMPARISONS), ("group",))
    verify_bonus_artifacts("development", groups, systems, diagnostics)


def read_artifact(directory, filename):
    with (directory / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def verify_rows(directory, filename, expected, keys):
    actual = read_artifact(directory, filename)
    actual_by_key = {tuple(row[key] for key in keys): row for row in actual}
    assert len(actual) == len(actual_by_key) == len(expected)
    for row in expected:
        saved = actual_by_key[tuple(str(row[key]) for key in keys)]
        assert set(saved) == {"dataset", "split", *row}
        assert saved["dataset"] == "CF" and saved["split"] == directory.name
        for key, value in row.items():
            if isinstance(value, float):
                assert isclose(value, float(saved[key]), rel_tol=1e-12, abs_tol=1e-15)
            else:
                assert saved[key] == str(value)


def verify_result_artifacts(directory, groups, systems, comparisons):
    rankings = read_artifact(directory, "rankings.csv")
    metrics = read_artifact(directory, "per_query.csv")
    summary = read_artifact(directory, "summary.csv")
    assert len(rankings) == sum(len(ranking) for result in systems.values()
                                for ranking in result["rankings"].values())
    assert len(metrics) == sum(len(result["per_query"]) for result in systems.values())
    assert len(summary) == len(systems)

    for result in systems.values():
        assert result["rankings"].keys() == result["per_query"].keys() == groups.keys()
        for query_id, candidates in groups.items():
            ranking = result["rankings"][query_id]
            assert [item["rank"] for item in ranking] == list(range(1, len(candidates) + 1))
            assert sorted(item["candidate"]["document_id"] for item in ranking) == sorted(
                candidate["document_id"] for candidate in candidates)

    for row in rankings:
        assert row["dataset"] == "CF" and row["split"] == directory.name
        item = systems[row["system"]]["rankings"][row["query_id"]][int(row["rank"]) - 1]
        assert item["rank"] == int(row["rank"])
        assert item["candidate"]["document_id"] == row["doc_id"]
        assert isclose(item["score"], float(row["score"]), rel_tol=1e-12, abs_tol=1e-15)
    assert len({(r["system"], r["query_id"], r["rank"]) for r in rankings}) == len(rankings)

    for row in metrics:
        assert row["dataset"] == "CF" and row["split"] == directory.name
        actual = systems[row["system"]]["per_query"][row["query_id"]]
        assert isclose(actual["ndcg_at_10"], float(row["ndcg_at_10"]), rel_tol=1e-12, abs_tol=1e-15)
        assert isclose(actual["mrr_at_10"], float(row["mrr_at_10"]), rel_tol=1e-12, abs_tol=1e-15)
    assert len({(r["system"], r["query_id"]) for r in metrics}) == len(metrics)

    for row in summary:
        assert row["dataset"] == "CF" and row["split"] == directory.name
        result = systems[row["system"]]
        assert len(result["per_query"]) == int(row["num_queries"])
        assert isclose(result["means"]["ndcg_at_10"], float(row["mean_ndcg_at_10"]), rel_tol=1e-12, abs_tol=1e-15)
        assert isclose(result["means"]["mrr_at_10"], float(row["mrr_at_10"]), rel_tol=1e-12, abs_tol=1e-15)
    assert {row["system"] for row in summary} == systems.keys()

    expected = []
    for system, baseline in comparisons:
        scores = {q: m["ndcg_at_10"] for q, m in systems[system]["per_query"].items()}
        reference = {q: m["ndcg_at_10"] for q, m in systems[baseline]["per_query"].items()}
        expected.append({"comparison": f"{system} - {baseline}", "num_queries": len(scores),
                         **compare_ndcg(scores, reference)})
    verify_rows(directory, "comparisons.csv", expected, ("comparison",))


def test_evaluation_results():
    config = json.loads((RESULTS_DIR / "config.json").read_text(encoding="utf-8"))
    verify_dataset_checksum(config)
    trials = read_artifact(RESULTS_DIR / "development", "development_trials.csv")
    assert len(trials) == 6
    selected = {row["system"]: row for row in trials if row["selected"] == "True"}
    assert float(selected["S1"]["title_weight"]) == config["title_weight"]
    assert float(selected["S2"]["proximity_lambda"]) == config["proximity_lambda"]

    groups = load_split("evaluation")
    systems = run_frozen(groups, config)
    directory = RESULTS_DIR / "evaluation"
    verify_result_artifacts(directory, groups, systems, COMPARISONS)
    diagnostics = query_diagnostics(groups, systems)
    verify_rows(directory, "query_diagnostics.csv", diagnostics, ("query_id",))
    verify_rows(directory, "diagnostic_groups.csv",
                group_summary(diagnostics, systems, COMPARISONS), ("group",))

    verify_bonus_artifacts("evaluation", groups, systems, diagnostics)


def verify_bonus_artifacts(split, groups, systems, diagnostics):
    bonus = {"S0": systems["S0"], "S1": systems["S1"],
             "title_only": run_system(groups, score_title_only)}
    directory = RESULTS_DIR / "bonus" / split
    verify_result_artifacts(directory, groups, bonus, BONUS_COMPARISONS)
    verify_rows(directory, "diagnostic_groups.csv",
                group_summary(diagnostics, bonus, BONUS_COMPARISONS), ("group",))

    for candidates in groups.values():
        for candidate in candidates:
            expected = title_feature(candidate["query_terms"], candidate["title_tokens"])
            assert score_title_only(candidate) == expected
            altered = dict(candidate, body_length=0, body_hits={}, cleaned_description="")
            assert score_title_only(altered) == expected
            assert score_title_only(dict(candidate, title_tokens=[])) == 0
            terms = candidate["query_terms"]
            adjacent = dict(candidate, body_length=len(terms),
                            body_hits={term: [i] for i, term in enumerate(terms)})
            assert score_title_only(adjacent) == expected
            if len(terms) >= 2:
                assert proximity_feature(terms, adjacent["body_hits"]) == 1

            repeated = dict(candidate, query_terms=terms * 2)
            assert score_title_only(repeated) == expected


if __name__ == "__main__":
    test_preprocessing()
    test_splits()
    test_parameter_selection()
    test_scoring()
    test_coverage_and_rankings()
    test_metrics()
    test_development_results()
    test_evaluation_results()
    print("Preprocessing, splits, parameter selection, scoring, coverage, metrics, development, evaluation and title-only checks passed.")
