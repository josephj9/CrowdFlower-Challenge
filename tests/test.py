import csv
import json
import sys
from math import isclose, log, log2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis import group_summary, query_coverage
from bonus import score_title_only
from experiments import RESULTS_DIR, load_split, run_frozen, run_system
from metrics import macro_average, ndcg_at_10, reciprocal_rank_at_10
from scoring import explain_scores, proximity_feature, rank_candidates, score_s0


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
    assert scores["C"] == 0.5
    assert isclose(scores["S0"], body)
    assert isclose(scores["S1"], body + 0.5 * title)
    assert isclose(scores["S2"], (body + 0.5 * title) * 1.25)
    assert isclose(score_title_only(candidate), title)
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
    partial = dict(
        empty, document_id="10", cleaned_description="red",
        body_length=1, body_hits={"red": [0]}, relevance=0,
    )
    complete = dict(
        empty, document_id="3", cleaned_description="red hat",
        body_length=2, body_hits={"red": [0], "hat": [1]},
    )
    assert score_s0(empty) == 0
    assert isclose(score_s0(partial), log(2) / 501)
    coverage = query_coverage([empty, partial])
    assert coverage["group"] == "B"
    assert coverage["missing_description_percentage"] == 50
    assert coverage["mean_title_term_coverage"] == 0.5
    assert coverage["zero_proximity_proportion"] == 1
    assert query_coverage([empty, complete])["group"] == "A"
    assert query_coverage([dict(partial, query_terms=["red"])])["group"] == "A"

    ranking = rank_candidates([empty, partial], score_title_only)
    assert [item["candidate"]["document_id"] for item in ranking] == ["10", "2"]
    groups = {"D001": [empty, partial]}
    results = run_frozen(groups, {"title_weight": 0.5, "proximity_lambda": 0.5})
    assert results["S1"] == results["S2"]
    bonus = run_system(groups, score_title_only)
    assert isclose(bonus["means"]["ndcg_at_10"], 1 / log2(3))
    assert bonus["means"]["mrr_at_10"] == 0.5
    diagnostics = [{"query_id": "D001", **coverage}]
    summaries = group_summary(diagnostics, results, [("S2", "S1")])
    assert summaries[0]["num_queries"] == 0
    assert summaries[0]["s0_mean_ndcg_at_10"] is None
    assert summaries[1]["mean_s2_minus_s1_ndcg_at_10"] == 0


def test_metrics():
    assert ndcg_at_10([3, 2, 1]) == 1
    assert ndcg_at_10([0, 0]) == 0
    # The best candidate is outside the top ten, but still contributes to IDCG.
    assert isclose(ndcg_at_10([1] + [0] * 9 + [3]), 1 / (7 + 1 / log2(3)))
    assert reciprocal_rank_at_10([0, 0, 1]) == 1 / 3
    assert reciprocal_rank_at_10([0] * 10 + [3]) == 0
    averages = macro_average({
        "D001": {"ndcg_at_10": 1, "mrr_at_10": 0.5},
        "D002": {"ndcg_at_10": 0, "mrr_at_10": 0},
    })
    assert averages == {"ndcg_at_10": 0.5, "mrr_at_10": 0.25}


def test_development_results():
    config = json.loads((RESULTS_DIR / "config.json").read_text(encoding="utf-8"))
    results = run_frozen(load_split("development"), config)
    expected = {
        "S0": (0.7373361120284375, 0.98),
        "S1": (0.8061130390404453, 0.95),
        "S2": (0.8158638145279676, 0.97),
    }
    for system, (ndcg, mrr) in expected.items():
        assert results[system]["means"]["ndcg_at_10"] == ndcg
        assert results[system]["means"]["mrr_at_10"] == mrr

    development_dir = RESULTS_DIR / "development"
    with (development_dir / "rankings.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        assert len(rows) == 6300
        for row in rows:
            ranking = results[row["system"]]["rankings"][row["query_id"]]
            rank = int(row["rank"])
            item = ranking[rank - 1]
            assert item["rank"] == rank
            assert item["candidate"]["document_id"] == row["doc_id"]
            assert isclose(item["score"], float(row["score"]), rel_tol=1e-12, abs_tol=1e-15)

    with (development_dir / "per_query.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        assert len(rows) == 150
        for row in rows:
            metrics = results[row["system"]]["per_query"][row["query_id"]]
            assert metrics["ndcg_at_10"] == float(row["ndcg_at_10"])
            assert metrics["mrr_at_10"] == float(row["mrr_at_10"])


if __name__ == "__main__":
    test_scoring()
    test_coverage_and_rankings()
    test_metrics()
    test_development_results()
    print("Scoring, coverage, title-only, metrics and development checks passed.")
