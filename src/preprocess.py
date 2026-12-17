import argparse
import csv
import hashlib
import io
import json
from html.parser import HTMLParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUERIES_PER_SPLIT = 50



class VisibleTextParser(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.fragments = []
        self.hidden_tag = None

    def handle_starttag(self, tag, attrs):
        if self.hidden_tag is None and tag in ("script", "style"):
            self.hidden_tag = tag

    def handle_endtag(self, tag):
        if tag == self.hidden_tag:
            self.hidden_tag = None

    def handle_data(self, data):
        if self.hidden_tag is None and data.strip():
            self.fragments.append(data.strip())


def clean_html(text):
    parser = VisibleTextParser()
    parser.feed(text or "")
    parser.close()
    return " ".join(parser.fragments)


def tokenize(text):
    return text.lower().split()


def process_candidate(row, query_id, query, query_terms):
    original_title = row["product_title"] or ""
    original_description = row["product_description"] or ""
    cleaned_title = clean_html(original_title)
    cleaned_description = clean_html(original_description)

    body_tokens = tokenize(cleaned_description)
    query_term_set = set(query_terms)
    body_hits = {}
    for position, token in enumerate(body_tokens):
        if token in query_term_set:
            body_hits.setdefault(token, []).append(position)

    median_relevance = int(row["median_relevance"])



    return {
        "query_id": query_id,
        "query": query,
        "query_terms": query_terms,
        "document_id": row["id"],
        "original_title": original_title,
        "original_description": original_description,
        "cleaned_title": cleaned_title,
        "cleaned_description": cleaned_description,
        "title_tokens": tokenize(cleaned_title),
        "body_length": len(body_tokens),
        "body_hits": body_hits,
        "anchors": [],
        "median_relevance": median_relevance,
        "relevance_variance": float(row["relevance_variance"]),
        "relevance": median_relevance - 1,
    }


def collect_splits(rows):

    split_names = ("development", "evaluation")
    candidates = {name: [] for name in split_names}
    queries = {name: [] for name in split_names}
    missing_text_counts = {
        name: {"title": 0, "description": 0} for name in split_names
    }
    selected = {}

    for row in rows:
        query = row["query"].strip()
        if query not in selected:
            if len(selected) == 2 * QUERIES_PER_SPLIT:
                continue

            split_name = "development"
            if len(selected) >= QUERIES_PER_SPLIT:
                split_name = "evaluation"

            query_number = len(queries[split_name]) + 1
            query_id = f"{split_name[0].upper()}{query_number:03d}"
            query_terms = list(dict.fromkeys(tokenize(query)))
            queries[split_name].append({"query_id": query_id, "query": query})
            selected[query] = (split_name, query_id, query_terms)

        split_name, query_id, query_terms = selected[query]
        candidate = process_candidate(row, query_id, query, query_terms)
        candidates[split_name].append(candidate)

        if not candidate["cleaned_title"]:
            missing_text_counts[split_name]["title"] += 1
        if not candidate["cleaned_description"]:
            missing_text_counts[split_name]["description"] += 1


    required_queries = 2 * QUERIES_PER_SPLIT
    if len(selected) < required_queries:
        raise ValueError(
            f"Expected at least {required_queries} distinct queries, "
            f"but found {len(selected)}."
        )

    return candidates, queries, missing_text_counts


def preprocess(input_path, output_dir):
    csv_bytes = input_path.read_bytes()
    csv_text = io.StringIO(csv_bytes.decode("utf-8-sig"), newline="")
    rows = csv.DictReader(csv_text)
    candidates, queries, missing_text_counts = collect_splits(rows)


    manifest = {
        "dataset_filename": input_path.name,
        "sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "queries": queries,
        "candidate_counts": {
            name: len(records) for name, records in candidates.items()
        },
        "missing_text_counts": missing_text_counts,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in candidates.items():
        with (output_dir / f"{name}.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")

    with (output_dir / "manifest.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main():

    parser = argparse.ArgumentParser(description="Preprocess CrowdFlower data.")
    parser.add_argument(
        "--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / "train.csv",
        help="Path to the input CSV (default: data/raw/train.csv)",
    )
    args = parser.parse_args()
    preprocess(args.input, PROJECT_ROOT / "data" / "processed")


if __name__ == "__main__":
    main()
