from collections import Counter
from math import log1p


ANCHOR_FEATURE = 0


def body_feature(query_terms, body_length, body_hits):
    if body_length == 0:
        return 0.0

    score = 0.0
    for term in dict.fromkeys(query_terms):
        frequency = len(set(body_hits.get(term, ())))
        score += log1p(frequency) / (body_length + 500)
    return score


def title_feature(query_terms, title_tokens):
    frequencies = Counter(title_tokens)
    score = 0.0
    for term in dict.fromkeys(query_terms):
        score += log1p(frequencies[term]) / (len(title_tokens) + 10)
    return score



#return boundrys and size
def shortest_body_window(query_terms, body_hits):

    distinct_terms = dict.fromkeys(query_terms)
    term_count = len(distinct_terms)
    if term_count < 2:
        return None

    matches = []
    for term in distinct_terms:
        positions = set(body_hits.get(term, ()))
        if not positions:
            return None
        matches.extend((position, term) for position in positions)
    matches.sort()

    window_counts = Counter()
    left = 0
    shortest_window = None
    for right_position, right_term in matches:
        window_counts[right_term] += 1

        #Shrink each complete window until it loses a required term
        while len(window_counts) == term_count:
            left_position, left_term = matches[left]
            window_size = right_position - left_position + 1
            if shortest_window is None or window_size < shortest_window["length"]:
                shortest_window = {
                    "start": left_position,
                    "end": right_position,
                    "length": window_size,
                }

            window_counts[left_term] -= 1
            if window_counts[left_term] == 0:
                del window_counts[left_term]
            left += 1

    return shortest_window


def proximity_feature(query_terms, body_hits):
    window = shortest_body_window(query_terms, body_hits)
    if window is None:
        return 0.0
    return len(set(query_terms)) / window["length"]


def score_s0(candidate):
    return body_feature(
        candidate["query_terms"], candidate["body_length"], candidate["body_hits"]
    )


def score_s1(candidate, title_weight):
    body = score_s0(candidate)
    title = title_feature(candidate["query_terms"], candidate["title_tokens"])
    return body + title_weight * title


def score_s2(candidate, title_weight, proximity_lambda):
    fields = score_s1(candidate, title_weight)
    proximity = proximity_feature(candidate["query_terms"], candidate["body_hits"])
    return fields * (1 + proximity_lambda * proximity)


def explain_scores(candidate, title_weight, proximity_lambda):
    terms = list(dict.fromkeys(candidate["query_terms"]))
    hits = candidate["body_hits"]
    positions = {term: sorted(set(hits.get(term, ()))) for term in terms}
    title_counts = Counter(candidate["title_tokens"])
    body = score_s0(candidate)
    title = title_feature(terms, candidate["title_tokens"])

    return {
        "body_frequencies": {term: len(positions[term]) for term in terms},
        "title_frequencies": {term: title_counts[term] for term in terms},
        "body_matched_terms": [term for term in terms if positions[term]],
        "body_missing_terms": [term for term in terms if not positions[term]],
        "title_matched_terms": [term for term in terms if title_counts[term]],
        "title_missing_terms": [term for term in terms if not title_counts[term]],
        "body_hits": positions,
        "shortest_window": shortest_body_window(terms, hits),
        "B": body,
        "T": title,
        "C": proximity_feature(terms, hits),
        "weighted_title": title_weight * title,
        "S0": body,
        "S1": score_s1(candidate, title_weight),
        "S2": score_s2(candidate, title_weight, proximity_lambda),
        "title_only": title,
    }


#Score and rank all candidates for one query
def rank_candidates(candidates, score_candidate):
    
    scored = [(score_candidate(candidate), candidate) for candidate in candidates]
    scored.sort(key=lambda item: (-item[0], item[1]["document_id"]))

    return [
        {"rank": rank, "candidate": candidate, "score": score}
        for rank, (score, candidate) in enumerate(scored, start=1)
    ]
