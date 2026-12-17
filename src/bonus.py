from scoring import title_feature


BONUS_COMPARISONS = (("title_only", "S0"), ("title_only", "S1"))

# Extension A (Title feature only)
def score_title_only(candidate):
    return title_feature(candidate["query_terms"], candidate["title_tokens"])
