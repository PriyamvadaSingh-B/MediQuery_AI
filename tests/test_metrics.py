from mediquery.evaluation import metrics
from mediquery.models import Chunk, RetrievedChunk


def test_rank_and_reciprocal_rank():
    items = [RetrievedChunk(Chunk(str(p), "a.pdf", p, "t"), 0.5) for p in (2, 1)]
    assert metrics.first_relevant_rank(items, "a.pdf", 1) == 2
    assert metrics.first_relevant_rank(items, "b.pdf", 1) is None
    assert metrics.reciprocal_rank(2) == 0.5 and metrics.reciprocal_rank(None) == 0.0


def test_fact_matching_is_whole_token():
    assert metrics.contains_fact("Start at 5 mg daily", "5 mg")
    assert not metrics.contains_fact("Start at 15 mg daily", "5 mg")
    assert not metrics.contains_fact("a value of 90.5", "90")
    assert metrics.contains_fact("The target is 90.", "90")
    assert metrics.facts_matched("liver disease", [["liver"], ["allerg"]]) == 0.5


def test_mean_and_percentile():
    assert metrics.mean([None, True, False]) == 0.5
    assert metrics.mean([]) is None
    assert metrics.percentile([4, 1, 3, 2], 0.5) == 2
    assert metrics.percentile([4, 1, 3, 2], 0.95) == 4
    assert metrics.percentile([], 0.5) is None
