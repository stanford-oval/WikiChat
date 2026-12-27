from types import SimpleNamespace

import pytest

from pipelines import dialogue_state as state


def test_jaccard_counts_unique_tokens():
    assert state.jaccard_similarity([1, 1, 2], [2, 3, 3]) == pytest.approx(1 / 3)
    assert state.jaccard_similarity([], []) == 0


@pytest.mark.parametrize(
    "tokens,kept",
    [
        ([], []),
        ([[], []], [0, 1]),
        ([[1] * 10, [1]], [0]),
        ([[1, 2, 3, 4, 5], [1, 2, 3, 4]], [0]),
        ([[1, 2, 3, 4], [1, 2, 3, 4, 5]], [0]),
        # The discarded middle result cannot suppress the last result.
        ([[1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 2, 3, 5]], [0, 2]),
        ([[1, 2], [3, 4], [1, 2], [4, 3], [5]], [0, 1, 4]),
    ],
)
def test_greedy_order(monkeypatch, tokens, kept):
    monkeypatch.setattr(state.tokenizer, "encode_batch", lambda _: tokens)
    results = [SimpleNamespace(content=str(i)) for i in range(len(tokens))]
    actual = state.deduplicate_search_results(results)
    assert [id(value) for value in actual] == [id(results[i]) for i in kept]
