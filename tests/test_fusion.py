"""Reciprocal rank fusion math. No database."""
import pytest

from kita_search import max_score, rrf


def approx(x):
    return pytest.approx(x, rel=1e-12)


def test_single_signal_is_w_over_k_plus_rank():
    out = dict(rrf({"fts": ["a", "b", "c"]}, k=60))
    assert out == {"a": approx(1 / 61), "b": approx(1 / 62), "c": approx(1 / 63)}


def test_signals_add_up():
    out = dict(rrf({"fts": ["a", "b"], "trgm": ["b", "a"], "sem": ["b"]}, k=60))
    assert out["a"] == approx(1 / 61 + 1 / 62)
    assert out["b"] == approx(1 / 62 + 1 / 61 + 1 / 61)


def test_agreement_beats_one_strong_signal():
    # b is second everywhere; a is first in one list only.
    ranked = rrf({"fts": ["a", "b"], "trgm": ["c", "b"], "sem": ["d", "b"]}, k=60)
    assert ranked[0][0] == "b"


def test_weights_scale_each_signal():
    out = dict(rrf({"fts": ["a"], "sem": ["b"]}, weights={"fts": 1.0, "sem": 2.0}, k=60))
    assert out["b"] == approx(2 * out["a"])


def test_zero_weight_turns_a_signal_off():
    out = dict(rrf({"fts": ["a"], "sem": ["b"]}, weights={"fts": 1.0, "sem": 0.0}))
    assert "b" not in out


def test_missing_weight_defaults_to_one():
    out = dict(rrf({"fts": ["a"]}, weights={"sem": 3.0}, k=0))
    assert out["a"] == approx(1.0)


def test_small_k_rewards_the_top_of_a_list():
    rankings = {"fts": ["a", "x", "b"], "trgm": ["y", "z", "b"]}
    # k=60: b (3rd in two lists) beats a (1st in one list).
    assert rrf(rankings, k=60)[0][0] == "b"
    # k=0: a's single first place (1.0) beats b's two third places (0.667).
    assert rrf(rankings, k=0)[0][0] == "a"


def test_ties_break_on_key_ascending():
    ranked = rrf({"fts": ["b"], "trgm": ["a"]}, k=60)
    assert [key for key, _ in ranked] == ["a", "b"]


def test_empty_inputs():
    assert rrf({}) == []
    assert rrf({"fts": []}) == []


def test_negative_k_rejected():
    with pytest.raises(ValueError):
        rrf({"fts": ["a"]}, k=-1)


def test_max_score_is_first_place_everywhere():
    w = {"fts": 1.0, "trgm": 0.5, "sem": 2.0}
    top = rrf({"fts": ["a"], "trgm": ["a"], "sem": ["a"]}, weights=w, k=20)[0][1]
    assert max_score(w, k=20) == approx(top)
    assert max_score({"fts": 1.0, "sem": 0.0}, k=0) == approx(1.0)
