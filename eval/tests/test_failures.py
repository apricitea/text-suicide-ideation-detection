"""Tests for the codebook-grounded failure taxonomy.

The examples are constructed to match one codebook rule each so the priority order
is exercised rather than the regex alone. They contain no corpus text.
"""

from __future__ import annotations

import numpy as np
import pytest

from si_eval import failures as F


def _assign(texts: list[str], y_true, y_pred) -> dict:
    return F.failure_taxonomy(texts, y_true, y_pred, sample_size=50, seed=1, n_boot=200)


@pytest.mark.parametrize(
    "text,expected",
    [
        ('"aku mau bunuh diri" ujar tokoh utama novel itu', "fiction_or_quotation"),
        ("Kapolres melaporkan korban tewas di lokasi kejadian", "news_or_reporting"),
        ("tetap semangat ya, jangan menyerah #mentalhealth", "awareness_or_condolence"),
        ("mati lampu lagi, kerjaan jadi berantakan", "idiom_or_metaphor"),
        ("temanku bilang dia mau bunuh diri semalam", "third_person_or_reported"),
        ("setiap yang bernyawa akan mati, itu bunyi ayat surah itu", "religious_text"),
        ("aku gak mau mati, aku masih pengen lihat anakku besar", "explicit_negation"),
        ("tugas numpuk deadline besok, mau bunuh diri aja wkwkwk", "sarcasm_or_irony"),
        ("kalau ini berlanjut terus, aku pengen semuanya selesai", "implicit_or_conditional"),
        ("aku mau bunuh diri, udah gak kuat", "explicit_ideation_lexicon"),
        ("hari ini cuacanya cerah dan aku makan siang yang enak", "no_salient_cue"),
    ],
)
def test_priority_assignment(text: str, expected: str) -> None:
    """Each constructed post lands on the codebook reading the priority order claims."""
    tax = _assign([text], [1], [0])
    assigned = F.exclusive_assignment([text])
    names = list(F.PRIORITY) + ["no_salient_cue"]
    got = names[assigned[0]] if assigned[0] >= 0 else "no_salient_cue"
    assert got == expected
    assert tax["errors"] == 1


def test_higher_priority_readings_win_on_the_real_order() -> None:
    """A quote about self-harm outranks the ideation lexicon it contains."""
    text = '"bunuh aku sekarang" kata karakter itu dalam film itu'
    assigned = F.exclusive_assignment([text])[0]
    assert F.PRIORITY[assigned] == "fiction_or_quotation"


def test_exclusive_shares_sum_to_one() -> None:
    texts = ["aku mau bunuh diri", "mati lampu", "novel itu bercerita bunuh diri",
             "jangan menyerah #mentalhealth", "cuaca hari ini cerah"]
    tax = _assign(texts, [1, 0, 0, 0, 0], [1, 1, 0, 0, 1])
    cats = tax["exclusive"]["categories"]
    assert sum(c["share_of_corpus"] for c in cats.values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(c["share_of_all_errors"] for c in cats.values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(c["share_of_all_false_positives"] for c in cats.values()) == pytest.approx(1.0, abs=1e-9)


def test_category_counts_match_error_masks() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 0, 1])
    tax = _assign(["aku mau bunuh diri"] * 6, y_true, y_pred)
    cats = tax["exclusive"]["categories"]
    assert tax["by_side"]["false_positive_errors"] == 2
    assert tax["by_side"]["false_negative_errors"] == 2
    assert sum(c["false_positives"] for c in cats.values()) == 2
    assert sum(c["false_negatives"] for c in cats.values()) == 2
    assert sum(c["errors"] for c in cats.values()) == tax["errors"] == 4


def test_coding_sample_is_bounded_and_unique() -> None:
    texts = [f"aku mau bunuh diri {i}" for i in range(20)]
    y_true = np.ones(20, dtype=int)
    y_pred = np.zeros(20, dtype=int)
    tax = _assign(texts, y_true, y_pred)
    idx = tax["coding_sample"]["indices"]
    assert len(idx) == 20
    assert len(set(idx)) == 20
    assert all(0 <= i < 20 for i in idx)


def test_sample_size_caps_at_error_count() -> None:
    tax = F.failure_taxonomy(["aku mau bunuh diri"] * 3, [1, 1, 1], [0, 0, 0],
                             sample_size=500, seed=1, n_boot=0)
    assert tax["coding_sample"]["n"] == 3


def test_deterministic() -> None:
    import json

    texts = ["aku mau bunuh diri", "mati lampu", "wkwkwk tugas"]
    a = F.failure_taxonomy(texts, [1, 0, 0], [0, 1, 0], sample_size=2, seed=7, n_boot=100)
    b = F.failure_taxonomy(texts, [1, 0, 0], [0, 1, 0], sample_size=2, seed=7, n_boot=100)
    # compared as JSON because a category with no rows carries nan, and nan != nan
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_coding_sample_proposal_columns_stay_separate() -> None:
    """The machine proposal must never land in the human coder columns."""
    texts = ["aku mau bunuh diri", "mati lampu", "novel bunuh diri"]
    y_true = np.array([1, 0, 0])
    y_pred = np.array([0, 1, 1])
    assigned = F.exclusive_assignment(texts)
    frame = F.coding_sample_frame(texts, y_true, y_pred, [0.2, 0.7, 0.6],
                                  [0, 1, 2], assigned=assigned)
    assert set(frame["coder_rule"]) == {""}
    assert set(frame["coder_notes"]) == {""}
    assert set(frame["coder_agrees_with_category"]) == {""}
    assert frame["machine_reading"].notna().all()
    assert frame["machine_rule_proposed"].notna().all()
    assert "explicit_ideation_lexicon" in set(frame["machine_reading"])


def test_coding_sample_without_assignment_omits_proposal() -> None:
    frame = F.coding_sample_frame(["aku mau bunuh diri"], [1], [0], [0.1], [0])
    assert "machine_reading" not in frame.columns
    assert list(frame.columns)[:6] == ["index", "kind", "gold", "pred",
                                       "prob_positive", "text"]


def test_second_coder_packet_is_blinded_and_linked() -> None:
    """The second sheet must not leak the proposal, the prediction, or row order."""
    texts = [f"aku mau bunuh diri {i}" for i in range(20)]
    indices = list(range(20))
    packet = F.second_coder_packet(texts, indices, sample_size=12, seed=7)

    # blinded: none of the things that would anchor an independent coder
    for forbidden in ("machine_reading", "machine_rule_proposed", "gold", "pred",
                      "prob_positive", "kind"):
        assert forbidden not in packet.columns
    assert set(packet["coder_rule"]) == {""}
    assert set(packet["coder_notes"]) == {""}
    # linked and bounded
    assert len(packet) == 12
    assert packet["pair_id"].tolist() == list(range(1, 13))
    assert packet["index"].is_unique
    # reordered relative to the source order, so position cannot be matched
    assert packet["index"].tolist() != sorted(packet["index"].tolist())


def test_second_coder_packet_caps_at_pool() -> None:
    packet = F.second_coder_packet(["a", "b", "c"], [0, 1, 2], sample_size=50)
    assert len(packet) == 3


def test_second_coder_packet_survives_sparse_indices() -> None:
    """Row positions are offsets into the whole validation set, not 0..n-1.

    This is the bug that shipped: the caller hands over only the sampled rows, so a
    packed list makes every lookup miss for any index beyond its length. The contract
    is a mapping.
    """
    mapping = {1000: "aku mau bunuh diri", 1001: "mati lampu", 1002: "novel itu"}
    packet = F.second_coder_packet(mapping, [1000, 1001, 1002], sample_size=2, seed=1)
    assert len(packet) == 2
    assert set(packet["index"]) <= {1000, 1001, 1002}
    assert packet["text"].notna().all()
    # a packed list under sparse indices must fail loudly rather than mislabel rows
    with pytest.raises(IndexError):
        F.second_coder_packet(["only-one"], [1000])


def test_interval_present_and_ordered() -> None:
    texts = ["aku mau bunuh diri", "mati lampu", "novel bunuh diri", "cuaca cerah"]
    tax = _assign(texts, [1, 0, 0, 0], [0, 1, 1, 0])
    for name, entry in tax["exclusive"]["categories"].items():
        if "shares_ci95" not in entry:
            continue
        ci = entry["shares_ci95"]["share_of_all_errors"]
        assert ci["low"] <= ci["high"]


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        F.failure_taxonomy(["a", "b"], [1], [1])


def test_cue_coverage_separates_labels_on_constructed_input() -> None:
    texts = ["aku mau bunuh diri", "cuaca cerah", "aku pengen mati"]
    cov = F.rule_coverage(texts, [1, 0, 1])
    assert cov["share_positive_with_explicit_cue"] == pytest.approx(1.0)
    assert cov["share_negative_with_explicit_cue"] == pytest.approx(0.0)
