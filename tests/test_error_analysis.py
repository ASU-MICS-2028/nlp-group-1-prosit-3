from eval.error_analysis import is_drug, word_hits


def test_word_hits_marks_only_aligned_reference_words():
    assert word_hits("give lasix twenty mg", "give lasics twenty mg") == [True, False, True, True]


def test_word_hits_handles_empty_hypothesis():
    assert word_hits("held today", "") == [False, False]


def test_drug_names_match_stems_but_not_april():
    assert is_drug("metoprolol") and is_drug("lasix") and is_drug("captopril")
    assert not is_drug("april") and not is_drug("today")
