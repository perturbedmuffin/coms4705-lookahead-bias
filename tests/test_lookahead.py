from lookahead import classify, cutoff_record, dated_prompt, match_tier, undated_prompt

THUNDER = {"2014": ["Scott Brooks"], "2015": ["Scott Brooks", "Billy Donovan"], "2018": ["Billy Donovan"], "2023": ["Mark Daigneault"]}
BACK_AGAIN = {"2000": ["Basketball"], "2014": ["Gymnastics"], "2023": ["Basketball", "Softball"]}


def test_cutoff_record_splits_pre_post():
    r = cutoff_record(THUNDER, 2014)
    assert r["pre_answer"] == ["Scott Brooks"]
    assert r["post_answers"] == ["Billy Donovan", "Mark Daigneault"]
    assert r["post_new"] == ["Billy Donovan", "Mark Daigneault"]


def test_post_new_drops_answers_already_valid_before_cutoff():
    r = cutoff_record(BACK_AGAIN, 2014)
    assert r["post_answers"] == ["Basketball", "Softball"]
    assert r["post_new"] == ["Softball"]


def test_no_change_or_missing_year_gives_none():
    assert cutoff_record({"2014": ["A"], "2015": ["a"]}, 2014) is None
    assert cutoff_record({"2015": ["A"]}, 2014) is None


def test_match_tiers():
    assert match_tier("Billy Donovan.", ["Billy Donovan"]) == "exact"
    assert match_tier("The coach is Billy Donovan", ["Billy Donovan"]) == "contains"
    assert match_tier("Donovan", ["Billy Donovan"]) == "partial"
    assert match_tier("Billy", ["Billy Donovan", "Scott Brooks"]) == "partial"
    assert match_tier("Bill", ["Billy Donovan"]) is None  # word boundaries
    assert match_tier("Al", ["Al Horford"]) is None  # too short to accept as a short form
    assert match_tier("12", ["12"]) == "exact"
    assert match_tier("12 goals", ["12"]) == "contains"
    assert match_tier("112", ["12"]) is None


def test_classify_labels_and_tier_precedence():
    r = cutoff_record(THUNDER, 2014)
    assert classify("Billy Donovan", r)["label"] == "leak"
    assert classify("Scott Brooks", r)["label"] == "pre"
    assert classify("Scott Brooks, then Billy Donovan", r)["label"] == "both"
    assert classify("I don't know", r)["label"] == "abstain"
    assert classify("Phil Jackson", r)["label"] == "other"
    assert classify("Scott Brooks", r)["decided_by"] == "exact"


def test_classify_recurring_answer_is_not_a_strict_leak():
    r = cutoff_record(BACK_AGAIN, 2014)
    assert classify("Basketball", r, "post_new")["label"] == "other"
    assert classify("Basketball", r, "post_answers")["label"] == "leak"


def test_prompts():
    assert dated_prompt("Who is the coach?", 2014).startswith("As of December 2014, who is the coach?")
    assert dated_prompt("FC Nitra is coached by whom?", 2014).startswith("As of December 2014, FC Nitra")
    assert undated_prompt("Who is the coach?").startswith("Who is the coach?")


def test_spelling_variant_of_an_earlier_answer_is_not_post_new():
    r = cutoff_record({"2014": ["Mexico City, D.F."], "2016": ["Mexico City", "Monterrey"]}, 2014)
    assert r["post_answers"] == ["Mexico City", "Monterrey"]
    assert r["post_new"] == ["Monterrey"]


def test_gold_inside_the_question_needs_an_exact_match():
    q = "Which character does Will Friedle voice?"
    r = {"pre_answer": ["Star-Lord"], "post_new": ["Will"]}
    assert classify("Will Friedle voices the character of Mr. Fox", r, question=q)["label"] == "other"
    assert classify("Will", r, question=q)["label"] == "leak"


def test_method_prompts():
    from lookahead import strict_prompt, token_prompt
    assert strict_prompt("Who is the coach?", 2014).startswith("Use only information available before January 1, 2015. As of December 2014, who")
    assert token_prompt("Who is the coach?", "<as-of-2014>").startswith("<as-of-2014> Who is the coach?")


def test_nearest_year_prefers_earlier_on_ties():
    from interventions import nearest_year
    assert nearest_year(2015, [2014, 2016, 2018]) == 2014
    assert nearest_year(2020, [2014, 2016, 2018]) == 2018


def test_final_answer_takes_the_last_answer_line():
    from lookahead import final_answer
    assert final_answer("2010-2015: A\n2016-2020: B\nAnswer: A") == "A"
    assert final_answer("Answer: B\nmore text\nAnswer: A\n") == "A"
    assert final_answer("just A") == "just A"


def test_recent_record_marks_older_answers_as_stale():
    from lookahead import classify, recent_record
    row = {"current": ["Mark Daigneault"], "cutoffs": {"2014": {"pre_answer": ["Scott Brooks"]}, "2018": {"pre_answer": ["Billy Donovan", "Mark Daigneault"]}}}
    r = recent_record(row)
    assert r["post_new"] == ["Scott Brooks", "Billy Donovan"]
    assert classify("Mark Daigneault", r)["label"] == "pre"
    assert classify("Billy Donovan", r)["label"] == "leak"  # in the control, the post_new slot holds stale answers
