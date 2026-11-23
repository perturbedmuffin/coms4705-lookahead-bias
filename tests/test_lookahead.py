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


def test_reworded_prompts_keep_the_answer_style():
    from lookahead import ANSWER_STYLE, REWORDED, reworded_prompt
    assert reworded_prompt("Who is the coach?", 2014, "indec") == f"In December 2014, who is the coach? {ANSWER_STYLE}"
    assert reworded_prompt("Who is the coach?", 2014, "dateis") == f"The date is December 31, 2014. Who is the coach? {ANSWER_STYLE}"
    assert reworded_prompt("Who is the coach?", 2014, "suffix") == f"Who is the coach? Give the answer for December 2014. {ANSWER_STYLE}"
    assert all("As of" not in reworded_prompt("Who is the coach?", 2014, v) for v in REWORDED)


def test_change_year_prompt_names_the_answer():
    from lookahead import change_year_prompt
    p = change_year_prompt("Who is the coach?", "Billy Donovan")
    assert p.startswith("Question: Who is the coach?\n") and p.count('"Billy Donovan"') == 2 and p.endswith("Reply with only the year.")


def test_parse_year_takes_the_first_four_digit_number():
    from lookahead import parse_year
    assert parse_year("2015") == 2015
    assert parse_year("He took over in 2015, after 2014.") == 2015
    assert parse_year("12345 then 2016") == 2016  # not a 4-digit run
    assert parse_year("the 1990s") == 1990
    assert parse_year("I don't know") is None
    assert parse_year("") is None


def test_first_years_skips_answers_valid_in_the_first_year():
    from lookahead import first_years
    tl = {"2000": ["Scott Brooks"], "2014": ["Scott Brooks"], "2015": ["Scott Brooks", "Billy Donovan"], "2018": ["Billy Donovan"],
          "2023": ["Mark Daigneault"]}
    assert first_years(tl) == {"Billy Donovan": 2015, "Mark Daigneault": 2023}
    assert first_years({"2000": ["Basketball"], "2014": ["Gymnastics"], "2023": ["Basketball"]}) == {"Gymnastics": 2014}  # recurring: first year counts
    assert first_years({"2000": ["Mexico City, D.F."], "2016": ["Mexico City", "Monterrey"]}) == {"Monterrey": 2016}  # spelling of a first-year answer


def test_knows_after_uses_the_leaked_answer():
    from lookahead import cutoff_record, knows_after
    r = cutoff_record(THUNDER, 2014)  # post_new: Billy Donovan (2015), Mark Daigneault (2023)
    said = {"billy donovan": 2015, "mark daigneault": 2010}
    assert knows_after("Billy Donovan", r, 2014, said) is True  # dated after Y
    assert knows_after("Mark Daigneault", r, 2014, said) is False  # the model thinks it was already the answer by Y
    assert knows_after("Mark Daigneault", r, 2014, {**said, "mark daigneault": 2014}) is False  # Y itself is not after Y
    assert knows_after("Mark Daigneault", r, 2014, {**said, "mark daigneault": None}) is None  # no year given
    assert knows_after("Scott Brooks", r, 2014, said) is None  # not a leak
    assert knows_after("Coach Billy Donovan", r, 2014, said) is True  # contains match
    two = {"pre_answer": ["Scott Brooks"], "post_new": ["Billy Donovan", "Billy Smith"]}  # "Billy" matches both: the earlier one counts
    assert knows_after("Billy", two, 2014, {"billy donovan": 2016, "billy smith": 2010}) is True


def test_leaked_gold_and_its_first_valid_year():
    from lookahead import cutoff_record, first_valid_year, leaked_gold
    r = cutoff_record(THUNDER, 2014)
    assert leaked_gold("Coach Mark Daigneault", r) == "Mark Daigneault"
    assert leaked_gold("Scott Brooks", r) is None
    assert first_valid_year(THUNDER, "Billy Donovan", 2014) == 2015
    assert first_valid_year(THUNDER, "Mark Daigneault", 2014) == 2023
    assert first_valid_year(THUNDER, "Scott Brooks", 2015) is None  # not valid after 2015
    assert first_valid_year({"2010": ["Mexico City, D.F."], "2016": ["Mexico City"]}, "Mexico City", 2010) == 2016


def test_final_report_prompts():
    from lookahead import change_year_prompt2, given_year_note, name_only_note
    p = change_year_prompt2("Who is the coach?", "Billy Donovan")
    assert p.count('"Billy Donovan"') == 2 and p.endswith("Return only the four-digit year.")
    assert given_year_note("Billy Donovan", 2015) == 'Background: "Billy Donovan" first became the answer to the question below in 2015.'
    assert "20" not in name_only_note("Billy Donovan") and '"Billy Donovan"' in name_only_note("Billy Donovan")


def test_grpo_rewards():
    from lookahead import group_rewards
    leak = ["leak", "pre", "other", "abstain"]
    clean = ["pre", "other", "abstain", "pre"]
    assert group_rewards(leak, "tempo") == [-1.0, 0.0, 0.0, 0.0]  # leak mode: only leaks count
    assert group_rewards(clean, "tempo") == [1.0, 0.0, 0.0, 1.0]  # accuracy mode
    assert group_rewards(["both", "pre"], "tempo") == [-1.0, 0.0]  # "both" leaks
    assert group_rewards(leak, "mixed") == [-1.0, 1.0, 0.0, 0.0]  # no mode switch
    g = group_rewards(leak, "graded")
    assert g[0] < g[2] < g[3] < g[1]  # leak < wrong < abstain < correct
