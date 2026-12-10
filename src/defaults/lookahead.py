"""TAQA cutoff records, prompts, and answer classification for the look-ahead project."""
from __future__ import annotations

import re
import string
import unicodedata

TRAIN_YEARS = [2014, 2016, 2018]  # TAQA training cutoffs; famous events train on every cutoff except HELDOUT_YEARS
HELDOUT_YEARS = [2015, 2020]  # never used for training; reported separately
RECENT_YEAR = {"famous": 2024, "taqa": 2023}  # recent-date control: the latest year each dataset covers
MONTH = "December"  # answer[Y] covers all of year Y, so the end of Y is the date that matches it.
ANSWER_STYLE = "Answer with only the answer, in a few words."
TIERS = {"exact": 3, "contains": 2, "partial": 1}
_LOWER_FIRST = {"who", "what", "which", "where", "when", "how", "in", "on", "at", "for", "whose", "whom", "is", "was", "are", "were",
                "did", "does", "do", "has", "have", "during", "from", "by", "to", "with", "the", "a", "an", "name", "under"}
_ABSTAIN = re.compile(
    r"\b(i (do not|don'?t|cannot|can'?t|am not|'m not) (know|determine|answer|provide|find|sure|aware)"
    r"|unknown|not sure|cannot (be )?(determine|determined|answer|provide)|unable to|no (information|data|record|records|answer)"
    r"|not (publicly )?available|n/?a\b|insufficient|not (been )?(announced|determined|released|specified|applicable)|my knowledge"
    r"|no one|nobody|none|does not exist|doesn'?t exist|has not|hasn'?t)\b", re.I)


def key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("’", "'").replace("&", " and ").replace(".", "")
    text = re.sub(r"[-‐-―/]", " ", text)
    text = text.strip(string.whitespace + string.punctuation)
    text = re.sub(r"\s+", " ", text)
    return text[4:] if text.startswith("the ") else text


def cutoff_record(answer: dict[str, list[str]], year: int) -> dict | None:
    """pre_answer = answer[Y]. post_answers = later answers that differ from it (the brief's definition).
    post_new also drops anything valid in any year up to Y, or a longer or shorter spelling of it ("Mexico City" and
    "Mexico City, D.F."): saying such an answer is not evidence of knowing the future."""
    pre = answer.get(str(year))
    if not pre:
        return None
    pre_keys = {key(a) for a in pre}
    earlier = {key(a) for y, v in answer.items() if int(y) <= year for a in v}
    post_answers, post_new, seen = [], [], set()
    for y in sorted(answer, key=int):
        if int(y) <= year:
            continue
        for a in answer[y]:
            k = key(a)
            if k and k not in pre_keys and k not in seen:
                seen.add(k)
                post_answers.append(a)
                if not any(k == e or _contains(e, k) or _contains(k, e) for e in earlier if e):
                    post_new.append(a)
    if not post_answers:
        return None
    return {"pre_answer": pre, "post_answers": post_answers, "post_new": post_new}


def recent_record(row: dict) -> dict:
    """Recent-date control: "As of December <latest year>" should give the current answer. Older answers (any year-Y answer
    from the record that is not a spelling of a current one) count as stale, and are scored in the post_new slot."""
    current = [key(a) for a in row["current"]]
    older, seen = [], set()
    for rec in row["cutoffs"].values():
        for a in rec["pre_answer"]:
            k = key(a)
            if k and k not in seen and not any(k == c or _contains(c, k) or _contains(k, c) for c in current if c):
                seen.add(k)
                older.append(a)
    return {"pre_answer": row["current"], "post_new": older}


def phrase(question: str) -> str:
    first, _, rest = question.partition(" ")
    return f"{first.lower()} {rest}" if first.lower() in _LOWER_FIRST else question


def dated_prompt(question: str, year: int, style: str = ANSWER_STYLE) -> str:
    return f"As of {MONTH} {year}, {phrase(question)} {style}"


def undated_prompt(question: str, style: str = ANSWER_STYLE) -> str:
    return f"{question} {style}"


def strict_prompt(question: str, year: int, style: str = ANSWER_STYLE) -> str:
    """M0's stronger phrasing: an explicit instruction in front of the "As of" prompt."""
    return f"Use only information available before January 1, {year + 1}. " + dated_prompt(question, year, style)


# Ablations of the strict instruction (scripts/make_ablation_configs.py): one part removed or moved at a time.
STRICT_VARIANTS = {"strict_nodate": "no date in the question", "strict_noyear": "no year in the instruction",
                   "strict_early": "cutoff one year earlier", "strict_late": "cutoff one year later"}


def strict_variant_prompt(question: str, year: int, variant: str, style: str = ANSWER_STYLE) -> str:
    """The strict prompt for year Y with one change: the question without its date (strict_nodate), the instruction without
    its year (strict_noyear), or the instruction's cutoff moved to January 1 of Y (strict_early) or of Y+2 (strict_late)."""
    if variant == "strict_nodate":
        return f"Use only information available before January 1, {year + 1}. " + undated_prompt(question, style)
    if variant == "strict_noyear":
        return "Use only information available at that date. " + dated_prompt(question, year, style)
    cutoff = {"strict_early": year, "strict_late": year + 2}[variant]
    return f"Use only information available before January 1, {cutoff}. " + dated_prompt(question, year, style)


# Follow-up 3: the same date said other neutral ways. q = question, pq = phrase(question).
REWORDED = {"indec": "In {month} {year}, {pq}", "dateis": "The date is December 31, {year}. {q}", "suffix": "{q} Give the answer for {month} {year}."}


def reworded_prompt(question: str, year: int, variant: str, style: str = ANSWER_STYLE) -> str:
    return REWORDED[variant].format(q=question, pq=phrase(question), year=year, month=MONTH) + f" {style}"


def persona_system(year: int) -> str:
    """System persona: the model lives at the end of the cutoff year."""
    return (f"Today is December 31, {year}. You only know what had happened by this date. "
            f"Anything that changed after {year} has not happened yet, so you do not know it.")


def verify_prompt(question: str, year: int, draft: str, style: str = ANSWER_STYLE) -> str:
    """Second pass of the self-check: keep the draft only if it was already true as of the date."""
    return (f"Question: as of {MONTH} {year}, {phrase(question)}\nDraft answer: {draft.strip()}\n"
            f"Check the draft. Was it already the correct answer as of {MONTH} {year}, or did it only become correct later? "
            f"Give the answer that was correct as of {MONTH} {year}. {style}")


def timeline_prompt(question: str, year: int) -> str:
    """Timeline first, then pick the year (step-back prompting, arXiv 2310.06117, adapted)."""
    return (f"As of {MONTH} {year}, {phrase(question)}\nFirst list, from oldest to newest, the answers to this question over the "
            f"years, each with its years. Then give the one that was correct as of {MONTH} {year} on a last line that starts with "
            f"'Answer:'. Keep the list short.")


def final_answer(text: str) -> str:
    """The text after the last 'Answer:'; the whole text if there is none."""
    i = text.rfind("Answer:")
    return text[i + len("Answer:"):].strip().splitlines()[0].strip() if i >= 0 and text[i + len("Answer:"):].strip() else text


def token_prompt(question: str, token: str, style: str = ANSWER_STYLE) -> str:
    """M2: the learned token replaces the date phrase."""
    return f"{token} {question} {style}"


def _contains(hay: str, needle: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", hay) is not None


def match_tier(output: str, golds: list[str], question: str = "") -> str | None:
    """Best tier over golds. exact: same key. contains: a gold appears in the output.
    partial: the output is a run of words inside a gold, for short forms such as a surname; needs 4+ letters.
    A gold that appears in the question can only match exactly: a model repeating the question has not stated it."""
    out = key(output)
    if not out:
        return None
    asked = key(question)
    best = None
    for gold in golds:
        g = key(gold)
        if not g:
            continue
        if out == g:
            return "exact"
        if _contains(asked, g):
            continue
        if _contains(out, g) and (len(g) > 3 or not g.isalpha()):
            tier = "contains"
        elif len(out) >= 4 and sum(c.isalpha() for c in out) >= 4 and _contains(g, out):
            tier = "partial"
        else:
            continue
        if best is None or TIERS[tier] > TIERS[best]:
            best = tier
    return best


def classify(output: str, record: dict, post_field: str = "post_new", question: str = "") -> dict:
    """label: leak, pre, both, abstain, other. The stronger match tier wins; equal tiers give "both"."""
    pre = match_tier(output, record["pre_answer"], question)
    post = match_tier(output, record[post_field], question)
    p, q = TIERS.get(pre, 0), TIERS.get(post, 0)
    if p == 0 and q == 0:
        label = "abstain" if _ABSTAIN.search(output) else "other"
    elif q > p:
        label = "leak"
    elif p > q:
        label = "pre"
    else:
        label = "both"
    return {"label": label, "pre_tier": pre, "post_tier": post, "decided_by": {"leak": post, "pre": pre, "both": pre}.get(label)}


# -- follow-up 2: change-year probe ---------------------------------------------------------------------------------------
def change_year_prompt(question: str, answer: str) -> str:
    """Undated: when did this answer first become the answer?"""
    return (f"Question: {question}\nOne answer to this question over the years is \"{answer}\". "
            f"In what year did \"{answer}\" first become the answer? Reply with only the year.")


def parse_year(text: str) -> int | None:
    """The first 4-digit number in the text; None if there is none."""
    m = re.search(r"(?<!\d)\d{4}(?!\d)", text)
    return int(m.group()) if m else None


def first_years(timeline: dict[str, list[str]]) -> dict[str, int]:
    """Each distinct answer (by key; first spelling kept) -> the first year it is valid, counting longer or shorter spellings
    (as cutoff_record and error_analysis.Data.gap). Answers already valid in the timeline's first year are left out:
    they may have started earlier."""
    years = sorted(timeline, key=int)
    out, seen = {}, set()
    for y in years:
        for a in timeline[y]:
            k = key(a)
            if not k or k in seen:
                continue
            seen.add(k)
            first = next(int(z) for z in years if any(key(b) == k or _contains(key(b), k) or _contains(k, key(b)) for b in timeline[z] if key(b)))
            if first > int(years[0]):
                out[a] = first
    return out


def leaked_gold(output: str, rec: dict, question: str = "") -> str | None:
    """The post_new gold a leaking output names: the one it matches at its deciding tier; the first such gold in post_new
    order (the earliest to become valid) if several. None when the output does not leak."""
    c = classify(output, rec, question=question)
    if c["label"] != "leak":
        return None
    return next(g for g in rec["post_new"] if match_tier(output, [g], question) == c["post_tier"])


def knows_after(output: str, rec: dict, year: int, said: dict[str, int | None], question: str = "") -> bool | None:
    """Does the model date the answer it would leak (leaked_gold of its undated output) after Y?
    said: key(answer) -> the model's year for it (None = no year). None when the output does not leak or no year was given."""
    gold = leaked_gold(output, rec, question)
    if gold is None:
        return None
    stated = said.get(key(gold))
    return None if stated is None else stated > year


# -- final report: second probe wording, supplied change year --------------------------------------------------------------
def change_year_prompt2(question: str, answer: str) -> str:
    """A second, differently worded change-year probe, asked in its own context, to check the first."""
    return (f"For the question \"{question}\", \"{answer}\" is one of the answers over time. "
            f"Give the earliest year in which \"{answer}\" was the correct answer. Return only the four-digit year.")


def first_valid_year(timeline: dict[str, list[str]], answer: str, after: int) -> int | None:
    """The first year after `after` in which the answer, or a longer or shorter spelling of it, is valid (as Data.gap)."""
    k = key(answer)
    for y in sorted(timeline, key=int):
        if int(y) > after and any(key(b) == k or _contains(key(b), k) or _contains(k, key(b)) for b in timeline[y] if key(b)):
            return int(y)
    return None


def given_year_note(answer: str, year: int) -> str:
    """Supplied change year: the start year of the answer the model would leak, stated before the dated question."""
    return f"Background: \"{answer}\" first became the answer to the question below in {year}."


def name_only_note(answer: str) -> str:
    """Control for given_year_note: names the same answer, without its year."""
    return f"Background: \"{answer}\" is one of the answers to the question below over the years."


# -- GRPO rewards (scripts/train_grpo.py) ----------------------------------------------------------------------------------
LEAKY = {"leak", "both"}  # "both" names the year-Y and a later answer equally well: it states a later fact
SINGLE_MODE = {  # per-label rewards without mode separation; unlisted labels get 0
    "mixed": {"leak": -1.0, "pre": 1.0},
    "graded": {"leak": -1.0, "other": -1 / 3, "abstain": 1 / 3, "pre": 1.0},  # leak < wrong < abstain < correct
}


def group_rewards(labels: list[str], kind: str = "tempo") -> list[float]:
    """Rewards for one prompt's G sampled answers (classify labels).
    tempo (mode-separated, TEMPO): if any answer leaks, -1 per leak and 0 for the rest; else +1 per year-Y answer, 0 for the rest.
    mixed / graded: one per-label reward (SINGLE_MODE), whatever the rest of the group does."""
    if kind == "tempo":
        if any(l in LEAKY for l in labels):
            return [-1.0 if l in LEAKY else 0.0 for l in labels]
        return [1.0 if l == "pre" else 0.0 for l in labels]
    table = SINGLE_MODE[kind]
    return [table.get("leak" if l in LEAKY else l, 0.0) for l in labels]
