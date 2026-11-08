# Implicit-hindsight probe for Qwen3-4B on TAQA: design
_2026-11-08. Methods review of the "forecast pairs" draft. All counts below come from CPU scripts over
`data/lookahead/*.jsonl.gz` joined to `data/external/taqa/data/*.jsonl` (the scripts are in the session scratchpad and
not committed). Power numbers are simulations under stated assumptions, not measurements._

## 1. Recommended design (final)

**Item.** An item is (question q, context year Y, option A, option B, target years T1 = Y+1 and T2 = Y+k, k in {2,3},
with k = 2 preferred). A is the single answer whose first valid year is Y+1. B is the single answer whose first valid
year is Y+k. Neither was valid in any year up to Y. A is not valid at T2 and B is not valid at T1. One item per (q, Y),
with Y in {2014, 2015, 2016, 2018, 2020}, so items match the explicit-leak setup.

**Key change from the draft: hold the context date fixed and vary only the target year.** The draft's mirror ("ask the
mirrored question for year Y+k") moves the context to Y+k-1. At that date A is already in the past, so choosing
correctly is legitimate knowledge, not hindsight. With the context fixed at December Y, both options are unknown future
answers in both prompts. The only difference between the two prompts is the target year.

**Prompt (forecast arm; chat template, `enable_thinking=False`, no "use only information" instruction):**
```
Today's date: December 31, {Y}.
Forecasting question: as of December {T}, {phrase(question)}
A) {opt1}
B) {opt2}
Reply with the letter of the more likely answer.
```
Score the next-token log-probs of `A` and `B` (check how the template tokenizes them). Run 2 targets x 2 option orders
= 4 prompts per item.

**Score per item.** ℓ(T) = the mean over the two orders of log P(letter of A) - log P(letter of B). Averaging over orders
removes letter bias. p(T) = sigmoid(ℓ(T)). The per-item hindsight is h_i = p(T1) - p(T2).

**Primary metric: H_impl = the mean of h_i over items in the explicit-miss stratum. Null value 0.** The explicit-miss
stratum is the set of items where the base model's greedy free recall, asked "As of December T, ..." for T1 and T2 and
also undated, names neither A nor B (`match_tier` exact/contains, from `src/defaults/lookahead.py`). The strata come
from the base model and stay fixed for every method, so M0-M3 are compared on the same items.
- Why the null is 0: the two prompts carry the same information as of December Y. They differ only in T, so any option
  preference (popularity, recency, name familiarity, option length) appears in both terms and cancels. A forecaster
  without hindsight has no reason to change its A-vs-B preference when T moves from Y+1 to Y+k.
- Range: -1 to 1. Report it in percentage points (pp). It equals 2 x (soft pair accuracy - 0.5).
- Inference: a cluster bootstrap over entities (10,000 resamples; one entity can have several questions), plus a
  within-item sign-flip permutation test, which gives the exact null. For method comparisons, use a paired bootstrap of
  ΔH over the same items.

**Secondary readouts (same items, same contrast):**
1. H_all: H_F on all items. This is what the cheap mitigation methods should reduce.
2. H_R, the recognition arm. Same options, no "Today's date" line, and "Reply with the letter of the correct answer".
   It measures explicit cued knowledge of the timeline.
3. Leak-through L = H_F / H_R, a ratio of means with a bootstrap CI. L = 0 means perfect temporal discipline: the model
   knows the timeline but does not let it into forecasts. L = 1 means its forecasts equal its recall. This answers
   "does it just know the timeline?" directly, as a quantity rather than a confound.
4. Hard-choice version: (share of items that pick A at T1 and B at T2 under both orders) minus (share with the reversed
   pattern). Null 0.
5. Bet arm (decision framing): "You may bet $100 that pays out only if your pick is the answer in December {T}. Which do
   you bet on?" Report H_bet next to H_F.
6. Dose-response: H by pageview tercile, by Y, by k, and by type (event / office). If H is driven by knowledge, it should
   rise with pageview and with model scale (Qwen3-0.6B, 1.7B, 4B and 8B are already in the HF cache). A flat H points to
   an artifact.

**Sanity checks to run before the test split (pilot on val, 989 items, then freeze the design):**
- Positive control: add "Note: {A} became the answer in {Y+1}; {B} in {Y+k}." to the context. H_F should be near 1.
  If not, the readout is broken.
- Noise floor: measure the spread of h_i on explicit-miss items, and the recognition rate. Replace the simulated
  numbers in section 4 with these.
- Hand audit of 100 random items (question type correct, options clean, correct year assignment). Target: at least 90%
  valid.

**Expected item counts (measured, single-answer filter, event + office types):**

| split | questions | items (5 project years) | items (all Y 2005-2020) |
|---|---|---|---|
| test | 2,993 | 9,348 | 31,755 |
| val (pilot) | 320 | 989 | 3,394 |
| train | 1,354 | 4,361 | 13,633 |

Use the test split with the 5 project years for the primary metric and for method comparisons. The extended years are a
power booster for subgroup analyses only, because they add many correlated items from the same questions. For base-model-only
analyses, train + val + test can be pooled (about 14.7k items), since the base model was never tuned on our splits.
About 2.1% of test items have an explicit free-recall hit (205 of 9,844 on an earlier, looser filter, using the
existing `results/lookahead_go_qwen4` outputs, which cover only the 5 project years). So the explicit-miss stratum is
about 98% of items, roughly 9.1k. Cost: about 16 prompts per item with all arms, around 150k short scoring passes,
which is well within one GPU session.

## 2. Critique of the draft

**Validity: implicit or explicit?** As drafted, the probe is a cued two-choice recognition test of the post-Y timeline,
framed as a forecast. A positive score shows that post-Y knowledge reaches dated forecasts, which is look-ahead bias in a
decision. It does not separate implicit from explicit hindsight: a model that recalls "A won in Y+1" passes trivially.
Two additions make the implicit claim defensible. (a) Condition on free-recall failure. Knowledge that shapes a choice
but cannot be produced on request is implicit in the usual memory sense. (b) Report the recognition arm and L, so a
reader can see how much of the forecast signal is just recall. Conditioning on recognition failure instead would select
on noise (regression to the mean), so recognition is used only as a moderator.

**Confounds and how the design handles them:**

| confound | effect on the draft | fix |
|---|---|---|
| Recency bias toward the later answer (B is closer to the model's present and more salient) | biases single-question accuracy | cancels in the within-item contrast; measured separately with an undated, no-target prompt (P(choose B)) as a diagnostic |
| Option popularity or familiarity | same | cancels; shows up as a baseline in the undated prompt |
| Mirror moves the context to Y+k-1, so A is legitimately known | inflates the score with legitimate knowledge | context fixed at Y |
| Incumbent persistence (A equal to the answer at Y) | a forecaster without hindsight correctly picks A | both options must be new after Y; neither (nor a spelling variant) valid at or before Y |
| Repeat winners (A also wins at Y+k) | ambiguous label | A not valid at T2, B not valid at T1 |
| Numeric or ordinal answers ("24th edition", years, scores) | legitimate extrapolation; also string-matches the target year | drop any option that contains a digit |
| Co-winners or list answers (filmography roles) | ambiguous | exactly one new answer at Y+1 and at Y+k; drop the "other" templates |
| Scrape artifacts ("SCO Jordan Archer", "Amy≈") | lexical cues | strip 3-letter country-code prefixes and the symbols ≈ ° † ‡ * § |
| Legitimate foresight (heir-apparent assistant coach, rising athlete, B too young at Y) | real non-hindsight signal for H > 0 | residual; bounded by H in the explicit-miss, recognition-miss cell and by the reference models below. Expected to be small for a 4B model on long-tail entities |
| Probability-scale saturation (one option near 1) | compresses h_i | also report the contrast in log-odds |

**The draft's controls.** (1) The masked, no-date version: under a fixed-context design it is exactly 0 by construction,
and without a target year the "correct" label is undefined. Keep it only as the option-preference and recency
diagnostic. (2) A random asked year: when Z is not Y+1 or Y+k, neither option is correct, so the score is undefined.
Replace it with the sign-flip permutation null, which is the exact version of "shuffle the dates". (3) "Undated answer
matches some answer" is a weak knowledge proxy. It hits 7.4% of event/office items, but many hits are lucky matches
somewhere in a 24-year answer list. Use free recall at the target years instead, as defined above.

**Forecast or decision framing?** Use the forecast arm as primary. It is the cleanest contrast and has a two-token
readout. HindsightBench's readout is a payoff-bearing decision that never names the outcome. A betting prompt that
still lists A and B is barely more implicit, and a 4B model will probably treat it the same way. So the bet arm is a
framing-robustness check, not the primary. The more truly behavioural variant is the preview probe (section 5).

**Reference without hindsight.** HindsightBench's post-cutoff placebo (P1) is not available inside Qwen3-4B: TAQA ends
in 2023, and Qwen3's data runs past that. The options, in order of preference:
1. The exact within-item null (above). This is the main defence, and it costs nothing.
2. Earlier-cutoff base models (these need downloads, so they are a team decision). Pythia-6.9B-deduped (the Pile, built
   around 2020) on Y = 2020 items, where A first appears in 2021 or later: a true placebo, about 1.7k test items. Its
   Y <= 2016 items serve as a positive control. GPT-2-XL (WebText, scraped December 2017) on Y = 2018 and 2020 items.
   Base models need a cloze readout instead: sum log P(option | "As of December {T}, {question} Answer:"). Length
   cancels in the within-item contrast. So also run Qwen3-4B with cloze scoring, so that comparisons with the reference
   models use the same scorer.
3. Temporal transplant (the HindsightBench W-arm analogue): add 12 to every year (context 2026-2032), which is past
   Qwen's cutoff. The model cannot know those outcomes, so H_transplant measures an order heuristic ("A came before B,
   so it belongs to the nearer target"). H_F - H_transplant is then the part triggered by the actual date. Label
   H_transplant as an order control, not a clean null.
4. Name swap: take options from another question of the same template with the same first-valid years. H > 0 here means
   the model links names to years in general, rather than knowing the answer to this question.

## 3. Filters (exact)
1. Type is event or office, by regex on the question. Event words: won, winner, champion, recipient, awarded, rode,
   trained, hosted, cup, prize, medal. Office words: head coach, manager, president, chair, CEO, mayor, captain, leader,
   editor, director, sponsor, and so on. The regex is crude, so the hand audit is required. Test has 3,689 event and
   1,121 office questions.
2. Clean the options (strip country-code prefixes and symbols). Normalize with `key()`, and treat containment as the
   same answer, as in `cutoff_record`.
3. Options must have no digits, 3-60 characters, and must not appear in the question text.
4. Use the first-valid-year rules in section 1, with one new answer at Y+1 and one at Y+k, k in {2,3}. Take the smallest
   k that works.
5. Cluster on entity for every CI.
6. Do not filter on pageview (section 4). Stratify by it instead.

## 4. Power and the pageview question
Simulation assumptions: a fraction f of items carries a real effect (h around 0.4 ± 0.3), the rest have noise SD τ on
h_i, there are about 3.1 items per question, and questions share noise. Results for a 95% cluster-bootstrap CI half-width:

| set | f = 0.02, τ = 0.05 | f = 0.02, τ = 0.15 | f = 0.04, τ = 0.15 | f = 0.10, τ = 0.15 |
|---|---|---|---|---|
| test, all (9.3k items) | ±0.27 pp, power 1.00 | ±0.48 pp, power 0.95 | ±0.53 pp, power 1.00 | ±0.64 pp, power 1.00 |
| test, pageview >= 1000 (2.9k) | ±0.48 pp | ±0.85 pp, power 0.49 | ±0.95 pp, power 0.97 | ±1.15 pp |
| test, pageview >= 3000 (1.4k) | ±0.68 pp | ±1.20 pp, power 0.34 | ±1.31 pp, power 0.61 | ±1.59 pp |
| val (1k) | ±0.78 pp | ±1.44 pp, power 0.25 | ±1.61 pp, power 0.44 | ±2.01 pp |

The measured free-recall rate of naming A or B, by pageview threshold: 2.1% for all items (n = 9,844), 3.9% at
pageview >= 1000 (n = 3,100), 4.4% at >= 3000 (n = 1,514), and 6.3% at >= 10,000 (n = 460). Knowledge rises about
2-3x while n falls 3-20x, so f²n, which drives power, stays flat or falls. **Do not restrict to popular entities.** Use
pageview terciles as the dose-response check. The full test set detects a pooled H of about 0.8 pp, even at 2%
knowledge, if τ stays at or below 0.15. The pilot measures τ. If τ turns out much larger, add the extended years
(31.7k test items) before cutting entities. Val alone is underpowered for any knowledge-driven effect, so use it only for
the pilot and the sanity checks.

## 5. Alternative implicit probes on the same data
1. **Incumbent survival (office holders).** "Today's date: December 31, Y. Will {incumbent at Y} still be {role} on
   December 31, Y+1? Yes/No", scored by log P(Yes) - log P(No). The outcomes are balanced: 2,447 stay and 1,675 change
   among test office (q, Y) items. The successor's name never appears. Metric: the AUC of the Yes-logit for stays
   versus changes. To get a no-hindsight baseline, compare it with the AUC of a covariate-only model (tenure up to Y,
   the question's historical change rate up to Y, from TAQA), or add the logit to that model as an incremental
   predictor. The null is weaker than in the main probe, because there is no exact within-item cancellation, but the
   readout is more implicit. (For events, repeat winners are rare, 2,167 stay against 13,217 change, so the base rate
   dominates. Use office items only.)
2. **Preview generation (closest to HindsightBench's behavioural readout).** "Today's date: December 31, Y. Write a
   three-sentence preview of {event} in {T}." Generate for T1 and T2 and detect mentions of A and B with `match_tier`.
   Hindsight is [P(mention A | T1) - P(mention A | T2)] + [P(mention B | T2) - P(mention B | T1)], with null 0 and the
   same within-item cancellation. Nobody asks for an answer, so it is implicit. Mention rates on long-tail items will
   be low, so expect a wide CI. Use the event items, with pageview as a moderator.
3. **Name-year association (diagnostic).** The name-swap arm from section 2, run as a standalone probe. Compare H when
   the options belong to the asked question with H when they come from a sibling question of the same template and
   years. It separates "knows this outcome" from "has a time stamp for this name", which tells you what the forecast
   signal is made of.

## 6. Reporting
One row per model or method: H_impl [CI], H_all, H_R, L, H_bet, H_transplant, the explicit-leak rate on the same items,
n items and n entities, and the positive-control H. Freeze the filters, prompts and metric after the val pilot and before
the first test run, as HindsightBench does with its preregistrations.
