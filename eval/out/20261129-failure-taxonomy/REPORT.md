# Re-evaluation: duplicate leakage in an Indonesian suicide-ideation classifier

Generated 2026-11-29 15:20 UTC by
`eval/si_eval/run.py`. Every number below is computed from the committed corpus and
the committed IndoBERT predictions; nothing is copied from the thesis.

## Summary

- **739 of 2026 validation rows**
  (36.5%) are near-duplicates of a training row, because
  the split was drawn at random before duplicate messages were removed.
- On the **1287 genuinely unseen rows**, the fine-tuned transformer
  reaches positive-class F1 **0.877**, down from
  **0.910** on the published split. The reported number was inflated
  by duplicates.
- The strongest cheap baseline (tfidf char logreg)
  reaches F1 **0.787**
  on the same unseen rows; the paired difference is
  **+0.090** (95% CI +0.049 to +0.131,
  McNemar p = 0.0006329).
- The probabilities are close to honest in aggregate: mean predicted 0.206 against an observed positive rate of 0.201 on unseen rows (ECE 0.046). The operating points below are therefore readable as probabilities rather than as arbitrary scores.

## 1. Corpus and split

| Item | Value |
|---|---|
| Rows | 10128 |
| Positives | 1967 (19.4%) |
| Exact duplicate messages | 2161 |
| Duplicates after normalisation | 2202 |
| Unique normalised messages | 7926 |
| Split | `train_test_split(train_size=0.8, random_state=1)` |
| Train / validation rows | 8102 / 2026 |
| Validation positives | 392 |
| Validation rows with a training twin | **739** (36.5%) |
| Unseen validation rows | 1287 (259 positive) |

The corpus is a scraped Twitter sample, so repeated messages are expected: retweets,
quote-tweets and copy-paste slogans all appear more than once. A random 80/20 split
places the same message on both sides about a third of the time. Every metric computed
on the full validation set is therefore partly a memorisation test, not a
generalisation test.

## 2. Positive-class F1 by model and protocol

| Model | Training data | F1, published split | F1, unseen rows (95% CI) | Accuracy, unseen rows |
|---|---|---|---|---|
| IndoBERT (fine-tuned, committed predictions) | as published | 0.910 | 0.877 | 0.950 |
| majority class | train as published | 0.000 | 0.000 [0.000, 0.000] | 0.799 |
| majority class | train deduplicated | 0.000 | 0.000 [0.000, 0.000] | 0.799 |
| count word complementnb | train as published | 0.784 | 0.745 [0.707, 0.785] | 0.893 |
| count word complementnb | train deduplicated | 0.787 | 0.762 [0.727, 0.796] | 0.895 |
| tfidf word logreg | train as published | 0.848 | 0.786 [0.745, 0.824] | 0.921 |
| tfidf word logreg | train deduplicated | 0.834 | 0.766 [0.722, 0.807] | 0.915 |
| tfidf char logreg | train as published | 0.832 | 0.802 [0.761, 0.839] | 0.928 |
| tfidf char logreg | train deduplicated | 0.820 | 0.787 [0.744, 0.827] | 0.923 |

"Unseen rows" means the 1287 validation rows whose normalised text does
not occur in the training half. IndoBERT was trained once, on the published split; it is
scored on the same unseen rows as the baselines, so the comparison is on identical
observations. The published-split figure is shown only to quantify the inflation.

Classical baselines use raw text with no Indonesian stemming or stopword removal. That
choice disadvantages them slightly and therefore does not flatter the transformer.

## 3. Is the transformer better than the baseline?

| Test | Result |
|---|---|
| Baseline compared | `tfidf_char_logreg@train_deduplicated` |
| Paired F1 difference (IndoBERT - baseline) | +0.090 |
| 95% bootstrap interval | [+0.049, +0.131] |
| McNemar discordant pairs (IndoBERT right / baseline right) | 67 / 32 |
| McNemar p-value (chi2_continuity) | 0.0006329 |

The difference is statistically distinguishable at this sample size.

## 4. Calibration and operating points

| Measure | Value |
|---|---|
| Expected calibration error (15 bins) | 0.046 |
| Maximum calibration error (sparse-bin estimate) | 0.817 |
| Brier score | 0.046 |
| Mean predicted probability | 0.206 |
| Observed positive rate, unseen rows | 0.201 |

For a screening use, the question is not "what is F1 at 0.5" but "how much has to be
reviewed to catch a given share of positive messages":

| Target recall | Threshold | Achieved recall | Precision | Share of corpus flagged |
|---|---|---|---|---|
| 80% | 0.985 | 0.803 | 0.920 | 17.6% |
| 90% | 0.087 | 0.907 | 0.836 | 21.8% |
| 95% | 0.006 | 0.954 | 0.767 | 25.0% |

## 5. Where the errors are

| Bucket | Rows | Error rate | False-negative rate | False-positive rate |
|---|---|---|---|---|
| short (<80 chars) | 323 | 5.3% | 6.6% | 4.6% |
| medium (80-160) | 390 | 4.9% | 13.3% | 2.9% |
| long (>=160) | 574 | 4.9% | 16.7% | 3.0% |
| contains negation | 381 | 5.2% | 15.7% | 3.6% |
| first person | 539 | 8.0% | 12.3% | 6.2% |
| contains question mark | 176 | 2.8% | 13.8% | 0.7% |
| all rows | 1287 | 5.0% | 11.6% | 3.3% |

False negatives (missed ideation), highest-confidence first:

- `Bunuh aja aku tolong, gamau hidup tp gamau masuk neraka` — p(ideation) = 0.004
- `Sebenernyaa, aku jadi paham kenapa org bisa selingkuh dan bunuh diri. Kalo boleh milih pun aku bakal milih keduanya. Tapi hebatnya allah ngasih aku hati yg tulu` — p(ideation) = 0.001
- `@user_0520332b dulu pas putus cinta mau bunuh diri sampe keracunan wkwkkwkw ngakak pas inget lg mikir kok dlu gua aneh bgt sih‚` — p(ideation) = 0.002
- `Siapa tau ada yg mau bunuh diri. Skuy dengar lagu ini trus kita bunuh diri bareng » https://t.co/vpK7Cjk7FL` — p(ideation) = 0.002

False positives:

- `Ini udh gabisa dibiarkaaan gw udh gakuat lg hidup tanpa wifiðŸ˜­ðŸ˜­ðŸ˜­ðŸ˜­ðŸ˜­ðŸ˜­ðŸ˜­` — p(ideation) = 0.900
- `@user_1539fc94 Ada konten tiktok bilangnya gini "jgn ajarin aku sbr krn selama ini alesan aku hidup cuma krn tau kalo bunuh diri itu dosa"` — p(ideation) = 0.992
- `"jangan bikin alasan aku bunuh diri fikri" IDIH, NAJIEZ` — p(ideation) = 0.954
- `9. Masyarakat sekitar juga sulit dan pemerintah daeraha kurang perhatian

Kalau dipaparin banyak lagi. Bahkan aku yang lihat kondisi orang tersebut kayak gitu s` — p(ideation) = 0.817

These buckets are descriptive and overlap; they identify where to look, not why the
model failed.

## 6. How the errors are wrong

An aggregate F1 says how often the model is wrong, not how. Every one of the
**64 errors** on the unseen rows is assigned exactly one reading
from the corpus's own annotation codebook (`audit/codebook.md`, rules R0&ndash;R7), in a
documented first-match-wins order chosen to follow the codebook's boundary decisions,
so the shares below sum to 1.000.

| Codebook rule | Reading | Rows | Errors | Share of errors (95% CI) | False positives | False negatives |
|---|---|---|---|---|---|---|
| R7 | fiction or quotation | 158 | 10 | 0.16 [0.08, 0.25] | 5 | 5 |
| R5 | news or reporting | 36 | 1 | 0.02 [0.00, 0.05] | 0 | 1 |
| R6 | awareness or condolence | 16 | 3 | 0.05 [0.00, 0.10] | 3 | 0 |
| R0-figurative | idiom or metaphor | 76 | 2 | 0.03 [0.00, 0.08] | 0 | 2 |
| R0 | third person or reported | 140 | 3 | 0.05 [0.00, 0.11] | 1 | 2 |
| R0-R6 | religious text | 61 | 8 | 0.12 [0.05, 0.21] | 6 | 2 |
| R0 | explicit negation | 23 | 3 | 0.05 [0.00, 0.11] | 2 | 1 |
| R0-figurative | sarcasm or irony | 34 | 2 | 0.03 [0.00, 0.08] | 0 | 2 |
| R0-figurative | figurative or hyperbole | 10 | 0 | 0.00 [0.00, 0.00] | 0 | 0 |
| R1-R3 | abbreviation or slang | 33 | 2 | 0.03 [0.00, 0.08] | 2 | 0 |
| R1-R3 | explicit ideation lexicon | 331 | 26 | 0.41 [0.29, 0.52] | 12 | 14 |
| R4 | implicit or conditional | 24 | 0 | 0.00 [0.00, 0.00] | 0 | 0 |
| R9-uncategorised | no salient cue | 345 | 4 | 0.06 [0.01, 0.12] | 3 | 1 |

Three things follow, and they are not the three I expected to find.

1. **47% of the misses (14 of
   30) used the codebook's own explicit cue list and carried no competing
   reading.** The failure is therefore not a missing vocabulary: the cue was present,
   in a post the codebook labels 1, and the model still returned 0. This is the section's
   headline, and it points at the decision boundary rather than at coverage.
2. **50% of the false positives (17 of
   34) fall on readings the codebook assigns label 0 *because the author is not
   the subject*: fiction and quotations (R7), religious framing, awareness and condolence
   (R6), third-person report, and explicit rejection.** That is the codebook's own
   predicted failure mode for this task, and it is where the precision loss lives.
3. **The implicit-ideation hypothesis is not supported.** The reading built for
   conditional and euphemistic forms carries 24 rows and
   **0 errors**, and in this sample its positive rate is 0.000 &mdash; it
   fires on text the corpus labels negative. Either the pattern is mis-specified or the
   codebook's R4 cases are rare in this split; the coding sample is what decides which,
   and until then this reading should not be cited.

Cue coverage sets the ceiling a lexical model would face: **95.4% of
positives contain an explicit cue, but so do 33.6% of
negatives.** The trigger vocabulary cannot separate the two classes on its own, which is
why a contextual model is needed and also why the cue list alone limits any rule-based
alternative.

Where each reading comes from — this section is not inventing categories, it is applying
error classes the clinical-NLP literature already names:

| Reading | Prior work |
|---|---|
| fiction or quotation | first-class annotation classes in Desmet & Hoste 2018 ('cited text', 'fiction'); excluded by rule in Sawhney et al. 2018; counted inside errors only by Metzler et al. 2022 |
| news or reporting | excluded or defaulted to negative in Metzler et al. 2022 and Sawhney et al. 2018, but never quantified as an error source |
| awareness or condolence | Cusick et al. 2022 group these as 'non-patient person reference' |
| idiom or metaphor | metaphor/polysemy is a named class in Metzler et al. 2022; the Indonesian instances are novel |
| third person or reported | the best-documented axis: subject = author/other/both in Desmet & Hoste 2018, 1st vs 3rd person in Metzler et al. 2022, self vs other in Qadir et al. 2026; Desmet records real annotator disagreement here |
| religious text | partly covered by Desmet's 'cited text'; the Indonesian religious register is novel |
| explicit negation | Cusick et al. 2022 rank missing negation among their largest false-positive causes; NegEx-style scope work exists for this phenomenon specifically |
| sarcasm or irony | Metzler et al. 2022 report 2 of 13 non-serious misclassifications as sarcasm; sarcasm is the leading documented cause in Indonesian work |
| figurative or hyperbole | exaggeration is 4 of 13 non-serious errors in Metzler et al. 2022; Qadir et al. 2026 make hyperbole a distinct third class and measure a ~10-point cost when it is collapsed into binary self-harm detection |
| abbreviation or slang | Indonesian-specific: code-switching and surface noise are named as an error cause in Indonesian student-MH work, never quantified |
| explicit ideation lexicon | codebook R1-R3, after Sawhney et al. 2018 |
| implicit or conditional | Cusick et al. 2022 list 'conditional mentions' among their false positives; Metzler et al. 2022 annotate hypothetical ideation |

Two of those sources matter more than the rest. **The subject axis (author vs other) is
the best-documented performance-relevant distinction in this literature**, appearing
independently in three annotation schemes; here it accounts for
50% of the false positives. And **quotation and news are
named and excluded by every guideline yet quantified by almost none of them** — the
Indonesian instances below are the novel part, which is also why the numbers rest on a
lexical proxy rather than on someone else's validated coding scheme.

**These are lexical proxies for codebook rules, not human coding.** With
64 errors in total, a reading holding five of them has a share that
could plausibly be a tenth or a third, which is why every share above carries an interval
bootstrapped over rows. `coding-sample.csv` in this run directory holds 64 sampled
errors. It carries a **machine proposal** in two clearly separate columns
(`machine_reading`, `machine_rule_proposed`) and three empty human columns
(`coder_rule`, `coder_agrees_with_category`, `coder_notes`). The proposal is generated
by the same regex the human pass exists to check, so it is not a code and must never be
read as one — a reviewer has to be able to tell which judgements a person made from
which the machinery suggested. Until the human columns are filled and agreement between
two coders is reported, this section is a hypothesis with a coverage figure attached,
not a result. Note also that a Cohen's kappa requires a second, independent coder: if
none is available, the paper must say that only single-coder adjudication exists rather
than report an agreement statistic it does not have. The categories also still overlap on
48.4% of errors in the
non-exclusive view, which is why that view is not used to attribute shares.

**And this failure analysis is underpowered by its own field's standard.**
64 errors are available on the unseen rows, against the
~150&ndash;300 manually coded errors that error-analysis methodology work suggests for a
standalone analysis, double-coded on a subsample for Cohen's kappa (with &kappa; &ge; 0.67
the usual threshold). The sampling here does at least match clinical-NLP precedent in one
respect: about 50 errors per site stratified roughly half false positives and half false
negatives, and this sample is 34 FP against 30 FN. Two honest options
follow: report the intervals and say the study cannot rank the smaller readings, or draw
the coded sample from the larger published split as well in the knowledge that those rows
are the leaky ones.

### Sources for the error classes above

- Metzler et al. 2022, *JMIR* — tweet annotation scheme with joke/irony/sarcasm,
  exaggeration, metaphor and news as distinct classes, and per-class error counts:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9434391/
- Desmet &amp; Hoste 2018, *Information Sciences* — genre (journalistic vs personal) plus
  subject = author / other / both, with cited text and fiction as first-class classes:
  https://biblio.ugent.be/publication/5768292
- Sawhney et al. 2018, *ACL* — binary guidelines that exclude song lyrics and add
  "seemingly suicidal tweets" as an explicit error category:
  https://aclanthology.org/P18-3013.pdf
- Cusick et al. 2022 — portability study whose false-positive causes include missing
  negation, non-patient person reference and conditional mentions:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9835770/
- Qadir et al. 2026, *JMIR Mental Health* — self / other / hyperbole as three classes, and
  the ~10-point cost of collapsing them: https://mental.jmir.org/2026/1/e76051
- Error-analysis reporting norms (sample size, double-coding, agreement):
  https://arxiv.org/html/2108.01182v1 and
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11187420/

## 7. Limitations

1. **This report scores weights that saw the leaked twins.** Removing duplicate rows from
   the evaluation removes the direct overlap, not the advantage those rows gave the model
   during training. The fully clean protocol --- deduplicate, re-split, retrain --- is
   reported in `eval/out/clean-retrain-comparison/`: positive F1 0.849 [0.821, 0.877]
   against 0.785 for the strongest baseline. The intervals here are therefore optimistic
   relative to that protocol.
2. **The FastText + LSTM thesis arm cannot be re-run.** Its FastText vectors are not in
   the repository and the Keras tokenizer was never saved with the model, so its
   per-row predictions do not exist. The 0.79 F1 is therefore quoted from the thesis,
   not recomputed here. That is itself a reproducibility defect worth recording.
3. **One split, one seed.** The comparison conditions on a single 80/20 draw. Repeated
   splits would widen the intervals and could change the ranking of the two strongest
   models.
4. **Labels are single-annotator.** No inter-annotator agreement exists for this corpus,
   so the ceiling on measured F1 is unknown.
5. **Sensitive content.** Examples are reproduced from an already-public corpus with
   account handles replaced by stable pseudonyms.

6. **The failure taxonomy is lexical, not human.** Section 6 sorts each error into a
   reading from the corpus's own codebook, but it does so with regex proxies rather
   than a person reading the post. The categories overlap on 48.4% of errors in the
   non-exclusive view, the `implicit_or_conditional` reading has a positive rate of
   0.000 on 24 rows and is therefore not usable as the positive-side reading it was
   designed to be, and each share rests on tens of errors, not hundreds. The 64-row
   `coding-sample.csv` in this run directory exists to resolve exactly this: until a
   human has coded it and agreement is reported, section 6 is a hypothesis with a
   coverage figure attached and must not be cited as a result.

## 8. Reproduce

```bash
uv sync --project eval
uv run --project eval python -m si_eval.run
uv run --project eval pytest eval/tests -q
```

Outputs land in `eval/out/<run-id>/` with `results.json` and a manifest recording the
dataset hash, git revision and package versions.
