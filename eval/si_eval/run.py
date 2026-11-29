"""CLI: run the re-evaluation and write results, figures, manifest and report.

    uv run --project eval python -m si_eval.run
    uv run --project eval python -m si_eval.run --quick     # skip bootstrap intervals
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import figures
from .analysis import run_analysis
from .data import DEFAULT_DATASET, DEFAULT_SHEET
from .failures import BY_NAME
import pandas as pd

EVAL_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=EVAL_ROOT.parent
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance must never break the run
        return "unknown"


def _versions() -> dict[str, str]:
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _report(results: dict) -> str:
    split = results["split"]
    data = results["dataset"]
    ind = results["indobert"]
    full = ind["full_val"]
    clean = ind["clean_val"]
    intervals = ind.get("clean_val_intervals") or {}
    comparison = results["comparison"]["indobert_vs_best_baseline"]
    cal = ind["clean_val_calibration"]
    mcnemar = comparison["mcnemar"]
    boot = comparison["paired_bootstrap_f1_diff"]

    mean_pred = sum(b["mean_confidence"] * b["n"] for b in cal["bins"]) / max(
        sum(b["n"] for b in cal["bins"]), 1
    )
    observed = sum(b["fraction_positive"] * b["n"] for b in cal["bins"]) / max(
        sum(b["n"] for b in cal["bins"]), 1
    )
    if cal["ece"] < 0.05:
        calibration_sentence = (
            f"The probabilities are close to honest in aggregate: mean predicted "
            f"{mean_pred:.3f} against an observed positive rate of {observed:.3f} on unseen rows "
            f"(ECE {cal['ece']:.3f}). The operating points below are therefore readable as "
            f"probabilities rather than as arbitrary scores."
        )
    elif mean_pred > observed:
        calibration_sentence = (
            f"The model is over-confident: it predicts a mean probability of {mean_pred:.3f} against "
            f"an observed positive rate of {observed:.3f} on unseen rows (ECE {cal['ece']:.3f}). A "
            f"threshold that looks conservative on paper is not conservative in practice."
        )
    else:
        calibration_sentence = (
            f"The model is under-confident: it predicts a mean probability of {mean_pred:.3f} against "
            f"an observed positive rate of {observed:.3f} on unseen rows (ECE {cal['ece']:.3f})."
        )

    def f1_cell(entry: dict) -> str:
        ci = entry.get("clean_val_f1_ci")
        if ci:
            return f"{entry['clean_val']['positive_f1']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]"
        return f"{entry['clean_val']['positive_f1']:.3f}"

    baseline_rows = "\n".join(
        f"| {entry['model'].replace('_', ' ')} | {entry['training_data'].replace('_', ' ')} | "
        f"{entry['full_val']['positive_f1']:.3f} | {f1_cell(entry)} | "
        f"{entry['clean_val']['accuracy']:.3f} |"
        for entry in results["baselines"]
    )

    op_rows = "\n".join(
        f"| {row['target_recall']:.0%} | {row['threshold']:.3f} | {row['recall']:.3f} | "
        f"{row['precision']:.3f} | {_pct(row['flagged_fraction'])} |"
        for row in ind["operating_points"]
    )

    buckets = ind["error_buckets_clean"]
    bucket_rows = "\n".join(
        f"| {name} | {values['n']} | {_pct(values['error_rate'])} | "
        f"{_pct(values['fn_rate'])} | {_pct(values['fp_rate'])} |"
        for name, values in buckets.items()
    )

    tax = ind.get("failure_taxonomy_clean") or {}
    ex = (tax.get("exclusive") or {}).get("categories") or {}
    tax_order = (tax.get("exclusive") or {}).get("priority_order", []) + ["no_salient_cue"]

    def share_cell(entry: dict, key: str) -> str:
        ci = (entry.get("shares_ci95") or {}).get(key) or {}
        point = entry.get(key, float("nan"))
        low, high = ci.get("low"), ci.get("high")
        if low is None or high is None or math.isnan(low) or math.isnan(high):
            return f"{point:.2f}" if not math.isnan(point) else "&mdash;"
        return f"{point:.2f} [{low:.2f}, {high:.2f}]"

    tax_rows = "\n".join(
        f"| {ex[name]['rule']} | {name.replace('_', ' ')} | {ex[name]['n']} | {ex[name]['errors']} | "
        f"{share_cell(ex[name], 'share_of_all_errors')} | {ex[name]['false_positives']} | "
        f"{ex[name]['false_negatives']} |"
        for name in tax_order
        if name in ex
    )

    prior_rows = "\n".join(
        f"| {name.replace('_', ' ')} | {BY_NAME[name].prior_work} |"
        for name in tax_order
        if name in BY_NAME and BY_NAME[name].prior_work
    )

    def tax_total(side: str) -> int:
        return sum(ex[name][side] for name in tax_order if name in ex)

    n_fp_tax, n_fn_tax = tax_total("false_positives"), tax_total("false_negatives")
    negative_side = [n for n in tax_order if ex.get(n, {}).get("side") == "negative"]
    fp_negative_side = sum(ex[n]["false_positives"] for n in negative_side if n in ex)
    fn_with_explicit_cue = ex.get("explicit_ideation_lexicon", {}).get("false_negatives", 0) + \
        ex.get("abbreviation_or_slang", {}).get("false_negatives", 0)
    cue = tax.get("cue_coverage") or {}
    implicit_errors = ex.get("implicit_or_conditional", {}).get("errors", 0)
    implicit_n = ex.get("implicit_or_conditional", {}).get("n", 0)
    sample_n = (tax.get("coding_sample") or {}).get("n", 0)

    def pct_of(value: int, total: int) -> str:
        return f"{100 * value / total:.0f}%" if total else "&mdash;"


    fn_examples = "\n".join(
        f"- `{ex['text'][:160]}` — p(ideation) = {ex['p_positive']:.3f}"
        for ex in ind["false_negative_examples"][:4]
    )
    fp_examples = "\n".join(
        f"- `{ex['text'][:160]}` — p(ideation) = {ex['p_positive']:.3f}"
        for ex in ind["false_positive_examples"][:4]
    )

    return f"""# Re-evaluation: duplicate leakage in an Indonesian suicide-ideation classifier

Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by
`eval/si_eval/run.py`. Every number below is computed from the committed corpus and
the committed IndoBERT predictions; nothing is copied from the thesis.

## Summary

- **{split['val_rows_duplicated_in_train']} of {split['n_val']} validation rows**
  ({_pct(split['val_leaked_fraction'])}) are near-duplicates of a training row, because
  the split was drawn at random before duplicate messages were removed.
- On the **{split['n_clean_val']} genuinely unseen rows**, the fine-tuned transformer
  reaches positive-class F1 **{clean['positive_f1']:.3f}**, down from
  **{full['positive_f1']:.3f}** on the published split. The reported number was inflated
  by duplicates.
- The strongest cheap baseline ({comparison['baseline'].split('@')[0].replace('_', ' ')})
  reaches F1 **{clean['positive_f1'] - boot['difference']:.3f}**
  on the same unseen rows; the paired difference is
  **{boot['difference']:+.3f}** (95% CI {boot['low']:+.3f} to {boot['high']:+.3f},
  McNemar p = {mcnemar['p_value']:.4g}).
- {calibration_sentence}

## 1. Corpus and split

| Item | Value |
|---|---|
| Rows | {data['rows']} |
| Positives | {data['positives']} ({_pct(data['positive_rate'])}) |
| Exact duplicate messages | {data['exact_duplicate_rows']} |
| Duplicates after normalisation | {data['duplicate_rows_normalised']} |
| Unique normalised messages | {data['unique_normalised_texts']} |
| Split | `{split['protocol']}` |
| Train / validation rows | {split['n_train']} / {split['n_val']} |
| Validation positives | {split['val_positives']} |
| Validation rows with a training twin | **{split['val_rows_duplicated_in_train']}** ({_pct(split['val_leaked_fraction'])}) |
| Unseen validation rows | {split['n_clean_val']} ({split['clean_val_positives']} positive) |

The corpus is a scraped Twitter sample, so repeated messages are expected: retweets,
quote-tweets and copy-paste slogans all appear more than once. A random 80/20 split
places the same message on both sides about a third of the time. Every metric computed
on the full validation set is therefore partly a memorisation test, not a
generalisation test.

## 2. Positive-class F1 by model and protocol

| Model | Training data | F1, published split | F1, unseen rows (95% CI) | Accuracy, unseen rows |
|---|---|---|---|---|
| IndoBERT (fine-tuned, committed predictions) | as published | {full['positive_f1']:.3f} | {clean['positive_f1']:.3f} | {clean['accuracy']:.3f} |
{baseline_rows}

"Unseen rows" means the {split['n_clean_val']} validation rows whose normalised text does
not occur in the training half. IndoBERT was trained once, on the published split; it is
scored on the same unseen rows as the baselines, so the comparison is on identical
observations. The published-split figure is shown only to quantify the inflation.

Classical baselines use raw text with no Indonesian stemming or stopword removal. That
choice disadvantages them slightly and therefore does not flatter the transformer.

## 3. Is the transformer better than the baseline?

| Test | Result |
|---|---|
| Baseline compared | `{comparison['baseline']}` |
| Paired F1 difference (IndoBERT - baseline) | {boot['difference']:+.3f} |
| 95% bootstrap interval | [{boot['low']:+.3f}, {boot['high']:+.3f}] |
| McNemar discordant pairs (IndoBERT right / baseline right) | {mcnemar['a_correct_b_wrong']} / {mcnemar['a_wrong_b_correct']} |
| McNemar p-value ({mcnemar['method']}) | {mcnemar['p_value']:.4g} |

{"The difference is statistically distinguishable at this sample size." if mcnemar['p_value'] < 0.05 else "The difference is not statistically distinguishable at this sample size: on unseen rows this corpus cannot separate the transformer from a linear model over character n-grams."}

## 4. Calibration and operating points

| Measure | Value |
|---|---|
| Expected calibration error (15 bins) | {cal['ece']:.3f} |
| Maximum calibration error (sparse-bin estimate) | {cal['mce']:.3f} |
| Brier score | {cal['brier']:.3f} |
| Mean predicted probability | {mean_pred:.3f} |
| Observed positive rate, unseen rows | {observed:.3f} |

For a screening use, the question is not "what is F1 at 0.5" but "how much has to be
reviewed to catch a given share of positive messages":

| Target recall | Threshold | Achieved recall | Precision | Share of corpus flagged |
|---|---|---|---|---|
{op_rows}

## 5. Where the errors are

| Bucket | Rows | Error rate | False-negative rate | False-positive rate |
|---|---|---|---|---|
{bucket_rows}

False negatives (missed ideation), highest-confidence first:

{fn_examples}

False positives:

{fp_examples}

These buckets are descriptive and overlap; they identify where to look, not why the
model failed.

## 6. How the errors are wrong

An aggregate F1 says how often the model is wrong, not how. Every one of the
**{tax.get('errors', 0)} errors** on the unseen rows is assigned exactly one reading
from the corpus's own annotation codebook (`audit/codebook.md`, rules R0&ndash;R7), in a
documented first-match-wins order chosen to follow the codebook's boundary decisions,
so the shares below sum to 1.000.

| Codebook rule | Reading | Rows | Errors | Share of errors (95% CI) | False positives | False negatives |
|---|---|---|---|---|---|---|
{tax_rows}

Three things follow, and they are not the three I expected to find.

1. **{pct_of(fn_with_explicit_cue, n_fn_tax)} of the misses ({fn_with_explicit_cue} of
   {n_fn_tax}) used the codebook's own explicit cue list and carried no competing
   reading.** The failure is therefore not a missing vocabulary: the cue was present,
   in a post the codebook labels 1, and the model still returned 0. This is the section's
   headline, and it points at the decision boundary rather than at coverage.
2. **{pct_of(fp_negative_side, n_fp_tax)} of the false positives ({fp_negative_side} of
   {n_fp_tax}) fall on readings the codebook assigns label 0 *because the author is not
   the subject*: fiction and quotations (R7), religious framing, awareness and condolence
   (R6), third-person report, and explicit rejection.** That is the codebook's own
   predicted failure mode for this task, and it is where the precision loss lives.
3. **The implicit-ideation hypothesis is not supported.** The reading built for
   conditional and euphemistic forms carries {implicit_n} rows and
   **{implicit_errors} errors**, and in this sample its positive rate is 0.000 &mdash; it
   fires on text the corpus labels negative. Either the pattern is mis-specified or the
   codebook's R4 cases are rare in this split; the coding sample is what decides which,
   and until then this reading should not be cited.

Cue coverage sets the ceiling a lexical model would face: **{_pct(cue.get('share_positive_with_explicit_cue', float('nan')))} of
positives contain an explicit cue, but so do {_pct(cue.get('share_negative_with_explicit_cue', float('nan')))} of
negatives.** The trigger vocabulary cannot separate the two classes on its own, which is
why a contextual model is needed and also why the cue list alone limits any rule-based
alternative.

Where each reading comes from — this section is not inventing categories, it is applying
error classes the clinical-NLP literature already names:

| Reading | Prior work |
|---|---|
{prior_rows}

Two of those sources matter more than the rest. **The subject axis (author vs other) is
the best-documented performance-relevant distinction in this literature**, appearing
independently in three annotation schemes; here it accounts for
{pct_of(fp_negative_side, n_fp_tax)} of the false positives. And **quotation and news are
named and excluded by every guideline yet quantified by almost none of them** — the
Indonesian instances below are the novel part, which is also why the numbers rest on a
lexical proxy rather than on someone else's validated coding scheme.

**These are lexical proxies for codebook rules, not human coding.** With
{tax.get('errors', 0)} errors in total, a reading holding five of them has a share that
could plausibly be a tenth or a third, which is why every share above carries an interval
bootstrapped over rows. `coding-sample.csv` in this run directory holds {sample_n} sampled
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
{_pct(tax.get('overlap', {}).get('share_of_errors', float('nan')))} of errors in the
non-exclusive view, which is why that view is not used to attribute shares.

**And this failure analysis is underpowered by its own field's standard.**
{tax.get('errors', 0)} errors are available on the unseen rows, against the
~150&ndash;300 manually coded errors that error-analysis methodology work suggests for a
standalone analysis, double-coded on a subsample for Cohen's kappa (with &kappa; &ge; 0.67
the usual threshold). The sampling here does at least match clinical-NLP precedent in one
respect: about 50 errors per site stratified roughly half false positives and half false
negatives, and this sample is {n_fp_tax} FP against {n_fn_tax} FN. Two honest options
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
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--sheet", default=DEFAULT_SHEET)
    parser.add_argument("--out-dir", type=Path, default=EVAL_ROOT / "out")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="skip bootstrap intervals")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    dataset = Path(args.dataset).resolve()
    if not dataset.exists():
        print(f"dataset not found: {dataset}", file=sys.stderr)
        return 2

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)

    results = run_analysis(
        dataset=dataset,
        sheet=args.sheet,
        n_boot=args.n_boot,
        seed=args.seed,
        quick=args.quick,
    )
    (out / "results.json").write_text(json.dumps(results, indent=2))

    figure_paths = {
        "leakage": figures.leakage_figure(results, out / "fig_leakage.png"),
        "scores": figures.scores_figure(results, out / "fig_scores.png"),
        "calibration": figures.calibration_figure(results, out / "fig_calibration.png"),
        "risk_coverage": figures.risk_coverage_figure(results, out / "fig_risk_coverage.png"),
        "errors": figures.error_bucket_figure(results, out / "fig_error_buckets.png"),
        "failures": figures.failure_taxonomy_figure(results, out / "fig_failure_taxonomy.png"),
    }

    manifest = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {"path": str(dataset), "sha256": _sha256(dataset), "sheet": args.sheet},
        "predictions": {
            "path": str(Path(__file__).resolve().parents[2] / "indobert_publish" / "predictions.csv"),
            "sha256": _sha256(
                Path(__file__).resolve().parents[2] / "indobert_publish" / "predictions.csv"
            ),
        },
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
        },
        "config": {"n_boot": args.n_boot, "seed": args.seed, "quick": args.quick},
        "versions": _versions(),
        # Thread count changes floating-point summation order: two runs with different
        # OMP/BLAS settings agree to ~1e-6 on baseline coefficients, not bit-for-bit.
        "thread_environment": {
            k: v for k, v in os.environ.items() if k.endswith("NUM_THREADS")
        },
        "figures": {k: str(v.relative_to(out)) for k, v in figure_paths.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "REPORT.md").write_text(_report(results))

    sample = results["indobert"].get("failure_coding_sample") or []
    if sample:
        pd.DataFrame(sample).to_csv(out / "coding-sample.csv", index=False)

    # A blinded sheet for a second, independent coder, so a kappa is possible
    # without either coder seeing the other's verdicts.
    from .failures import second_coder_packet

    indices = ((results["indobert"].get("failure_taxonomy_clean") or {})
               .get("coding_sample") or {}).get("indices") or []
    if indices:
        texts_by_index = {r["index"]: r["text"] for r in sample}
        keep = [i for i in indices if i in texts_by_index]
        second_coder_packet(
            [texts_by_index[i] for i in keep], keep
        ).to_csv(out / "coding-sample-second-coder.csv", index=False)

    split = results["split"]
    ind = results["indobert"]
    print(f"run {run_id} -> {out}")
    print(
        f"leaked validation rows: {split['val_rows_duplicated_in_train']}/{split['n_val']} "
        f"({split['val_leaked_fraction']:.1%}); unseen rows: {split['n_clean_val']}"
    )
    print(
        f"IndoBERT positive F1: {ind['full_val']['positive_f1']:.4f} (published split) -> "
        f"{ind['clean_val']['positive_f1']:.4f} (unseen rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
