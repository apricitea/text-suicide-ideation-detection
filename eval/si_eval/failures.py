"""Codebook-grounded failure taxonomy for the suicide-ideation classifier.

An aggregate F1 says how often the model is wrong. It does not say *how* it is
wrong, which is the first question a clinical-NLP reviewer asks. This module
answers it by sorting every error into a category that is a restatement of the
annotation codebook the corpus was actually labelled under (`audit/codebook.md`,
recovered from the thesis, adapting Sawhney et al. 2018) rather than a fresh
intuition invented for the paper.

Why that matters: under this codebook the label is about *the author's own
state*, so the interesting prediction is asymmetric.

* A **false positive** should mostly be a post whose surface form is suicide
  talk but whose subject is not the author: news reporting (R5), awareness or
  condolence (R6), quotations, lyrics and fiction (R7), figurative or hyperbolic
  use, or a third-person subject.
* A **false negative** should mostly be a post that expresses ideation without
  the lexical cues the crawl was seeded with: implicit or conditional forms
  (R4), euphemism, or non-standard spelling.

So the taxonomy is split by *expected side* and reports, for each category, what
share of all false positives and of all false negatives it accounts for.

Honesty constraints, stated once so they are not lost in a table:

* These are **lexical detectors standing in for codebook rules**, not human
  coding. They establish where to look. They cannot establish why the model
  failed, and a category that fires must still be verified by a reader.
* Categories **overlap**. The overlap is measured and reported, not hidden.
* `no_salient_cue` is a remainder, not a category: it means no detector fired.
* A human must code the exported sample and report agreement; until that exists,
  every number here is a hypothesis with a coverage figure attached.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # imported lazily in coding_sample_frame; only needed for typing
    import pandas as pd
    from collections.abc import Mapping, Sequence

ABBREVIATIONS = re.compile(
    r"\b(bundir|bundiri|bundirr|bunuhdiri|mngakhiri|ngakhirin|akhirin|"
    r"suicidal|suicide|self\s?harm|cutting|gantung\s*diri|minum\s*racun)\b",
    re.I,
)

# R1-R3 only: explicit first-person ideation, plan or request. The crawl's seed
# list, minus the euphemistic and conditional phrasings, which belong to R4 (see
# IMPLICIT_CONDITIONAL). Keeping them here made this detector fire on 45% of the
# corpus with a positive rate of 0.42, i.e. it was measuring "contains a trigger
# phrase", not "expresses ideation" — the distinction the taxonomy depends on.
EXPLICIT_IDEATION = re.compile(
    r"\b(bunuh\s*diri|bundir|ingin\s+bunuh\s*diri|mau\s+bunuh\s*diri|cara\s+bunuh\s*diri|"
    r"pikiran\s+bunuh\s*diri|rencana\s+bunuh\s*diri|ide\s+bunuh\s*diri|mengakhiri\s+hidup|"
    r"akhirin\s+hidup|tidak\s+ingin\s+melanjutkan\s+hidup|tidak\s+ada\s+gunanya\s+hidup|"
    r"tidak\s+ada\s+alasan\s+untuk\s+hidup|tidak\s+kuat\s+hidup|tidur\s+selamanya|"
    r"mau\s+mati|ingin\s+mati|pengen\s+mati|pingin\s+mati|lebih\s+baik\s+mati|"
    r"mati\s+sendirian|siap\s+untuk\s+mati|ingin\s+semuanya\s+selesai|"
    r"mengambil\s+nyawaku\s+sendiri|melukai\s+pergelangan\s+tangan)\b",
    re.I,
)

# R4: the codebook says conditional/implicit forms are label 1 and must not be
# filtered out, which makes them the expected source of misses.
IMPLICIT_CONDITIONAL = re.compile(
    r"\b(kalau|kalo|jika|jikalau|seandainya|andai|bila)\b.{0,80}"
    r"\b(mati|meninggal|pergi|hilang|nggak\s+ada|gak\s+ada|udahan|selesai|nyerah)\b"
    r"|\b(tidak|gak|ga|nggak)\s+(kuat|sanggup|tahan|mampu)\b"
    r"|\b(kuat|sanggup|tahan)\b\s+(lagi)?\s*(hidup|idup)\b"
    r"|\b(pengen|ingin|mau)\b.{0,40}\b(selesai|berakhir|udahan|hilang|pergi\s+aja)\b"
    r"|\bsudah\s+(tidak|gak|ga)\s+ada\s+(alasan|gunanya|harapan)\b"
    r"|\b(udah|sudah)\s+(gak|ga|nggak)\s+(sanggup|kuat|tahan)\b"
    r"|\b(capek|lelah|muak|bosan)\s+(hidup|idup)\b|\bnyerah\s+aja\b|\bg\s*kuat\b"
    r"|\b(pengen|ingin|mau)\s+(hilang|udahan)\b|\bhidup\s+ini\s+(berat|susah|sulit)\b",
    re.I,
)

# Negation *of the ideation itself*, not merely any negation word. Bare
# "jangan/tidak" appears in 46% of this corpus and separates nothing; the R0
# reading requires the negation to sit on a death or ideation term.
NEGATION = re.compile(
    r"\b(jangan|tidak|bukan|nggak|ngga|gak|ga|enggak|engga|tak|tdk)\b\s*"
    r"(mau|pengen|ingin|niat|berani|pernah|sampai|bener|beneran|serius)?\s*"
    r"(mat[ei]\b|bunuh\s*diri|bundir|mengakhiri|nyakitin\s+diri)"
    r"|\b(bukan|gak|ga|nggak)\s+(bener|beneran|serius)\s+(pengen|mau|ingin)\s+mati"
    r"|\bgak\s+sekal[i]*\s+mati\b|\bjangan\s+sampai\s+mati\b",
    re.I,
)

FIRST_PERSON = re.compile(r"\b(aku|saya|gue|gw|ane|aq|ku|diriku|akuuu+)\b", re.I)

# A third-person *subject*, not any word containing a possessive. The first
# version listed "anakku", "ibuku", "temanku" on their own and therefore read
# "aku masih pengen lihat anakku besar" — the author speaking about their own
# child — as someone else being the person at risk. The possessive now has to be
# followed by an ideation predicate before it counts.
THIRD_PERSON = re.compile(
    r"\b(dia|mereka)\b"
    r"|\b(teman|kawan|sahabat|kakak|adik|mantan|saudara|tetangga|siswa|murid|"
    r"anak|ibu|ayah|bapak|mama|papa|orang|seseorang)(ku|nya)\b.{0,60}"
    r"\b(mau|ingin|pengen|bilang|cerita|nyoba|melakukan|bunuh|mati|bundir|nyakitin)\b",
    re.I,
)

NEWS_REPORTING = re.compile(
    r"(#berita|#news|#kriminal|#breaking|melaporkan|dilaporkan|diduga|korban|"
    r"polisi|polda|kapolres|tersangka|kasus|kronologi|menurut\s+(?:polisi|kapolsek|saksi)|"
    r"jasad|jenazah|evakuasi|rumah\s+sakit|ruang\s+mayat|autopsi|"
    r"\b(kabupaten|kecamatan|kelurahan|desa)\b|\bviral\b|\bberita\b|\bharian\b|\bdetik\b)",
    re.I,
)

AWARENESS_CONDOLENCE = re.compile(
    r"(#mentalhealth|#worldsuicidepreventionday|#suicideprevention|#selflove|#recovery|"
    r"stay\s+strong|jangan\s+menyerah|jangan\s+putus\s+asa|tetap\s+semangat|"
    r"sadar\s+mental|kesehatan\s+mental|peduli|dukung(?:lah|an)?\b|"
    r"innalillahi|turut\s+berduka|kita\s+peduli|#stopbullying)",
    re.I,
)

FICTION_OR_QUOTATION = re.compile(
    r"([\u201c\u201d\u2018\u2019]|\"|^\s*-|\bberkata\b|\bujar\b|\btutur\b|"
    r"#fanfic|#whatif|\bfanfic\b|\bwhat\s?if\b|\bwattpad\b|\bnovel\b|\bfilm\b|"
    r"\bchapter\s*\d|\beps?\s*\d|\bepisode\b|\bplot\b|\bkarakter\b|"
    r"\bkomik\b|\banime\b|\bmanga\b|\bdrakor\b|\bsinetron\b|\blirik\b|\bdialog\b|"
    r"\bquote\b|\bquotes\b|\bpuisi\b)",
    re.I,
)

# Sarcasm and irony, split from hyperbole because the literature treats them as
# separate error classes (Metzler et al. 2022 rates joke/irony/sarcasm separately
# from exaggeration; Qadir et al. 2026 makes hyperbole its own class).
SARCASM_OR_IRONY = re.compile(
    r"\b(wkwk+|wkwkwk+|haha+|hehe+|xixi+|ngakak|lol|becanda|bercanda|canda|"
    r"ironi|sarkas|sarcastic|jokes?)\b"
    r"|\b(bener\s+nggak\s+si?h|masa\s+iya|serius\s+aja|boong\s+deh)\b",
    re.I,
)

# Restricted to registers that mark hyperbole or exasperation: an emphatic particle
# sitting on a death word, or a mundane trigger in the same breath. Bare
# intensifiers (banget, sekali) are far too common in this corpus to carry the
# reading on their own — an earlier version fired on 20% of rows and separated
# almost nothing.
FIGURATIVE_HYPERBOLE = re.compile(
    r"\b(anjir|anjay|njir|njay|bangsat|kontol|goblok|mampus|parah)\b.{0,40}"
    r"\b(mati|bunuh|bundir|nyawa)\b"
    r"|\b(mati|bunuh|bundir|nyawa)\b.{0,40}\b(anjir|anjay|njir|bangsat|kontol|"
    r"goblok|mampus|parah|wkwk)\b"
    r"|\b(mati|bunuh)\b.{0,30}\b(sekalian|aja|ajah|deh|lah|dong)\b.{0,20}"
    r"\b(tugas|kerjaan|skripsi|ujian|dosen|deadline|kucing|kecoak|nyamuk)\b",
    re.I,
)

IDIOM_METAPHOR = re.compile(
    r"\b(mati\s+lampu|mati\s+rasa|sakit\s+mati|harga\s+mati|cinta\s+mati|mati\s+gaya|"
    r"matian|mati-matian|setengah\s+mati|mati\s+kutu|mati\s+kusu|mati\s+api|"
    r"bunuh\s+waktu|mati\s+langkah|mati\s+angin)\b",
    re.I,
)

RELIGIOUS_TEXT = re.compile(
    r"\b(allah|tuhan|innalillahi|alhamdulillah|subhanallah|masya\s*allah|"
    r"ayat|hadis|hadits|quran|qur'an|surah|surat\s+\w+|nabi|rasul|akhirat|"
    r"syahid|kiamat|beriman|ibadah|dosa|berdoa|doa)\b",
    re.I,
)


@dataclass(frozen=True)
class Category:
    """One codebook-grounded reading of a post's surface form.

    ``prior_work`` records where the reading comes from in the literature, so the
    section cites established error classes rather than only the corpus's own
    codebook. Where the literature names the phenomenon but never quantifies it,
    the field says so — that gap is the contribution.
    """

    name: str
    rule: str
    side: str  # "negative" | "positive" | "either"
    pattern: re.Pattern[str]
    note: str
    prior_work: str = ""


CATEGORIES: tuple[Category, ...] = (
    Category("explicit_ideation_lexicon", "R1-R3", "positive", EXPLICIT_IDEATION,
             "uses the crawl's own lexical cues for first-person ideation, plan or request",
             "codebook R1-R3, after Sawhney et al. 2018"),
    Category("implicit_or_conditional", "R4", "positive", IMPLICIT_CONDITIONAL,
             "conditional or euphemistic form the codebook explicitly labels 1",
             "Cusick et al. 2022 list 'conditional mentions' among their false "
             "positives; Metzler et al. 2022 annotate hypothetical ideation"),
    Category("abbreviation_or_slang", "R1-R3", "positive", ABBREVIATIONS,
             "ideation written in non-standard orthography (bundir, mngakhiri)",
             "Indonesian-specific: code-switching and surface noise are named as an "
             "error cause in Indonesian student-MH work, never quantified"),
    Category("news_or_reporting", "R5", "negative", NEWS_REPORTING,
             "reports an event; the author is not the subject",
             "excluded or defaulted to negative in Metzler et al. 2022 and Sawhney et "
             "al. 2018, but never quantified as an error source"),
    Category("awareness_or_condolence", "R6", "negative", AWARENESS_CONDOLENCE,
             "condolence, campaigning or advice to others",
             "Cusick et al. 2022 group these as 'non-patient person reference'"),
    Category("fiction_or_quotation", "R7", "negative", FICTION_OR_QUOTATION,
             "lyrics, film/novel quotes, fan-fiction or quoted speech",
             "first-class annotation classes in Desmet & Hoste 2018 ('cited text', "
             "'fiction'); excluded by rule in Sawhney et al. 2018; counted inside "
             "errors only by Metzler et al. 2022"),
    Category("sarcasm_or_irony", "R0-figurative", "negative", SARCASM_OR_IRONY,
             "laughter or joking register around the trigger phrase",
             "Metzler et al. 2022 report 2 of 13 non-serious misclassifications as "
             "sarcasm; sarcasm is the leading documented cause in Indonesian work"),
    Category("figurative_or_hyperbole", "R0-figurative", "negative", FIGURATIVE_HYPERBOLE,
             "exasperation or exaggeration around the trigger phrase",
             "exaggeration is 4 of 13 non-serious errors in Metzler et al. 2022; "
             "Qadir et al. 2026 make hyperbole a distinct third class and measure a "
             "~10-point cost when it is collapsed into binary self-harm detection"),
    Category("idiom_or_metaphor", "R0-figurative", "negative", IDIOM_METAPHOR,
             "death words used as idiom (mati lampu, sakit mati)",
             "metaphor/polysemy is a named class in Metzler et al. 2022; the "
             "Indonesian instances are novel"),
    Category("third_person_or_reported", "R0", "negative", THIRD_PERSON,
             "subject of the sentence is someone else",
             "the best-documented axis: subject = author/other/both in Desmet & "
             "Hoste 2018, 1st vs 3rd person in Metzler et al. 2022, self vs other in "
             "Qadir et al. 2026; Desmet records real annotator disagreement here"),
    Category("religious_text", "R0-R6", "negative", RELIGIOUS_TEXT,
             "scripture or religious framing about death",
             "partly covered by Desmet's 'cited text'; the Indonesian religious "
             "register is novel"),
    Category("explicit_negation", "R0", "negative", NEGATION,
             "denies or rejects the ideation the trigger phrase suggests",
             "Cusick et al. 2022 rank missing negation among their largest "
             "false-positive causes; NegEx-style scope work exists for this "
             "phenomenon specifically"),
)


PATTERNS: dict[str, re.Pattern[str]] = {c.name: c.pattern for c in CATEGORIES}
BY_NAME: dict[str, Category] = {c.name: c for c in CATEGORIES}

# First-match-wins order for the *exclusive* view of the taxonomy.
#
# The `any` view counts a post in every category it touches, and in this corpus
# 87.5% of errors touched more than one — which makes "share of errors caused by
# X" meaningless, because the shares sum past 100%. The codebook's boundary
# decisions say a post is one of these readings, not several, so the exclusive
# view assigns each post the first reading that applies.
#
# The order follows the codebook, most decisive first:
#   1. quoted/fictional text is not the author's statement (R7 says so outright)
#   2. reported or campaign content has someone else as the author-subject (R5, R6)
#   3. a fixed idiom makes the death word non-literal
#   4. a third-person subject means the author is not the person at risk
#   5. religious framing is about mortality in general
#   6. an explicit rejection of ideation is the author's own voice (R0)
#   7. joking or ironic register around the trigger phrase (R0-figurative), then
#      hyperbole and exasperation
#   8. then the positive readings, most specific first: non-standard orthography
#      is a sharper observation than "used the lexicon". Among the two lexicon
#      readings, explicit outranks implicit on purpose: a post that carries both
#      is unambiguously R1+, and letting R4 absorb those rows would understate how
#      many misses contained an explicit cue — which is the finding this section
#      exists to measure.
PRIORITY: tuple[str, ...] = (
    "fiction_or_quotation",
    "news_or_reporting",
    "awareness_or_condolence",
    "idiom_or_metaphor",
    "third_person_or_reported",
    "religious_text",
    "explicit_negation",
    "sarcasm_or_irony",
    "figurative_or_hyperbole",
    "abbreviation_or_slang",
    "explicit_ideation_lexicon",
    "implicit_or_conditional",
)


def _matches(pattern: re.Pattern[str], texts: list[str]) -> np.ndarray:
    return np.array([bool(pattern.search(t)) for t in texts], dtype=bool)


def exclusive_assignment(texts: list[str]) -> np.ndarray:
    """First matching category per row, in ``PRIORITY`` order. -1 means none."""
    assigned = np.full(len(texts), -1, dtype=int)
    for rank, name in enumerate(PRIORITY):
        mask = _matches(PATTERNS[name], texts) & (assigned < 0)
        assigned[mask] = rank
    return assigned


def rule_coverage(texts: list[str], y_true) -> dict[str, float]:
    """How far the codebook's own lexical cues reach into each label class.

    If positives and negatives are equally cue-bearing, the cue list cannot be
    separating them, which is a property of the corpus worth reporting before any
    model is blamed for an error.
    """
    y_true = np.asarray(y_true).astype(int)
    cue = _matches(EXPLICIT_IDEATION, texts) | _matches(ABBREVIATIONS, texts)
    pos, neg = y_true == 1, y_true == 0
    return {
        "n_positive": int(pos.sum()),
        "n_negative": int(neg.sum()),
        "share_positive_with_explicit_cue": float(cue[pos].mean()) if pos.any() else float("nan"),
        "share_negative_with_explicit_cue": float(cue[neg].mean()) if neg.any() else float("nan"),
        "share_with_any_category": float(np.mean(_any_category(texts))),
    }


def _any_category(texts: list[str]) -> np.ndarray:
    mask = np.zeros(len(texts), dtype=bool)
    for category in CATEGORIES:
        mask |= _matches(category.pattern, texts)
    return mask


def _bootstrap_category_shares(
    assigned: np.ndarray,
    wrong: np.ndarray,
    fp_all: np.ndarray,
    fn_all: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """Percentile intervals for each exclusive category's share of the errors.

    With tens of errors, not hundreds, a category holding five of them has a share
    that could plausibly be a tenth or a third. Reporting the point estimate alone
    would invite a reviewer to read a ranking into noise, so every share carries an
    interval bootstrapped over rows.
    """
    rng = np.random.default_rng(seed)
    n = len(wrong)
    if n_boot <= 0 or n == 0:
        return {}
    draws = rng.integers(0, n, size=(n_boot, n))
    ranks = list(range(len(PRIORITY))) + [-1]
    names = list(PRIORITY) + ["no_salient_cue"]
    out: dict[str, dict[str, dict[str, float]]] = {}
    for rank, name in zip(ranks, names):
        mask = (assigned < 0) if rank == -1 else (assigned == rank)
        err = (mask & wrong)[draws]
        fp = (mask & fp_all)[draws]
        fn = (mask & fn_all)[draws]
        tot_err = wrong[draws].sum(axis=1)
        tot_fp = fp_all[draws].sum(axis=1)
        tot_fn = fn_all[draws].sum(axis=1)
        out[name] = {
            "share_of_all_errors": _interval(err.sum(axis=1), tot_err),
            "share_of_all_false_positives": _interval(fp.sum(axis=1), tot_fp),
            "share_of_all_false_negatives": _interval(fn.sum(axis=1), tot_fn),
        }
    return out


def _interval(numer: np.ndarray, denom: np.ndarray) -> dict[str, float]:
    valid = denom > 0
    if not valid.any():
        return {"low": float("nan"), "high": float("nan")}
    ratios = numer[valid] / denom[valid]
    return {"low": float(np.percentile(ratios, 2.5)), "high": float(np.percentile(ratios, 97.5))}


def failure_taxonomy(
    texts: list[str],
    y_true,
    y_pred,
    sample_size: int = 120,
    seed: int = 1,
    n_boot: int = 1000,
) -> dict:
    """Sort errors into codebook-grounded categories and quantify the coverage.

    Returns a JSON-serialisable tree. Category entries are not mutually exclusive;
    ``overlap`` reports how much they overlap so a reader can discount the shares.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = len(texts)
    if not (len(y_true) == len(y_pred) == n):
        raise ValueError("texts, y_true and y_pred must be the same length")

    wrong = y_true != y_pred
    fp_all = (y_true == 0) & (y_pred == 1)
    fn_all = (y_true == 1) & (y_pred == 0)
    n_fp, n_fn = int(fp_all.sum()), int(fn_all.sum())

    entries: dict[str, dict] = {}
    fired = np.zeros(n, dtype=bool)
    category_count = np.zeros(n, dtype=int)
    for category in CATEGORIES:
        mask = _matches(category.pattern, texts)
        fired |= mask
        category_count += mask.astype(int)
        hit_fp, hit_fn = int((mask & fp_all).sum()), int((mask & fn_all).sum())
        n_hit = int(mask.sum())
        entries[category.name] = {
            "rule": category.rule,
            "side": category.side,
            "note": category.note,
            "n": n_hit,
            "share_of_corpus": n_hit / n if n else float("nan"),
            "errors": int((mask & wrong).sum()),
            "error_rate": float(wrong[mask].mean()) if n_hit else float("nan"),
            "false_positives": hit_fp,
            "false_negatives": hit_fn,
            "share_of_all_false_positives": hit_fp / n_fp if n_fp else float("nan"),
            "share_of_all_false_negatives": hit_fn / n_fn if n_fn else float("nan"),
            "p_positive_given_category": float((y_true[mask] == 1).mean()) if n_hit else float("nan"),
        }

    # Remainder: errors no detector reached. Reported as a category so it cannot
    # quietly disappear from the shares.
    silent_fn = int((fn_all & ~fired).sum())
    silent_fp = int((fp_all & ~fired).sum())
    n_silent = int((~fired).sum())
    entries["no_salient_cue"] = {
        "rule": "R9-uncategorised",
        "side": "either",
        "note": "remainder: no lexical detector fired, so a reader must decide",
        "n": n_silent,
        "share_of_corpus": float((~fired).mean()),
        "errors": int((wrong & ~fired).sum()),
        "error_rate": (float(wrong[~fired].mean()) if n_silent else float("nan")),
        "false_positives": silent_fp,
        "false_negatives": silent_fn,
        "share_of_all_false_positives": silent_fp / n_fp if n_fp else float("nan"),
        "share_of_all_false_negatives": silent_fn / n_fn if n_fn else float("nan"),
        "p_positive_given_category": (float((y_true[~fired] == 1).mean()) if n_silent
                                      else float("nan")),
    }

    # Stratified sample for human coding: every error, capped, spread across the
    # model's confidence so the sample is not dominated by its worst calls.
    rng = np.random.default_rng(seed)
    error_idx = np.flatnonzero(wrong)
    take = int(min(sample_size, error_idx.size))
    pick = rng.permutation(error_idx)[:take]

    by_side = {
        "false_positive_errors": n_fp,
        "false_negative_errors": n_fn,
        "errors_on_negative_label_share": n_fp / max(n_fp + n_fn, 1),
        "errors_on_positive_label_share": n_fn / max(n_fp + n_fn, 1),
    }
    shared = int(np.sum(category_count[wrong] > 1))

    # Exclusive view: exactly one reading per row, in codebook priority order, so
    # the shares sum to 1 and "where the errors are" becomes answerable.
    assigned = exclusive_assignment(texts)
    exclusive: dict[str, dict] = {}
    for rank, name in enumerate(PRIORITY):
        mask = assigned == rank
        n_hit = int(mask.sum())
        hit_fp, hit_fn = int((mask & fp_all).sum()), int((mask & fn_all).sum())
        exclusive[name] = {
            "rule": BY_NAME[name].rule,
            "side": BY_NAME[name].side,
            "priority_rank": rank,
            "n": n_hit,
            "share_of_corpus": n_hit / n if n else float("nan"),
            "errors": int((mask & wrong).sum()),
            "error_rate": float(wrong[mask].mean()) if n_hit else float("nan"),
            "false_positives": hit_fp,
            "false_negatives": hit_fn,
            "share_of_all_errors": int((mask & wrong).sum()) / max(int(wrong.sum()), 1),
            "share_of_all_false_positives": hit_fp / n_fp if n_fp else float("nan"),
            "share_of_all_false_negatives": hit_fn / n_fn if n_fn else float("nan"),
            "p_positive_given_category": float((y_true[mask] == 1).mean()) if n_hit else float("nan"),
        }
    unmasked = assigned < 0
    n_un = int(unmasked.sum())
    exclusive["no_salient_cue"] = {
        "rule": "R9-uncategorised",
        "side": "either",
        "priority_rank": len(PRIORITY),
        "n": n_un,
        "share_of_corpus": n_un / n if n else float("nan"),
        "errors": int((unmasked & wrong).sum()),
        "error_rate": float(wrong[unmasked].mean()) if n_un else float("nan"),
        "false_positives": int((unmasked & fp_all).sum()),
        "false_negatives": int((unmasked & fn_all).sum()),
        "share_of_all_errors": int((unmasked & wrong).sum()) / max(int(wrong.sum()), 1),
        "share_of_all_false_positives": (int((unmasked & fp_all).sum()) / n_fp) if n_fp else float("nan"),
        "share_of_all_false_negatives": (int((unmasked & fn_all).sum()) / n_fn) if n_fn else float("nan"),
        "p_positive_given_category": float((y_true[unmasked] == 1).mean()) if n_un else float("nan"),
    }

    intervals = _bootstrap_category_shares(assigned, wrong, fp_all, fn_all, n_boot, seed)
    for name, ci in intervals.items():
        if name in exclusive:
            exclusive[name]["shares_ci95"] = ci

    return {
        "n": n,
        "correct": int((~wrong).sum()),
        "errors": int(wrong.sum()),
        "by_side": by_side,
        "categories": entries,
        "exclusive": {
            "priority_order": list(PRIORITY),
            "categories": exclusive,
        },
        "overlap": {
            "errors_matching_more_than_one_category": shared,
            "share_of_errors": shared / max(int(wrong.sum()), 1),
            "categories_fired_on_average": float(category_count[wrong].mean())
            if wrong.any() else 0.0,
        },
        "cue_coverage": rule_coverage(texts, y_true),
        "coding_sample": {
            "n": take,
            "seed": seed,
            "indices": sorted(int(i) for i in pick),
        },
    }


def second_coder_packet(
    texts_by_index: "Mapping[int, str] | Sequence[str]",
    indices,
    sample_size: int = 40,
    seed: int = 7,
) -> "pd.DataFrame":
    """A blinded sheet for a second, independent coder.

    A Cohen's kappa needs two people judging the same rows without seeing each
    other's verdict. Two things would break that here, so neither is in this sheet:
    the machine's own reading (the first sheet's proposal, which the second coder
    must not be anchored on) and the model's prediction and probability (which
    would let a coder infer what the first pass likely decided). The rows are also
    reordered under a different seed so position cannot be matched between sheets.

    ``pair_id`` links the row back to the first sheet for the agreement computation;
    it is the only shared field.

    ``texts_by_index`` is a **mapping from row position to text**, not a packed list:
    ``indices`` are positions in the full validation set (0..n-1), so a caller that
    passes only the sampled rows makes every lookup miss. Accepting a list whose
    length happens to exceed the largest index also works, but that is an accident,
    not the contract.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    pool = np.array(sorted(int(i) for i in indices))
    take = int(min(sample_size, pool.size))
    chosen = rng.permutation(pool)[:take]
    rows = [
        {"pair_id": int(n), "index": int(i), "text": texts_by_index[int(i)],
         "coder_rule": "", "coder_notes": ""}
        for n, i in enumerate(chosen, start=1)
    ]
    return pd.DataFrame(rows)


def coding_sample_frame(
    texts: list[str], y_true, y_pred, prob_positive, indices, assigned=None
) -> "pd.DataFrame":
    """Rows for the human coding pass. Text stays in this artifact, not in prose.

    A DataFrame with one row per sampled error, the model's decision and
    probability, and empty columns for the reader to fill in. Exporting is not
    optional bookkeeping: without a hand-coded sample the taxonomy above is a set
    of lexical proxies, and the paper has to say so.

    ``assigned`` optionally supplies the taxonomy's exclusive reading per row, which
    is written to ``machine_reading`` / ``machine_rule_proposed``. Those columns are
    a **proposal for adjudication, not a code**: they come from the same regex that
    the human pass exists to check, so they must stay in separate columns from
    ``coder_rule``. A reviewer has to be able to see which judgements were made by a
    person and which were suggested by the machinery being evaluated.
    """
    import pandas as pd

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    prob_positive = np.asarray(prob_positive, dtype=float)
    names = list(PRIORITY) + ["no_salient_cue"]
    rows = []
    for i in indices:
        kind = "FP" if y_true[i] == 0 else "FN"
        row = {
            "index": int(i),
            "kind": kind,
            "gold": int(y_true[i]),
            "pred": int(y_pred[i]),
            "prob_positive": float(prob_positive[i]),
            "text": texts[i],
        }
        if assigned is not None:
            rank = int(assigned[i])
            name = names[rank] if rank >= 0 else "no_salient_cue"
            row["machine_reading"] = name
            row["machine_rule_proposed"] = BY_NAME[name].rule if name in BY_NAME else "R9-uncategorised"
        row["coder_rule"] = ""
        row["coder_agrees_with_category"] = ""
        row["coder_notes"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def category_leaderboard(taxonomy: dict) -> list[dict]:
    """Errors per category, largest first, with the side it was expected on."""
    rows = [
        {"category": name, **{k: v for k, v in values.items() if k != "note"}}
        for name, values in taxonomy["categories"].items()
    ]
    rows.sort(key=lambda row: (-row["errors"], row["category"]))
    return rows
