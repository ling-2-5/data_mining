# -*- coding: utf-8 -*-
"""
Created on Wed Nov 27 10:15:28 2026

@author: Neal

Use the Loughran-McDonald (LM) dictionary and custom rules/weights to analyze
the sentiment of financial news titles:
    1) Load "./data/Q1-Loughran-McDonald_MasterDictionary_1993-2025.csv" and
       extract active word lists by category (positive year = year added;
       negative year = year removed).
    2) Complete and improve `analyze_sentiment()` using LM word lists (starting
       from positive/negative words, and optionally incorporating uncertainty,
       litigious, constraining, strong_modal, weak_modal, or negation rules).
    3) Fine-tune your rules/weights/thresholds and edge-case handling based on
       accuracy on labelled samples in "./data/Q1-training_news.xlsx".
    4) Once performance on the training set is satisfactory (e.g., accuracy > 0.6),
       apply `analyze_sentiment()` to `news_title` in "./data/Q1-test_news.xlsx"
       and store the predicted score in column `pred_sentiment`.
    5) Save results to "./Q1-test_news_with_predictions.xlsx" with columns:
       ('news_id', 'news_title', 'pred_sentiment').

Notes:
    1) Refer to the lecture notes on LM dictionary sentiment analysis (including
       negation handling and multi-category scoring).
    2) Ensure `analyze_sentiment()` returns an integer in {1, -1}.
    3) Do not import additional packages or external datasets beyond the provided
       files in "./data".
"""

import os
import argparse
import re
import pandas as pd
from sklearn.metrics import accuracy_score


def load_lm_dictionary(csv_path, as_of_year=2025):
    """
    Load active Loughran-McDonald word sets by category as of `as_of_year`.
    A positive year indicates when a word was added; a negative year indicates
    when it was removed.
    """
    df = pd.read_csv(csv_path)
    df["Word"] = df["Word"].astype(str).str.strip().str.lower()

    cols = [
        "Positive",
        "Negative",
        "Uncertainty",
        "Litigious",
        "Strong_Modal",
        "Weak_Modal",
        "Constraining",
    ]
    lm_dict = {}
    for col in cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0)
            added = set(df.loc[(vals > 0) & (vals <= as_of_year), "Word"])
            removed = set(df.loc[(vals < 0) & (vals.abs() <= as_of_year), "Word"])
            lm_dict[col.lower()] = added - removed
        else:
            lm_dict[col.lower()] = set()
    return lm_dict


# Negation rules calibrated only on the supplied 500 labelled headlines.
NEGATION_WORDS = {
    "not", "no", "never", "without", "neither", "nor", "cannot",
    "hardly", "barely", "scarcely",
}
NEGATION_WINDOW = 4
CLAUSE_BOUNDARIES = {"but", "however", "yet", "although", "though"}


def analyze_sentiment(lm_dict, text, *, use_negation=True,
                      negation_window=NEGATION_WINDOW, zero_is_positive=True):
    """Return integer 1 or -1 using LM positive/negative words.

    With use_negation=False, use the case-corrected count baseline.
    Otherwise look back up to four words within the current clause:
    negated positive = -1; negated negative = +0.5. An even number of
    negators cancels. Default zero-score headlines to positive: 221 of the
    309 zero-score training headlines are labelled positive. Set
    zero_is_positive=False to reproduce the previous negation baseline.
    use_negation=False reproduces the original lowercase count baseline,
    including its negative tie rule, regardless of zero_is_positive.
    """
    # TODO: ++insert/modify your code below++ to compute and improve `score`
    # for `text` based on `lm_dict`

    text = str(text).lower()
    if not use_negation:
        tokens = re.findall(r"[a-z]+", text)
        score = sum((tok in lm_dict["positive"]) -
                    (tok in lm_dict["negative"]) for tok in tokens)
        return 1 if score > 0 else -1

    # Keep contractions as one negator, including straight/curly apostrophes.
    text = re.sub(r"\b[a-z]+n['’]t\b", "not", text)
    tokens = re.findall(r"[a-z]+(?:['’][a-z]+)?|[.,;:!?()—–]", text)
    context = []
    score = 0.0
    for index, token in enumerate(tokens):
        if token in ".,;:!?()—–" or token in CLAUSE_BOUNDARIES:
            context.clear()
            continue

        contribution = (token in lm_dict["positive"]) - (token in lm_dict["negative"])
        negator_count = sum(word in NEGATION_WORDS
                            for word in context[-negation_window:])
        if contribution and negator_count % 2:
            contribution = -1.0 if contribution > 0 else 0.5
        score += contribution

        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        # These expressions do not reverse the following sentiment.
        exception = (
            token == "not" and following in {"only", "just", "merely"}
        ) or (
            token in {"no", "without"} and following in {"doubt", "doubts", "question"}
        )
        # An exception still occupies one position in the lookback window.
        context.append("_" if exception else token)

    return 1 if score > 0 or (zero_is_positive and score == 0) else -1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LM headline sentiment analysis")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Compare training accuracy without writing test predictions")
    args = parser.parse_args()
    # Load Loughran-McDonald Master Dictionary
    lm_file = os.path.join("./data", "Q1-Loughran-McDonald_MasterDictionary_1993-2025.csv")
    lm_dict = load_lm_dictionary(lm_file, as_of_year=2025)

    # %% Evaluate and improve performance on training data
    benchmark_file = os.path.join("./data", "Q1-training_news.xlsx")
    df_benchmark = pd.read_excel(benchmark_file)
    print(f"\n======== Processing {benchmark_file} ========")

    true_sentiments = df_benchmark["news_sentiment"].tolist()
    raw_predictions = []
    baseline_predictions = []
    negation_predictions = []
    pred_sentiments = []
    for row in df_benchmark.itertuples(index=False):
        # Reproduce the original template, including its case mismatch.
        tokens = re.findall(r"[A-Za-z]+", str(row.news_title))
        raw_score = sum((tok in lm_dict["positive"]) -
                        (tok in lm_dict["negative"]) for tok in tokens)
        raw_predictions.append(1 if raw_score > 0 else -1)
        baseline_predictions.append(analyze_sentiment(
            lm_dict, row.news_title, use_negation=False))
        negation_predictions.append(analyze_sentiment(
            lm_dict, row.news_title, zero_is_positive=False))
        pred_sentiments.append(analyze_sentiment(lm_dict, row.news_title))

    for name, predictions in [
        ("Original template", raw_predictions),
        ("Lowercase baseline", baseline_predictions),
        ("Lowercase + negation (negative ties)", negation_predictions),
        ("Lowercase + negation (positive ties)", pred_sentiments),
    ]:
        correct = sum(y == p for y, p in zip(true_sentiments, predictions))
        print(f"{name}: {correct}/{len(true_sentiments)} "
              f"({accuracy_score(true_sentiments, predictions):.2%})")

    fixed = sum(a != y and b == y for a, b, y in zip(
        negation_predictions, pred_sentiments, true_sentiments))
    regressed = sum(a == y and b != y for a, b, y in zip(
        negation_predictions, pred_sentiments, true_sentiments))
    print(f"\nPositive ties vs. negative ties: fixed={fixed}, regressed={regressed}")
    print("First 10 changed headlines (full comparison in reports):")
    shown = 0
    for row, before, after in zip(df_benchmark.itertuples(index=False),
                                  negation_predictions, pred_sentiments):
        if before != after:
            outcome = "FIXED" if after == row.news_sentiment else "REGRESSED"
            print(f"{outcome} news_id={row.news_id}: {before} -> {after}; "
                  f"label={row.news_sentiment}; {row.news_title}")
            shown += 1
            if shown == 10:
                break

    if args.evaluate_only:
        raise SystemExit(0)

    # %% Predict sentiment for test news and save results for submission
    test_file = os.path.join("./data", "Q1-test_news.xlsx")
    df_test = pd.read_excel(test_file)
    print(f"\n======== Processing {test_file} ========")

    results = []
    for count, row in enumerate(df_test.itertuples(index=False), start=1):
        #print(f"Process {count} rows with {row.news_title}")
        score = analyze_sentiment(lm_dict, row.news_title)
        results.append((row.news_id, row.news_title, score))

    df_results = pd.DataFrame(
        results,
        columns=["news_id", "news_title", "pred_sentiment"],
    )
    out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Q1-test_news_with_predictions.xlsx")
    df_results.to_excel(out_file, index=False)
    print(f"\nSaved {len(results)} results to {out_file}")
