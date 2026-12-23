"""Training-only, sequential LM category experiments (no test data read).

Place in the assignment's reports directory and run with Python 3.13+.
Each category is hypothetical negative evidence, not a claim that every
category word is negative. Try weights 0 to 2, retaining strict improvements
only. Residual scoring avoids counting existing positive/negative words
again; additive scoring permits overlapping category membership.
All choices are calibrated on the same 500 rows, not held-out accuracy.
This historical experiment deliberately uses the old negative zero-score rule.
"""

import argparse
import importlib.util
from pathlib import Path
import re

import pandas as pd


CATEGORIES = ("uncertainty", "litigious", "constraining")
MODES = ("residual", "additive")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def extract_features(module, lm_dict, title):
    """Keep the production baseline's tokenizer and negation rules intact."""
    text = re.sub(r"\b[a-z]+n['’]t\b", "not", str(title).lower())
    tokens = re.findall(r"[a-z]+(?:['’][a-z]+)?|[.,;:!?()—–]", text)
    context = []
    base = 0.0
    extras = {(cat, mode): 0.0 for cat in CATEGORIES for mode in MODES}
    for index, token in enumerate(tokens):
        if token in ".,;:!?()—–" or token in module.CLAUSE_BOUNDARIES:
            context.clear()
            continue
        negated = sum(word in module.NEGATION_WORDS
                      for word in context[-module.NEGATION_WINDOW:]) % 2
        contribution = (token in lm_dict["positive"]) - (token in lm_dict["negative"])
        if contribution and negated:
            contribution = -1.0 if contribution > 0 else 0.5
        base += contribution
        for category in CATEGORIES:
            if token in lm_dict[category]:
                penalty = 0.5 if negated else -1.0
                extras[category, "additive"] += penalty
                if token not in lm_dict["positive"] and token not in lm_dict["negative"]:
                    extras[category, "residual"] += penalty
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        exception = (
            token == "not" and following in {"only", "just", "merely"}
        ) or (
            token in {"no", "without"} and following in {"doubt", "doubts", "question"}
        )
        context.append("_" if exception else token)
    return base, extras


def predict(features, configuration):
    return [1 if base + sum(weight * extras[key]
                           for key, weight in configuration.items()) > 0 else -1
            for base, extras in features]


def sequential_comparison(features, labels, news):
    retained = {}
    candidates, stages, changes = [], [], []
    for category in CATEGORIES:
        before = predict(features, retained)
        before_correct = sum(p == y for p, y in zip(before, labels))
        options = []
        for mode in MODES:
            for weight in WEIGHTS:
                trial = {**retained, (category, mode): weight}
                predictions = predict(features, trial)
                correct = sum(p == y for p, y in zip(predictions, labels))
                fixed = sum(a != y and b == y for a, b, y in zip(before, predictions, labels))
                regressed = sum(a == y and b != y for a, b, y in zip(before, predictions, labels))
                assert correct - before_correct == fixed - regressed
                candidates.append({
                    "category": category, "mode": mode, "weight": weight,
                    "baseline_correct": before_correct, "correct": correct,
                    "total": len(labels), "accuracy": correct / len(labels),
                    "changed": fixed + regressed, "fixed": fixed, "regressed": regressed,
                })
                if weight > 0:
                    options.append((correct, -weight, mode == "residual", mode, weight))
                for row, a, b in zip(news, before, predictions):
                    if a != b:
                        changes.append({
                            "category": category, "mode": mode, "weight": weight,
                            "news_id": row.news_id, "news_title": row.news_title,
                            "news_sentiment": row.news_sentiment,
                            "before_pred": a, "trial_pred": b,
                            "outcome": "fixed" if b == row.news_sentiment else "regressed",
                        })
        # Ties prefer the smaller weight, then residual scoring.
        best = max(options)
        correct, _, _, mode, weight = best
        keep = correct > before_correct
        if keep:
            retained[category, mode] = weight
        stages.append({
            "category": category, "baseline_correct": before_correct,
            "best_nonzero_mode": mode, "best_nonzero_weight": weight,
            "best_nonzero_correct": correct, "best_nonzero_accuracy": correct / len(labels),
            "decision": "keep" if keep else "remove",
            "retained_weight": weight if keep else 0.0,
            "correct_after": correct if keep else before_correct,
            "accuracy_after": (correct if keep else before_correct) / len(labels),
        })
    return retained, candidates, stages, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source", type=Path, help="Optional staged Q1 source for verification")
    args = parser.parse_args()
    source = args.source or args.assignment_dir / "Q1-lexicon_sentiment.py"
    spec = importlib.util.spec_from_file_location("q1", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lm_dict = module.load_lm_dictionary(
        args.assignment_dir / "data" / "Q1-Loughran-McDonald_MasterDictionary_1993-2025.csv")
    news = pd.read_excel(args.assignment_dir / "data" / "Q1-training_news.xlsx")
    assert len(news) == 500 and news.news_id.is_unique
    assert set(news.news_sentiment) == {-1, 1} and news.news_title.notna().all()
    features = [extract_features(module, lm_dict, t) for t in news.news_title]
    assert predict(features, {}) == [module.analyze_sentiment(lm_dict, t, zero_is_positive=False) for t in news.news_title]
    retained, candidates, stages, changes = sequential_comparison(
        features, news.news_sentiment.tolist(), list(news.itertuples(index=False)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("Q1-category_weight_comparison.csv", candidates),
                       ("Q1-category_step_summary.csv", stages),
                       ("Q1-category_changed_predictions.csv", changes)):
        pd.DataFrame(rows).to_csv(args.output_dir / name, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(stages).to_string(index=False))
    print("Retained category weights:", retained)
    print("Accuracy is training accuracy; test data was not read or written.")


if __name__ == "__main__":
    main()
