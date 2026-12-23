"""Audit Q1 errors and jointly tune bounded LM rules, using training data only.

Run from reports/; no test data is accessed. Cross-validation selects weights
using each fold's training labels only. Because earlier work inspected all 500
labels, these results are exploratory rather than an untouched evaluation.
"""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

CATEGORIES = ("uncertainty", "litigious", "constraining")
STRONG = (1.0, 1.25, 1.5, 2.0)
WEAK = (1.0, 0.75, 0.5, 0.25)
EXTRA = (0.0, 0.25, 0.5, 1.0)
THRESHOLDS = (("gt", 0.0), ("ge", 0.0), ("ge", -0.5),
              ("ge", 0.25), ("ge", 0.5), ("ge", 1.0))


def features(q, lm, title):
    text = re.sub(r"\b[a-z]+n['’]t\b", "not", str(title).lower())
    tokens = re.findall(r"[a-z]+(?:['’][a-z]+)?|[.,;:!?()—–]", text)
    context, entries, hits = [], [], {"positive": [], "negative": []}
    extras = np.zeros((2, 3))
    for i, token in enumerate(tokens):
        if token in ".,;:!?()—–" or token in q.CLAUSE_BOUNDARIES:
            context.clear()
            continue
        negated = sum(t in q.NEGATION_WORDS for t in context[-4:]) % 2
        value = (token in lm["positive"]) - (token in lm["negative"])
        for cat in hits:
            if token in lm[cat]:
                hits[cat].append(token)
        if value and negated:
            value = -1.0 if value > 0 else 0.5
        scope = context[-4:] + [token]
        strong = any(t in lm["strong_modal"] and t not in q.NEGATION_WORDS for t in scope)
        weak = any(t in lm["weak_modal"] for t in scope)
        entries.append((value, strong, weak))
        for c, category in enumerate(CATEGORIES):
            if token in lm[category]:
                penalty = 0.5 if negated else -1.0
                extras[1, c] += penalty
                if token not in lm["positive"] and token not in lm["negative"]:
                    extras[0, c] += penalty
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        exception = (token == "not" and nxt in {"only", "just", "merely"}) or (
            token in {"no", "without"} and nxt in {"doubt", "doubts", "question"})
        context.append("_" if exception else token)
    modal_scores = [sum(v * (s if a else 1) * (w if b else 1)
                        for v, a, b in entries)
                    for s, w in itertools.product(STRONG, WEAK)]
    return modal_scores, extras, hits


def simplicity(c):
    active = sum(c[k] != 0 for k in CATEGORIES)
    modal = int(c["strong"] != 1) + int(c["weak"] != 1)
    magnitude = sum(c[k] for k in CATEGORIES) + abs(c["strong"] - 1) + abs(c["weak"] - 1)
    return (active + modal, abs(c["threshold"]), magnitude,
            c["mode"] != "residual", c["comparison"] != "ge")


def select(predictions, labels, configs, indices, mask=None):
    correct = (predictions[:, indices] == labels[indices]).sum(axis=1)
    if mask is not None:
        correct = np.where(mask, correct, -1)
    options = np.flatnonzero(correct == correct.max())
    return min(options, key=lambda i: simplicity(configs[i]))


def metrics(y, p):
    return {"correct": int((y == p).sum()), "total": len(y),
            "accuracy": float((y == p).mean()),
            "false_negative": int(((y == 1) & (p == -1)).sum()),
            "false_positive": int(((y == -1) & (p == 1)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source", type=Path, help="Optional staged Q1 module for verification")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("q1", args.source or args.assignment_dir / "Q1-lexicon_sentiment.py")
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    lm = q.load_lm_dictionary(args.assignment_dir / "data" / "Q1-Loughran-McDonald_MasterDictionary_1993-2025.csv")
    news = pd.read_excel(args.assignment_dir / "data" / "Q1-training_news.xlsx")
    assert len(news) == 500 and news.news_id.is_unique
    y = news.news_sentiment.to_numpy()
    extracted = [features(q, lm, t) for t in news.news_title]
    modal_scores = np.array([f[0] for f in extracted]).T
    extras = np.array([f[1] for f in extracted]).transpose(1, 2, 0)
    baseline = np.where(modal_scores[0] > 0, 1, -1)
    assert baseline.tolist() == [q.analyze_sentiment(lm, t, zero_is_positive=False) for t in news.news_title]
    tie_positive = np.where(modal_scores[0] >= 0, 1, -1)
    configs, predictions = [], []
    for mode_index, mode in enumerate(("residual", "additive")):
        for modal_index, (strong, weak) in enumerate(itertools.product(STRONG, WEAK)):
            for weights in itertools.product(EXTRA, repeat=3):
                scores = modal_scores[modal_index] + np.array(weights) @ extras[mode_index]
                for comparison, threshold in THRESHOLDS:
                    predictions.append(np.where(scores > threshold if comparison == "gt"
                                                else scores >= threshold, 1, -1))
                    configs.append({"mode": mode, "strong": strong, "weak": weak,
                                    **dict(zip(CATEGORIES, weights)),
                                    "comparison": comparison, "threshold": threshold})
    predictions = np.array(predictions, dtype=np.int8)
    all_rows = np.arange(len(y))
    masks = {
        "joint_all_original_threshold": np.array([
            c["comparison"] == "gt" and c["threshold"] == 0 for c in configs]),
        "joint_categories_original_threshold": np.array([
            c["strong"] == c["weak"] == 1 and c["comparison"] == "gt" and c["threshold"] == 0
            for c in configs]),
        "joint_categories_and_threshold": np.array([c["strong"] == c["weak"] == 1 for c in configs]),
        "joint_all_with_modal_and_threshold": np.ones(len(configs), dtype=bool),
    }
    report = {"majority_positive": metrics(y, np.ones(len(y), dtype=int)),
              "negation_baseline": metrics(y, baseline),
              "tie_positive_only": metrics(y, tie_positive), "best": {}, "cv": {},
              "candidate_count": len(configs),
              "validation_note": "Exploratory stratified 5-fold CV; labels previously inspected. Each fold chooses configuration on 400 training rows only."}
    cv_rows = []
    for family, mask in masks.items():
        chosen = select(predictions, y, configs, all_rows, mask)
        p = predictions[chosen]
        report["best"][family] = {**metrics(y, p), "configuration": configs[chosen]}
        oof = np.zeros(len(y), dtype=np.int8)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=226040387)
        for fold, (train, valid) in enumerate(cv.split(all_rows, y), start=1):
            choice = select(predictions, y, configs, train, mask)
            oof[valid] = predictions[choice, valid]
            cv_rows.append({"family": family, "fold": fold, **configs[choice],
                            "train_correct": int((predictions[choice, train] == y[train]).sum()),
                            "train_total": len(train),
                            "valid_correct": int((predictions[choice, valid] == y[valid]).sum()),
                            "valid_total": len(valid)})
        report["cv"][family] = metrics(y, oof)
        news[family + "_pred"] = p
        news[family + "_oof_pred"] = oof
    news["baseline_score"] = modal_scores[0]
    news["baseline_pred"] = baseline
    news["tie_positive_pred"] = tie_positive
    news["positive_hits"] = ["|".join(f[2]["positive"]) for f in extracted]
    news["negative_hits"] = ["|".join(f[2]["negative"]) for f in extracted]
    news["diagnostic_group"] = [
        "no_sentiment_hits" if not f[2]["positive"] and not f[2]["negative"]
        else "zero_with_hits" if f[0][0] == 0
        else "negative_score" if f[0][0] < 0 else "positive_score" for f in extracted]
    news["baseline_error"] = baseline != y
    news["positive_tie_error"] = tie_positive != y
    groups = news.groupby("diagnostic_group").agg(
        rows=("news_id", "size"), errors=("baseline_error", "sum"),
        errors_after_positive_ties=("positive_tie_error", "sum"),
        positive_labels=("news_sentiment", lambda s: (s == 1).sum())).reset_index()
    report["diagnostic_groups"] = groups.to_dict("records")
    report["zero_score_count"] = int((modal_scores[0] == 0).sum())
    report["zero_score_positive_labels"] = int(((modal_scores[0] == 0) & (y == 1)).sum())
    grid = pd.DataFrame(configs)
    grid["correct"] = (predictions == y).sum(axis=1)
    grid["accuracy"] = grid.correct / len(y)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    news.to_csv(args.output_dir / "Q1-error_audit_and_joint_predictions.csv", index=False, encoding="utf-8-sig")
    grid.to_csv(args.output_dir / "Q1-joint_weight_grid.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cv_rows).to_csv(args.output_dir / "Q1-joint_cross_validation.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "Q1-joint_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
