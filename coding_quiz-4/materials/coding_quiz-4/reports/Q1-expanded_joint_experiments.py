"""Joint LM rules including negation windows and separate positive/negative weights.

Training data only. Repeated stratified 5-fold CV reselects parameters from
each training fold. Prior full-data exploration makes validation exploratory.
Predictions are deduplicated without labels; tied representations prefer the
smallest change from the currently retained rule (window=4, unit weights).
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

WINDOWS = (0, 1, 2, 3, 4, 5, 6, 8)
BASE_WEIGHTS = (0.5, 1.0, 1.5, 2.0)
STRONG = (1.0, 1.25, 1.5, 2.0)
WEAK = (1.0, 0.75, 0.5, 0.25)
EXTRA = (0.0, 0.25, 0.5, 1.0)
CATEGORIES = ("uncertainty", "litigious", "constraining")
THRESHOLDS = (("gt", 0.0), ("ge", 0.0), ("ge", -0.5),
              ("ge", 0.25), ("ge", 0.5), ("ge", 1.0))
SEEDS = (226040387, 42, 2026, 5020, 17)
FAMILIES = ("previous_joint_scope", "window_and_base_weights_only", "expanded_joint")


def feature_tensors(q, lm, titles):
    """Separate weighted positive and negative contributions before classification.

    Negated positive contributes -positive_weight; negated negative contributes
    +0.5*negative_weight. Modal scope stays at four words independently of the
    negation window, so window=0 disables negation without disabling modals.
    """
    modal_pairs = tuple(itertools.product(STRONG, WEAK))
    base = np.zeros((len(WINDOWS), len(modal_pairs), 2, len(titles)))
    extra = np.zeros((len(WINDOWS), 2, 3, len(titles)))
    for row, title in enumerate(titles):
        text = re.sub(r"\b[a-z]+n['’]t\b", "not", str(title).lower())
        tokens = re.findall(r"[a-z]+(?:['’][a-z]+)?|[.,;:!?()—–]", text)
        context = []
        for index, token in enumerate(tokens):
            if token in ".,;:!?()—–" or token in q.CLAUSE_BOUNDARIES:
                context.clear()
                continue
            scope = context[-4:] + [token]
            strong = any(t in lm["strong_modal"] and t not in q.NEGATION_WORDS for t in scope)
            weak = any(t in lm["weak_modal"] for t in scope)
            multipliers = np.array([(s if strong else 1) * (w if weak else 1)
                                    for s, w in modal_pairs])
            for wi, window in enumerate(WINDOWS):
                negated = window > 0 and sum(t in q.NEGATION_WORDS for t in context[-window:]) % 2
                if token in lm["positive"]:
                    base[wi, :, 0, row] += (-1.0 if negated else 1.0) * multipliers
                if token in lm["negative"]:
                    base[wi, :, 1, row] += (0.5 if negated else -1.0) * multipliers
                for ci, category in enumerate(CATEGORIES):
                    if token in lm[category]:
                        penalty = 0.5 if negated else -1.0
                        extra[wi, 1, ci, row] += penalty
                        if token not in lm["positive"] and token not in lm["negative"]:
                            extra[wi, 0, ci, row] += penalty
            nxt = tokens[index + 1] if index + 1 < len(tokens) else ""
            exception = (token == "not" and nxt in {"only", "just", "merely"}) or (
                token in {"no", "without"} and nxt in {"doubt", "doubts", "question"})
            context.append("_" if exception else token)
    return base, extra


def simplicity(c):
    defaults = {"window": 4, "positive_weight": 1.0, "negative_weight": 1.0,
                "strong": 1.0, "weak": 1.0, "uncertainty": 0.0,
                "litigious": 0.0, "constraining": 0.0, "threshold": 0.0,
                "comparison": "ge"}
    changed = sum(c[k] != v for k, v in defaults.items())
    distance = sum(abs(c[k] - v) / (4 if k == "window" else 1)
                   for k, v in defaults.items() if k != "comparison")
    return (changed, distance, abs(c["window"] - 4), c["mode"] != "residual",
            c["window"], c["positive_weight"], c["negative_weight"], c["strong"],
            c["weak"], *(c[k] for k in CATEGORIES), c["comparison"], c["threshold"])


def enumerate_predictions(base, extras):
    """Evaluate the whole grid in small batches; retain label-free unique predictions."""
    registries = {family: {} for family in FAMILIES}
    counts = dict.fromkeys(FAMILIES, 0)
    extras_options = tuple(itertools.product(EXTRA, repeat=3))
    for wi, window in enumerate(WINDOWS):
        for mi, (strong, weak) in enumerate(itertools.product(STRONG, WEAK)):
            for pos, neg in itertools.product(BASE_WEIGHTS, repeat=2):
                basic = pos * base[wi, mi, 0] + neg * base[wi, mi, 1]
                for mode_i, mode in enumerate(("residual", "additive")):
                    scores = basic[None, :] + np.array(extras_options) @ extras[wi, mode_i]
                    for comparison, threshold in THRESHOLDS:
                        decisions = scores > threshold if comparison == "gt" else scores >= threshold
                        packed = np.packbits(decisions, axis=1)
                        for option, weights in enumerate(extras_options):
                            config = {"window": window, "positive_weight": pos, "negative_weight": neg,
                                      "strong": strong, "weak": weak, "mode": mode,
                                      **dict(zip(CATEGORIES, weights)),
                                      "comparison": comparison, "threshold": threshold}
                            families = ["expanded_joint"]
                            if window == 4 and pos == neg == 1:
                                families.append("previous_joint_scope")
                            if (strong == weak == 1 and mode == "residual" and not any(weights)
                                    and comparison == "ge" and threshold == 0):
                                families.append("window_and_base_weights_only")
                            key = packed[option].tobytes()
                            rank = simplicity(config)
                            for family in families:
                                counts[family] += 1
                                previous = registries[family].get(key)
                                if previous is None or rank < previous[0]:
                                    registries[family][key] = (rank, config)
        print(f"Completed negation window {window}; unique full-grid predictions: "
              f"{len(registries['expanded_joint'])}", flush=True)
    return registries, counts


def ordered_registry(registry, n):
    rows = sorted(registry.items(), key=lambda item: item[1][0])
    configs = [value[1] for _, value in rows]
    bits = np.array([np.frombuffer(key, dtype=np.uint8) for key, _ in rows])
    predictions = np.where(np.unpackbits(bits, axis=1)[:, :n], 1, -1).astype(np.int8)
    return configs, predictions


def select(predictions, labels, indices):
    correct = (predictions[:, indices] == labels[indices]).sum(axis=1)
    return int(np.argmax(correct))  # rows are already sorted by simplicity


def metrics(labels, predictions):
    return {"correct": int((labels == predictions).sum()), "total": len(labels),
            "accuracy": float((labels == predictions).mean()),
            "false_positive": int(((labels == -1) & (predictions == 1)).sum()),
            "false_negative": int(((labels == 1) & (predictions == -1)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("q1", args.assignment_dir / "Q1-lexicon_sentiment.py")
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    lm = q.load_lm_dictionary(args.assignment_dir / "data" / "Q1-Loughran-McDonald_MasterDictionary_1993-2025.csv")
    news = pd.read_excel(args.assignment_dir / "data" / "Q1-training_news.xlsx")
    assert len(news) == 500 and news.news_id.is_unique and news.news_title.notna().all()
    y = news.news_sentiment.to_numpy()
    baseline = np.array([q.analyze_sentiment(lm, t) for t in news.news_title])
    assert (baseline == y).sum() == 383, "Current baseline changed; recheck before comparing"
    base, extras = feature_tensors(q, lm, news.news_title.tolist())
    assert np.where(base[WINDOWS.index(4), 0].sum(axis=0) >= 0, 1, -1).tolist() == baseline.tolist()
    registries, counts = enumerate_predictions(base, extras)
    all_rows = np.arange(len(y))
    report = {"baseline": metrics(y, baseline), "candidate_count": counts,
              "search": {"windows": WINDOWS, "positive_weights": BASE_WEIGHTS,
                         "negative_weights": BASE_WEIGHTS, "strong": STRONG, "weak": WEAK,
                         "extra_weights": EXTRA, "thresholds": THRESHOLDS,
                         "modal_context_window": 4, "seeds": SEEDS},
              "validation_note": "Exploratory repeated stratified 5-fold CV; each fold chooses configuration using its 400 training labels only. Prior work inspected all 500 labels.",
              "acceptance_rule": "Retain only if full-data accuracy improves, pooled CV accuracy improves, and at least 4 of 5 repeat OOF results beat the fixed baseline.",
              "families": {}}
    fold_rows, repeat_rows, grid_rows = [], [], []
    news["baseline_pred"] = baseline
    for family in FAMILIES:
        configs, predictions = ordered_registry(registries[family], len(y))
        chosen = select(predictions, y, all_rows)
        final = predictions[chosen]
        news[family + "_full_pred"] = final
        result = {"unique_predictions": len(configs),
                  "best_training": {**metrics(y, final), "configuration": configs[chosen]},
                  "fixed_vs_baseline": int(((baseline != y) & (final == y)).sum()),
                  "regressed_vs_baseline": int(((baseline == y) & (final != y)).sum())}
        training_correct = (predictions == y).sum(axis=1)
        for c, correct in zip(configs, training_correct):
            grid_rows.append({"family": family, **c, "correct": int(correct), "accuracy": float(correct / len(y))})
        all_oof, fold_gains = [], []
        for seed in SEEDS:
            oof = np.zeros(len(y), dtype=np.int8)
            for fold, (train, valid) in enumerate(StratifiedKFold(
                    n_splits=5, shuffle=True, random_state=seed).split(all_rows, y), start=1):
                selected = select(predictions, y, train)
                oof[valid] = predictions[selected, valid]
                valid_correct = int((oof[valid] == y[valid]).sum())
                baseline_correct = int((baseline[valid] == y[valid]).sum())
                fold_gains.append(valid_correct - baseline_correct)
                fold_rows.append({"family": family, "seed": seed, "fold": fold,
                                  **configs[selected], "train_total": len(train),
                                  "train_correct": int((predictions[selected, train] == y[train]).sum()),
                                  "valid_total": len(valid), "valid_correct": valid_correct,
                                  "baseline_valid_correct": baseline_correct,
                                  "gain": valid_correct - baseline_correct,
                                  "validation_news_ids": "|".join(str(n) for n in news.iloc[valid].news_id)})
            repeat_rows.append({"family": family, "seed": seed, **metrics(y, oof),
                                "baseline_correct": int((baseline == y).sum()),
                                "gain": int((oof == y).sum() - (baseline == y).sum())})
            news[f"{family}_oof_seed_{seed}"] = oof
            all_oof.append(oof)
        repeat_correct = [int((p == y).sum()) for p in all_oof]
        pooled = np.concatenate(all_oof)
        result["repeated_cv"] = {**metrics(np.tile(y, len(SEEDS)), pooled),
                                  "repeat_correct": repeat_correct,
                                  "improved_repeats": sum(c > 383 for c in repeat_correct),
                                  "folds_better": sum(g > 0 for g in fold_gains),
                                  "folds_equal": sum(g == 0 for g in fold_gains),
                                  "folds_worse": sum(g < 0 for g in fold_gains)}
        result["retain"] = bool((final == y).sum() > 383 and np.mean(repeat_correct) > 383
                                 and sum(c > 383 for c in repeat_correct) >= 4)
        report["families"][family] = result
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("Q1-expanded_joint_predictions.csv", news),
        ("Q1-expanded_joint_unique_grid.csv", pd.DataFrame(grid_rows)),
        ("Q1-expanded_joint_cv_folds.csv", pd.DataFrame(fold_rows)),
        ("Q1-expanded_joint_cv_repeats.csv", pd.DataFrame(repeat_rows))):
        frame.to_csv(args.output_dir / name, index=False, encoding="utf-8-sig")
    (args.output_dir / "Q1-expanded_joint_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
