"""
CS311 Individual Final Project
DFA Synchronization: Machine-Learning Prediction + Transition-Perturbation Study

Research foundation:
Podolak, Roman, Szykuła, and Zieliński (2018),
"A Machine Learning Approach to Synchronization of Automata",
Expert Systems with Applications, 97, 357-371.
DOI: https://doi.org/10.1016/j.eswa.2017.12.043

This is an independent, simplified educational implementation.
It is NOT a full reproduction of the paper.

Main paper-inspired part:
1. Generate complete random DFAs.
2. Extract structural features.
3. Compute exact reset thresholds using subset-state BFS.
4. Train Lasso, Elastic Net, and Bayesian Ridge regressors.
5. Evaluate predictions using MAE, RMSE, and R-squared.

Additional experiment from the student's existing project:
6. Change exactly one transition in each DFA.
7. Recompute synchronization and reset threshold.
8. Compare the original and perturbed automata.

Run:
    python Youssef_Malak_CS311_Integrated.py
"""

import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, ElasticNetCV, BayesianRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SEED = 24030028
N_AUTOMATA = 1500
ALPHABET = ("a", "b")
OUTPUT_DIR = Path(".")


def shortest_reset_word(transitions, n):
    """
    Find a shortest synchronizing word by BFS over subsets of states.

    Return:
        A shortest word (string), or None if the DFA is not synchronizing.

    A subset is represented as a frozenset so it can be stored in 'visited'.
    BFS explores words in nondecreasing length, so the first singleton subset
    reached corresponds to a shortest reset word.
    """
    start = frozenset(range(n))
    queue = deque([(start, "")])
    visited = {start}

    while queue:
        subset, word = queue.popleft()

        if len(subset) == 1:
            return word

        for symbol_index, symbol in enumerate(ALPHABET):
            next_subset = frozenset(
                transitions[state][symbol_index] for state in subset
            )
            if next_subset not in visited:
                visited.add(next_subset)
                queue.append((next_subset, word + symbol))

    return None


def extract_features(transitions, n):
    """
    Extract a compact set of structural DFA features.

    Paper-inspired features:
      - number of states and alphabet symbols
      - loop fraction
      - input-square statistic
      - minimum, maximum, mean, and variance of letter ranks

    Additional descriptive features:
      - variance of total indegrees
      - number of states with zero total indegree

    The compact feature set is not claimed to reproduce every feature
    engineered in the original research paper.
    """
    k = len(ALPHABET)
    ranks = []
    total_indegrees = [0] * n
    loop_count = 0
    input_squares = 0

    for symbol_index in range(k):
        image = set()
        incoming = [0] * n

        for state in range(n):
            target = transitions[state][symbol_index]
            image.add(target)
            incoming[target] += 1
            loop_count += int(state == target)

        ranks.append(len(image))
        input_squares += sum(value * value for value in incoming)

        for state in range(n):
            total_indegrees[state] += incoming[state]

    return {
        "states_n": n,
        "alphabet_size_k": k,
        "loop_fraction": loop_count / (n * k),
        "input_sqr": input_squares / n,
        "rank_min": min(ranks),
        "rank_max": max(ranks),
        "rank_avg": float(np.mean(ranks)),
        "rank_var": float(np.var(ranks)),
        "total_indegree_variance": float(np.var(total_indegrees)),
        "zero_indegree_states": sum(value == 0 for value in total_indegrees),
    }


def generate_random_dfa(n, rng):
    """Generate a complete deterministic DFA transition table."""
    return [[rng.randrange(n) for _ in ALPHABET] for _ in range(n)]


def perturb_one_transition(transitions, n, rng):
    """
    Return a copy with exactly one state-symbol transition redirected.
    The new target is guaranteed to differ from the old target.
    """
    changed = [row[:] for row in transitions]
    state = rng.randrange(n)
    symbol_index = rng.randrange(len(ALPHABET))
    old_target = changed[state][symbol_index]
    possible_targets = [target for target in range(n) if target != old_target]
    new_target = rng.choice(possible_targets)
    changed[state][symbol_index] = new_target

    mutation = {
        "mutation_state": state,
        "mutation_symbol": ALPHABET[symbol_index],
        "old_target": old_target,
        "new_target": new_target,
    }
    return changed, mutation


def generate_experiment_data(number_of_automata, seed):
    """Generate data for both the ML task and the perturbation experiment."""
    rng = random.Random(seed)
    rows = []

    for sample_id in range(1, number_of_automata + 1):
        n = rng.randint(4, 7)
        original = generate_random_dfa(n, rng)
        original_word = shortest_reset_word(original, n)

        perturbed, mutation = perturb_one_transition(original, n, rng)
        perturbed_word = shortest_reset_word(perturbed, n)

        row = extract_features(original, n)
        row.update({
            "sample_id": sample_id,
            "original_synchronizing": original_word is not None,
            "original_reset_threshold": (
                len(original_word) if original_word is not None else np.nan
            ),
            "original_reset_word": original_word or "",
            "perturbed_synchronizing": perturbed_word is not None,
            "perturbed_reset_threshold": (
                len(perturbed_word) if perturbed_word is not None else np.nan
            ),
            "perturbed_reset_word": perturbed_word or "",
            "threshold_change": (
                len(perturbed_word) - len(original_word)
                if original_word is not None and perturbed_word is not None
                else np.nan
            ),
        })
        row.update(mutation)
        rows.append(row)

    return pd.DataFrame(rows)


def train_and_evaluate(df):
    """
    Train regression models on synchronizing original DFAs only.

    Non-synchronizing DFAs have no reset-threshold target, so they are not
    included in this regression task.
    """
    feature_columns = [
        "states_n",
        "alphabet_size_k",
        "loop_fraction",
        "input_sqr",
        "rank_min",
        "rank_max",
        "rank_avg",
        "rank_var",
        "total_indegree_variance",
        "zero_indegree_states",
    ]

    sync_df = df[df["original_synchronizing"]].dropna(
        subset=["original_reset_threshold"]
    ).copy()

    X = sync_df[feature_columns]
    y = sync_df["original_reset_threshold"].astype(float)

    if len(sync_df) < 30:
        raise ValueError("Too few synchronizing DFAs for a meaningful ML split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )

    models = {
        "Lasso": make_pipeline(
            StandardScaler(),
            LassoCV(cv=5, random_state=SEED, max_iter=20000)
        ),
        "ElasticNet": make_pipeline(
            StandardScaler(),
            ElasticNetCV(cv=5, random_state=SEED, max_iter=20000)
        ),
        "BayesianRidge": make_pipeline(
            StandardScaler(),
            BayesianRidge()
        ),
    }

    results = []
    fitted_models = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results.append({
            "model": model_name,
            "test_MAE": mean_absolute_error(y_test, predictions),
            "test_RMSE": mean_squared_error(y_test, predictions) ** 0.5,
            "test_R2": r2_score(y_test, predictions),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        })
        fitted_models[model_name] = model

    results_df = pd.DataFrame(results).sort_values("test_MAE")
    return results_df, fitted_models, feature_columns, (X_test, y_test)


def save_perturbation_outputs(df):
    """Summarize the transition mutation experiment and save its plots."""
    original_sync = df["original_synchronizing"]
    perturbed_sync = df["perturbed_synchronizing"]

    counts = {
        "Sync->Sync": int((original_sync & perturbed_sync).sum()),
        "Sync->Non-sync": int((original_sync & ~perturbed_sync).sum()),
        "Non-sync->Sync": int((~original_sync & perturbed_sync).sum()),
        "Non-sync->Non-sync": int((~original_sync & ~perturbed_sync).sum()),
    }

    both_sync = df[original_sync & perturbed_sync].copy()
    threshold_changes = both_sync["threshold_change"].dropna()

    print("\nTRANSITION-PERTURBATION EXPERIMENT")
    for label, count in counts.items():
        print(f"{label}: {count}")

    if len(threshold_changes):
        print(
            "Mean absolute threshold change:",
            round(float(threshold_changes.abs().mean()), 4)
        )
        print(
            "Median absolute threshold change:",
            round(float(threshold_changes.abs().median()), 4)
        )
        print(
            "Unchanged threshold (%):",
            round(float((threshold_changes == 0).mean() * 100), 2)
        )

    plt.figure(figsize=(8, 4.5))
    plt.bar(list(counts.keys()), list(counts.values()))
    plt.ylabel("Count")
    plt.title("Effect of One Transition Perturbation")
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "DFA_Perturbation_Impact.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    if len(threshold_changes):
        plt.hist(threshold_changes, bins="auto", edgecolor="black")
    plt.xlabel("Reset-threshold change")
    plt.ylabel("Count")
    plt.title("Threshold Change When Both Versions Synchronize")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "DFA_Threshold_Change.png", dpi=180)
    plt.close()

    if len(both_sync):
        means = [
            float(both_sync["original_reset_threshold"].mean()),
            float(both_sync["perturbed_reset_threshold"].mean()),
        ]
        plt.figure(figsize=(6, 4.5))
        bars = plt.bar(["Original", "Perturbed"], means)
        plt.ylabel("Mean shortest reset-word length")
        plt.title("Mean Reset Threshold (Both Versions Synchronizing)")
        for bar, value in zip(bars, means):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom"
            )
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "DFA_Mean_Reset_Threshold.png", dpi=180)
        plt.close()

    return counts


def save_ml_plot(best_name, best_model, test_data):
    """Save actual-versus-predicted plot for the best model."""
    X_test, y_test = test_data
    predictions = best_model.predict(X_test)

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, alpha=0.65)
    low = min(float(y_test.min()), float(predictions.min()))
    high = max(float(y_test.max()), float(predictions.max()))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual reset threshold")
    plt.ylabel("Predicted reset threshold")
    plt.title(f"Actual vs Predicted Reset Threshold ({best_name})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "DFA_ML_Predictions.png", dpi=180)
    plt.close()


def main():
    df = generate_experiment_data(N_AUTOMATA, SEED)
    dataset_path = OUTPUT_DIR / "DFA_Integrated_Dataset.csv"
    df.to_csv(dataset_path, index=False)

    print("CS311 DFA Synchronization Project")
    print("---------------------------------")
    print(f"Generated complete DFAs: {len(df)}")
    print(f"Original synchronizing DFAs: {int(df['original_synchronizing'].sum())}")
    print(f"Original non-synchronizing DFAs: {int((~df['original_synchronizing']).sum())}")
    print("The ML regression uses original synchronizing DFAs only.")

    results, models, feature_columns, test_data = train_and_evaluate(df)
    results_path = OUTPUT_DIR / "DFA_ML_Model_Results.csv"
    results.to_csv(results_path, index=False)

    print("\nMACHINE-LEARNING RESULTS")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    best_name = str(results.iloc[0]["model"])
    save_ml_plot(best_name, models[best_name], test_data)
    save_perturbation_outputs(df)

    print("\nBest model by test MAE:", best_name)
    print("Features:", ", ".join(feature_columns))
    print("\nGenerated files:")
    print("- DFA_Integrated_Dataset.csv")
    print("- DFA_ML_Model_Results.csv")
    print("- DFA_ML_Predictions.png")
    print("- DFA_Perturbation_Impact.png")
    print("- DFA_Threshold_Change.png")
    print("- DFA_Mean_Reset_Threshold.png")


if __name__ == "__main__":
    main()
