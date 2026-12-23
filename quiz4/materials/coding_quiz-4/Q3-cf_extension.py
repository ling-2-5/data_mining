# -*- coding: utf-8 -*-
"""
Created on Sun Dec 6 15:09:24 2026

@author: Neal

Item-based collaborative filtering using cosine similarity on
`./data/Q3-rating_mds5020.csv`.

Implemented:
    1. Load user-item ratings from CSV and build the rating matrix R.
    2. Compute the item-item cosine similarity matrix S via scikit-learn.
    3. Predict ratings for target user "9527".

TODO:
    1. Complete `top_k_recommendations_for_user()` to return the top-k unrated
       items sorted by predicted rating (descending) and movie_name (ascending).
    2. Predict and save your own Top-3 recommendations (set `my_student_id` to
       your own student ID) to `./data/Q3-my_top3_ratings.csv` with
       columns: ("student_id", "rank", "movie_name", "rating").

Note:
    1. Do not import additional packages.
    2. Round the rating to 2 decimal places.
"""

import csv
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def load_ratings(filename):
    """
    Load ratings from a CSV file and build the user-item rating matrix.

    Parameters
    ----------
    filename : str
        Path to the CSV file with columns: 'user_id', 'movie_name', 'rating'.

    Returns
    -------
    R : numpy.ndarray
        2D array of shape (num_users, num_items) containing ratings (`0.0`
        where unrated).
    user_ids : list of str
        Sorted unique user IDs matching the rows of R.
    item_ids : list of str
        Sorted unique movie names matching the columns of R.
    user_index : dict
        Mapping from user ID to row index in R.
    item_index : dict
        Mapping from movie name to column index in R.
    """
    users = set()
    items = set()
    triplets = []

    with open(filename, "r", newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = row["user_id"]
            i = row["movie_name"]
            r = float(row["rating"])
            users.add(u)
            items.add(i)
            triplets.append((u, i, r))

    # Sort IDs for deterministic matrix ordering
    user_ids = sorted(users)
    item_ids = sorted(items)

    user_index = {u: idx for idx, u in enumerate(user_ids)}
    item_index = {i: idx for idx, i in enumerate(item_ids)}

    R = np.zeros((len(user_ids), len(item_ids)), dtype=float)
    for u, i, r in triplets:
        R[user_index[u], item_index[i]] = r

    return R, user_ids, item_ids, user_index, item_index


def similarity_items(R):
    """
    Compute the item-item cosine similarity matrix.

    Parameters
    ----------
    R : numpy.ndarray
        User-item rating matrix of shape (num_users, num_items).

    Returns
    -------
    S : numpy.ndarray
        Symmetric item-item similarity matrix of shape (num_items, num_items)
        with diagonal entries set to 1.0.
    """
    # Transpose R so each row represents an item vector across users
    S = cosine_similarity(R.T)

    # Set diagonal to 1.0 for numerical stability
    np.fill_diagonal(S, 1.0)
    return S


def predict_ratings_for_user(R, S, user_idx):
    """
    Predict ratings for all items for a given user using item-based
    collaborative filtering.

    For unrated items j (R[user_idx, j] == 0):
        r_hat_{u,j} = sum_{k in N(u), k != j} S_{j,k} * R_{u,k} / sum_{k in N(u), k != j} |S_{j,k}|

    Parameters
    ----------
    R : numpy.ndarray
        User-item rating matrix of shape (num_users, num_items).
    S : numpy.ndarray
        Item-item similarity matrix of shape (num_items, num_items).
    user_idx : int
        Row index of the target user in R.

    Returns
    -------
    pred : numpy.ndarray
        1D array of length num_items with predicted/observed ratings.
    """
    num_users, num_items = R.shape
    assert 0 <= user_idx < num_users
    assert S.shape == (num_items, num_items)

    user_ratings = R[user_idx, :]
    pred = np.zeros(num_items, dtype=float)
    rated_items = np.where(user_ratings > 0)[0]

    for j in range(num_items):
        # Keep existing rating for items already rated by the user
        if user_ratings[j] > 0:
            pred[j] = user_ratings[j]
            continue

        neighbors = [k for k in rated_items if k != j]
        if not neighbors:
            pred[j] = 0.0
            continue

        num = sum(S[j, k] * user_ratings[k] for k in neighbors)
        denom = sum(abs(S[j, k]) for k in neighbors)
        pred[j] = 0.0 if denom == 0.0 else num / denom

    return pred


def top_k_recommendations_for_user(pred_ratings, original_R, user_idx, item_ids, k=3):
    """
    Return the top-k unrated items for a target user, sorted by predicted
    rating descending and item_id ascending as a tie-breaker.

    Parameters
    ----------
    pred_ratings : numpy.ndarray
        Predicted ratings of shape (num_items,) for the target user.
    original_R : numpy.ndarray
        Original rating matrix of shape (num_users, num_items).
    user_idx : int
        Row index of the target user in original_R.
    item_ids : list of str
        Movie names aligned with columns of original_R.
    k : int, optional
        Number of items to recommend (default is 3).

    Returns
    -------
    list of tuple[str, float]
        Up to k `(item_id, predicted_rating)` pairs.
    """
    num_items = original_R.shape[1]
    assert pred_ratings.shape[0] == num_items

    # TODO: ++insert your code below++ to select and return the top-k unrated
    # items for the target user indexed by `user_idx`.
    return []


if __name__ == "__main__":
    # Step 1: Load rating data and construct matrix R
    filename = "./data/Q3-rating_mds5020.csv"
    R, user_ids, item_ids, user_index, item_index = load_ratings(filename)

    print("Users:", user_ids)
    print("Items:", item_ids)
    print("\nRating matrix R (rows: users, cols: items):")
    print(R)
    print()

    # Step 2: Compute item-item cosine similarity matrix S
    S = similarity_items(R)

    # Step 3: Predict ratings for target user "9527"
    target_user_id = "9527"
    if target_user_id not in user_index:
        raise ValueError(f"Target user {target_user_id} not found in data.")

    u_idx = user_index[target_user_id]
    pred_target = predict_ratings_for_user(R, S, u_idx)

    print("=" * 60)
    print(f"Predicted ratings for user {target_user_id}:")
    print("=" * 60)
    for j, item_id in enumerate(item_ids):
        print(f"{target_user_id} -> {item_id}: {pred_target[j]:.4f}")
    print("=" * 60)

    # TODO: ++insert your code below++ to set `my_student_id` to your own student ID,
    # predict your Top-3 recommendations, and save them to
    # "./data/Q3-my_top3_ratings.csv" (rating rounded to 2 decimal places).
    my_student_id = "YOUR_STUDENT_ID"
    if my_student_id not in user_index:
        raise ValueError(f"Student ID {my_student_id} not found in rating data.")