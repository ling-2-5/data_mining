# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 19:05:16 2026

@author: Neal LONG


Task: Time Series Classification with Modified Dynamic Time Warping (DTW)

In this exercise, you will implement a K-Nearest Neighbors classifier that uses
Dynamic Time Warping (DTW) as the distance measure for time series data.

IMPORTANT MODIFICATIONS REQUIRED:

- DTW COST FUNCTION: Set the local cost measure to to SQUARED DISTANCE, i.e.,
     cost(a,b) = (a-b)²
    
- KNN WEIGHTING: Change the neighbor weighting from inverse squared distance
    to INVERSE LOGARITHM of distance (i.e., weight = 1 / log(distance + ε))
    
In detail, you need to complete the three parts of tasks as below    

PART A: Complete the dtw_dp() fucntion to compute DTW distance betweem two time seroes 
        as in the lecture notes but with squared distance for local matching
    - Ensure proper handling of the DP matrix initialization and updates

PART B: Complete the KNN_DTW class, especially modify the predict_proba method to:
    - Use the above dtw_dp() fucntion to compute pairwiese distance
    - Apply distance-weighted voting using INVERSE LOGARITHM weighting: weight = 1 / log(distance + 1e-8)
    - Return both the predicted (most probabale) label with probability

PART C: Train your model on the provided dataset, make predictions, and analyze the results.
    - Run the dtw_dp function as required
    - Initiate a KNN_DTW model with k=7, and train it on the training data (ts_data, y)
    - Make predictions and analyze the results

Notes:
   - DO NOT import additional packages
   - Use required DTW COST FUNCTION and KNN WEIGHTING
   - Pay attention to array indexing and boundary conditions
   - Test your implementation step by step before final submission

   DTW  disatnce + KNN
"""

# training data to match label, new data do DTW calculation, find KNN and use weight(log DTW) to predict

import numpy as np
import pickle

def dtw_dp(s, t): # similarity
    """
    Compute DTW distance between s and t, with the cost of 
    matching two values a and b being the absolute difference between them, 
    i.e.,  match cost(a,b) = (a-b)². local matrix cost: (aij-bij)^2
    
    Parameters:
    s, t: input time series (1D arrays)
    
    Returns:
    DTW distance (float)
    """
    
    #TODO ++insert your code below++ to complete the definition of function dtw_dp
    
    n = len(s)          # length of the first time series
    m = len(t)          # length of the second time series

    # dtw[i, j] will store the minimum accumulated cost needed to align
    dtw = np.full((n + 1, m + 1), np.inf) # fill with +infinity,    moving along the first row/column without consuming
    
    dtw[0, 0] = 0.0 # start, empty pairs

    # fill DP
    for i in range(1, n + 1): # start form 1, because we add one point 0
            for j in range(1, m + 1):
                cost = (s[i - 1] - t[j - 1]) ** 2
                dtw[i, j] = cost + min( dtw[i - 1, j],     
                                        dtw[i, j - 1],     
                                        dtw[i - 1, j - 1]) 
    
    return dtw[n, m] # right down corner of the matrix


# distance, weight, predict
class KNN_DTW():
    def __init__(self, k): # KNN
        self.k = k
        self.dist_func = dtw_dp # use dtw
        
    def fit(self, X, y): # train
        """Simply store training data"""
        if len(X) != len(y):
            raise ValueError("X and y must have same length")
        self.X_train = X
        self.y_train = y
        return self # only store data
        
    def predict_proba(self, x_test): # for new data
        """
        Predict label and probability for one test sample
        
        Parameters:
        x_test: A single time series record (1D array)
        
        Returns:
        (predicted_label, probability)
        """

        # compute the DTW distance from the test series to EVERY training sample
        # sort the distances in ascending order and get the k nearest neighbors
        dists = [self.dist_func(x_test, ts) for ts in self.X_train]
        sorted_label_dists = sorted(zip(self.y_train, dists), key=lambda x: x[1]) # zip(data, distance)

        #TODO ++insert your code below++ to complete the definition of function predict_proba
        k = min(self.k, len(sorted_label_dists)) # k should not > total data
        nearest_neighbors = sorted_label_dists[:k]
        class_weights = {} #{ 0:2.5, 1:1.7 }
        for label, distance in nearest_neighbors:
            weight = 1.0 / np.log(distance + 1e-8)
            class_weights[label] = class_weights.get(label, 0.0) + weight # former sum weight + current weight

        predicted_label = max(class_weights, key=class_weights.get) # max weight

        total_weight = sum(class_weights.values())
        probability = class_weights[predicted_label] / total_weight
        return predicted_label, probability

# k=7 train, predict, 
if __name__ == "__main__":
    # Load data
    with open("./data/ts_data.pkl", 'rb') as rf:
        ts_data, y, ts_new = pickle.load(rf) # training set, label, test set

    # Show the size of the training set and the shape/type of a sample.
    print(f"Dataset: {len(ts_data)} training samples")
    print(type(ts_data[0]), len(ts_data[0]), type(ts_new), len(ts_new))

    # `set(y)` removes duplicate labels, so its length is the number of classes.
    print(f"# class labels: {len(set(y))}")
    
    # Test DTW
    dist_01 = dtw_dp(ts_data[0], ts_data[1])
    print(f"DTW distance between sample 0 and 1: {dist_01:.3f}")
    
    #TODO ++insert your code below++ to answer Q1 in the answer book
    # What is the DTW distance between the 12th time series in `ts_data`  and `ts_new`? 
    dist_12_new = dtw_dp(ts_data[11], ts_new)
    print(f"\nQ1-1  DTW distance between the 12th time series and ts_new: "
            f"{dist_12_new:.3f}")

    # train
    model = KNN_DTW(k=7)
    model.fit(ts_data, y)

    # Predict the class of the unseen series together with its probability.
    pred_label, pred_prob = model.predict_proba(ts_new)
    print(f"Q1-2  Predicted label for ts_new: {pred_label}")
    print(f"Q1-3  Probability associated with the predicted label: "
            f"{pred_prob:.3f}")