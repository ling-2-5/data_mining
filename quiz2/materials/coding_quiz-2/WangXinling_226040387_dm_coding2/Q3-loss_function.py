#coding=utf8
"""
Created on Thu Oct 12 17:48:23 2026

@author: Neal LONG

Hint max() is a built-in function in Python 
"""

import pickle

# %%  Define necessary functions


def linear_func(W,X):
    """
    Define a 2-dimensional discriminative linear function, using W[0] as the intercept.
    """
    #TODO ++insert your code here++ to complete the function definition 
    return W[0] + W[1] * X[0] + W[2] * X[1]
    


def hinge_loss(f_x, y_true):
    """
    Calculate the hinge loss using the output of the linear 
     discriminative function and its corresponding true label y. 
    """
    #TODO ++insert your code here++ to complete the function definition 
    """
    For binary labels y_true in {-1, +1}, hinge loss is:
        max(0, 1 - y_true * f_x)

      * If y_true * f_x >= 1, the point is correctly classified with a
        sufficient margin, so the loss is 0.
      * If y_true * f_x < 1, the loss grows linearly; points on the wrong
        side (y_true * f_x < 0) are penalised even more.
    """
    return max(0, 1 - y_true * f_x)
    

def zero_one_loss(f_x, y_true):
    """
    Calculate the zero-one loss using the output of the linear 
     discriminative function and its corresponding true label y. 
    """
    #TODO ++insert your code here++ to complete the function definition 
    
    y_pred = 1 if f_x >= 0 else -1
    return 0 if y_pred == y_true else 1
    


# %%  Demo of computing zero-one loss on the data point (X, label) with linear function W
W = (-0.45236953, 2.23604794, -3.94803128)
X = [2.5, 3.7]
true_label = 1

f_x = linear_func(W, X)
loss = zero_one_loss(f_x, true_label)
print("The linear function with weight vector W on a given data point X is", f_x)
print(", and its zero-one loss evaluated on the true label is", loss)


with open('./data/features.pkl','rb') as rf:
    X = pickle.load(rf)

with open('./data/labels.pkl','rb') as rf:
    Y_true = pickle.load(rf)
print(f"\nNumber of features = {len(X)}, length of labels is {Y_true}")

W1 = (-0.76862686, 1.50126098, -2.3948365 )
W2 = (-0.42862686, 1.50126098, -2.3948365 )
W3 = (-0.59862686, 1.50126098, -2.3948365 )

# %%
#TODO #++insert your code here++ to
# 1. Based on the training dataset (X, Y_true) with 99 records, calculate the 
#    total zero-one loss and hinge loss for three distinct linear 
#    discrimination functions using weights W1, W2, and W3, respectively.
# 2. Compare the results and provide answers to the questions.
#
# Note: Utilize the functions linear_func(), hinge_loss(), and zero_one_loss()
#     as defined above.
all_weights = [("W1", W1), ("W2", W2), ("W3", W3)]
loss_summary = []   # will store (name, total_zero_one, total_hinge)

for name, weights in all_weights:
    total_zero_one = 0.0
    total_hinge = 0.0

    for x_i, y_i in zip(X, Y_true):
        f_x = linear_func(weights, x_i)
        total_zero_one += zero_one_loss(f_x, y_i)
        total_hinge += hinge_loss(f_x, y_i)

    loss_summary.append((name, total_zero_one, total_hinge))
    print(f"\n{name}: total zero-one loss = {total_zero_one}, "
          f"total hinge loss = {total_hinge:.6f}")

min_zero_one = min(row[1] for row in loss_summary)
best_zero_one = [row[0] for row in loss_summary if row[1] == min_zero_one]

min_hinge = min(row[2] for row in loss_summary)
best_hinge = [row[0] for row in loss_summary if row[2] == min_hinge]

print("\n" + "=" * 60)
print(f"Q3-1: weight vector(s) minimising total zero-one loss: "
      f"{', '.join(best_zero_one)} (loss = {min_zero_one})")
print(f"Q3-2: weight vector(s) minimising total hinge loss: "
      f"{', '.join(best_hinge)} (loss = {min_hinge:.6f})")


