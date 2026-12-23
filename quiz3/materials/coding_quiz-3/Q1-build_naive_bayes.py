# coding=utf8
"""
Created on Sun Nov 22 01:56:33 2026
@author: Neal LONG

Please complete the definitions of function `conditional_proba()` and `predict_proba()`
for the class `NB` as below. 

Note:
1. DO NOT import additional packages.
"""

import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import accuracy_score


class NB():
    
    def fit(self, df, y):
        """
        Fit the Naive Bayes classifier by counting attribute-class co-occurrences.

        This method scans all training examples once and builds two internal
        dictionaries:

        1. event_count_dict:
           - Key: (event_str, label), where event_str is the string
                  "attr=attr_val", e.g. "Outlook=Sunny".
           - Value: integer count of how many times this attribute value was
                    observed together with the given class label in the training data.

        2. prior_count_dict:
           - Key: class label (one of the values in y).
           - Value: integer count of how many times this label appears in y.

        It also stores the attribute names and the total number of training
        examples, which are later used for prediction.

        Parameters
        ----------
        df : pandas.DataFrame
            Training feature matrix. Each row represents one training example,
            and each column represents one attribute (feature). Attribute values
            should be categorical or discretized numeric values that can be
            compared with equality, for example strings or small integers.

        y : array-like (e.g. pandas.Series, list, numpy.ndarray)
            One-dimensional collection of class labels for each training example.
            It must have the same length as the number of rows in df; that is,
            len(y) must equal df.shape[0].

        After calling this method, the following attributes are created/updated:
        ------------------------------------------------------------------------
        self.event_count_dict : dict
            Maps (event_str, label) -> count, where event_str has the form
            "attr=attr_val".

        self.prior_count_dict : dict
            Maps label -> count (the number of training examples with that label).

        self.attrs : pandas.Index
            The column names of df, representing the attribute names.

        self.size : int
            Total number of training examples used to fit the model.

        Notes
        -----
        - This implementation uses simple frequency counts without standard Laplace smoothing.
        - It assumes df and y are aligned by row index (i.e. the i-th row of df
          corresponds to the i-th element of y).
        """
        self.event_count_dict = dict()
        self.prior_count_dict = dict()
        self.attrs = df.columns  # names of attributes
        self.size = 0  # number of observations
        
        # Update count of individual observations
        for attr in self.attrs:
            for attr_val, label in zip(df[attr], y):
                event = '{}={}'.format(attr, attr_val)
                if (event, label) in self.event_count_dict:
                    self.event_count_dict[(event, label)] += 1
                else:
                    self.event_count_dict[(event, label)] = 1
                    
        # Update count of class prior     
        for label in y:
            self.size += 1
            if label in self.prior_count_dict:
                self.prior_count_dict[label] += 1
            else:
                self.prior_count_dict[label] = 1

    def conditional_proba(self, attr, attr_val, label):
        """
        The conditional probability is estimated using the frequency counts
        collected during fit():
            P(attr = attr_val | label) =
                count(attr = attr_val, label) / count(label)

        If the combination (attr = attr_val, label) has never been seen in the
        training data, this method returns 0.0001 to avoid zero-probability
        underflow in the joint product.

        Parameters
        ----------
        attr : str
            Name of the attribute (must be one of the columns seen during fit).

        attr_val : object
            Value of the attribute for which we want the conditional probability.
            This should match the type of the values observed in the training
            DataFrame, for example a string, integer, etc.

        label : object
            Class label for the conditioning event. It must be a label that
            appeared in the training labels y passed to fit().

        Returns
        -------
        conditional_proba : float
            The estimated conditional probability P(attr = attr_val | label).
            - Returns 0.0001 if the event (attr = attr_val, label) was never
              observed in the training data.
            - Returns count(attr = attr_val, label) / count(label) otherwise.

        Notes
        -----
        - This implementation assumes that fit() has already been called, so
          that self.event_count_dict and self.prior_count_dict are available.
        """
        conditional_proba = None
        # TODO ++insert your code below++ to complete the definition of function
        event = '{}={}'.format(attr, attr_val)
        # If the (event, label) pair was never seen, return a small smoothing value
        if (event, label) not in self.event_count_dict:
            return 0.0001
        # P(attr = attr_val | label) = count(attr=attr_val, label) / count(label)
        conditional_proba = self.event_count_dict[(event, label)] / self.prior_count_dict[label]
        return conditional_proba
    
    def predict_proba(self, X):
        """
        Predict class labels and unnormalized posterior probabilities for a set 
        of examples using the Naive Bayes model.
        
        For each example (feature vector) in X, this method computes the
        unnormalized posterior (joint probability) of each possible class label 
        using the Naive Bayes assumption that attributes are conditionally 
        independent given the class:
            score(label) = P(label) * prod_i P(attr_i = val_i | label)
        
        where P(label) = count(label) / self.size.
        
        The predicted result for each example is a tuple (pred_label, max_proba),
        corresponding to the class label with the highest computed score and 
        its score value.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) (e.g., numpy.ndarray, list of lists)
            2D feature matrix of examples to classify (do NOT pass a DataFrame directly,
            use `df.values` instead).
        
        Returns
        -------
        results : list of tuple
            A list of length M where each element is (pred_label, max_proba),
            e.g., [('Yes', 0.0282), ('No', 0.0154), ...].
        
        Notes
        -----
        - This method assumes that fit() has already been called, so that
          self.prior_count_dict, self.event_count_dict, self.size, and
          self.attrs are initialized.
        - Use the function "conditional_proba()" defined above to compute the
          conditional probability of each event.
        - zip() function will be helpful for pairing attribute names with feature values.
        """
        results = []
        for vec in X:
            # TODO ++insert your code below++ to complete the definition of function
            scores = {}
            for label, label_count in self.prior_count_dict.items():
                # Prior probability: P(label)
                prior = label_count / self.size
                # Multiply by each conditional probability (Naive Bayes independence assumption)
                likelihood = 1.0
                for attr, attr_val in zip(self.attrs, vec):
                    likelihood *= self.conditional_proba(attr, attr_val, label)
                scores[label] = prior * likelihood
            # Choose the label with the highest score
            pred_label = max(scores, key=lambda lbl: scores[lbl])
            max_proba = scores[pred_label]
            results.append((pred_label, max_proba))
            
        return results


if __name__ == "__main__":
    # ====== Application of defined NB model ======
    df = pd.read_csv('./data/golf.csv')
    X = df.drop(columns=['Play'])
    y = df['Play'] 
    
    print("\nBefore feature engineering:")
    print(X) 
    
    kbd = KBinsDiscretizer(n_bins=3, encode='ordinal')
    X[['Temperature', 'Humidity']] = kbd.fit_transform(X[['Temperature', 'Humidity']])
    print("\nAfter feature engineering:")
    print(X)   
    
    clf = NB()      
    clf.fit(X, y)  

    # TODO ++insert
    # Apply the trained NB model to answer Q1-1, Q1-2, Q1-3
    results = clf.predict_proba(X.values)
    pred_labels = [r[0] for r in results]
    
    # Q1-1: Training accuracy
    train_acc = accuracy_score(y, pred_labels)
    print("\nQ1-1: Training accuracy = {:.4f}".format(train_acc))
    
    # Q1-2 & Q1-3: Prediction for the 8th example (index 7, 0-based)
    example_8_result = results[7]
    print("Q1-2: Predicted label for 8th example = {}".format(example_8_result[0]))
    print("Q1-3: Likelihood/probability for 8th example = {:.4f}".format(example_8_result[1]))
