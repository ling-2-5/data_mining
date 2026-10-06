# -*- coding: utf-8 -*-
"""
Created on Sun Sep 27 11:43:42 2026

@author: Neal

Please review the "Telco Customer Churn" dataset using the following files:
    - Data file: "Telco-Customer-Churn.csv"; and
    - Documentation: "readme_Telco-Customer-Churn.md"
    
After reviewing the dataset, please complete the following EDA guided data cleansing steps:
    1. Load the dataset and identify missing values in the `TotalCharges` column.
    2. For customers with a tenure of 0, fill missing values in `TotalCharges` with 0.0.
    3. Create a Pearson correlation matrix visualization for the following three features:
        ('tenure', 'MonthlyCharges', 'TotalCharges')
    

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# TODO-1 : Load dataset and identify missing values in columnn `TotalCharges` 
df_raw = pd.read_csv("./data/Telco-Customer-Churn.csv")
print(df_raw.info())
print('=' * 50)
print('Q3-1:Missing values in TotalCharges:', df_raw['TotalCharges'].isna().sum())

#TODO ++insert your code here++ to answer Q3-1, Q3-2 and Q3-3
#q3-2
print('=' * 50)
df=df_raw.copy()
df.loc[df_raw['tenure'] == 0, 'TotalCharges'] = 0.0
print('Q3-2:Missing values in TotalCharges (without tenure=0):', df['TotalCharges'].isna().sum())

#q3-3
print('=' * 50)
corr_matrix = df[['tenure', 'MonthlyCharges', 'TotalCharges']].corr() # default method is Pearson
plt.figure(figsize=(6, 5))
sns.heatmap(
    corr_matrix, 
    annot=True,          # Displays numeric values inside cells
    fmt='.2f',           # Formats numbers to 2 decimal places
    cmap='coolwarm',     # Color gradient (blue = negative, red = positive)
    vmin=-1, vmax=1,     # Keeps colorbar scaled between -1 and 1
    linewidths=0.5,      # Adds spacing between grid cells
    cbar=True
)
plt.title('Pearson Correlation Matrix')
plt.tight_layout()
plt.show()