"""
Created on Sun Oct 25 00:35:06 2026

@author: Neal

Complete the code to assess the sensitivity to outliers of the following three models:
    1. "Plain Logistic Regression" model without any penalty, trained on the 2-D features provided.
    2. "Plain Logistic Regression" model without any penalty, trained on the extended 3-D features.
    3. "LinearSVC" model with "max_iter"=1000000 and dual=True, trained on the extended 3-D features.

Note:
    1. Start with the provided 2-D binary classification training data (X_clean, Y_clean) 
       using 'sepal width (cm)' and 'petal width (cm)' from the IRIS dataset.
       In addition, create an outlier version of training data (X_outlier, Y_outlier) by appending one added outlier ([4, 0.7], 1).
    2. Extend X_clean and X_outlier to 3-D features by adding the square of 'sepal width (cm)',
       and train the Plain Logistic Regression and LinearSVC models on the extended 3-D features.
    3. Refer to and modify the existing function plot_mesh_labels() to create a new function 
       plot_mesh_labels_3d() that plots the decision boundary of the model trained on the extended 
       3-D features while using 2-D display coordinates ('sepal width (cm)' and 'petal width (cm)').
    4. Visualize the results of each model using a 1x2 subplot layout comparing the models trained on the training data "without" vs "with" outliers:
       1) Use plot_mesh_labels() / plot_mesh_labels_3d() to plot the decision boundary mesh.
       2) Plot the true labels of the training examples.
       3) Highlight the outlier explicitly when training data includes outliers.
       4) Mark any prediction errors with an 'x'.
    5. The title of each plot should indicate the model name, feature dimensions, outlier condition, 
       and student ID formatted as:
       f"Decision boundary of a {model} trained on {x}-D features {with/without} outliers by {stu_id}".
    6. Set random_state=0 for all models where applicable.

Hint: Consider using np.c_ for feature extension and np.vstack for appending data.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC    

def plot_mesh_labels(ax, model, x_min, x_max, y_min, y_max, x_label, y_label, step=0.01):
    """Plot the labels of points predicted by model in the mesh area on a given axis."""
    # np.meshgrid creates two 2-D coordinate arrays: xx contains the x-value of
    # every grid point and yy contains the matching y-value.
    # np.arange(start, stop, step) generates evenly spaced coordinates.
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step), np.arange(y_min, y_max, step))
    
    # xx.ravel() flattens the 2-D grid into a 1-D sequence of x coordinates.
    # np.c_[...] concatenates columns, producing one (x, y) row per grid point.
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    mesh_labels = model.predict(mesh_points)
    mesh_labels_array = mesh_labels.reshape(xx.shape)

    ax.pcolormesh(xx, yy, mesh_labels_array, cmap=plt.cm.RdYlBu, shading='auto')
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    
# points in 2-D mesh grid, predict the class label for each point using the provided model, and then visualize the decision boundary by coloring the regions according to the predicted labels. The function also sets the axis limits and labels for clarity.
# this function generates a 2-D mesh grid of points, predicts the class label for each point using the provided model, and then visualizes the decision boundary by coloring the regions according to the predicted labels. The function also sets the axis limits and labels for clarity.    
def plot_mesh_labels_3d(ax, model, x_min, x_max, y_min, y_max, x_label, y_label, step=0.01):
    """Plot the labels of points predicted by 3-D model using 2-D mesh coordinates + squared sepal width."""
    #TODO ++insert your code here++ to complete the function definition 
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step), np.arange(y_min, y_max, step))

    # Build the 2-D display coordinates exactly as in plot_mesh_labels.
    mesh_2d = np.c_[xx.ravel(), yy.ravel()] # （）【1，2，3，4】-》【1，3】，【2，4】

    # Third feature = square of the first feature (sepal width).
    sepal_width_squared = mesh_2d[:, 0] ** 2

    # Append the squared feature as a third column, giving the model the same
    # 3-D input shape it saw during training.
    mesh_points = np.c_[mesh_2d, sepal_width_squared]

    # Predict the class of every 3-D mesh point and reshape for plotting.
    mesh_labels = model.predict(mesh_points)
    mesh_labels_array = mesh_labels.reshape(xx.shape)

    # Draw the coloured decision regions and configure the axes.
    ax.pcolormesh(xx, yy, mesh_labels_array, cmap=plt.cm.RdYlBu, shading='auto')
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
# 3d draw in 2d-dimension, not a stright line, but a curve, because the third dimension is the square of the first dimension.

STU_ID = "Xinling Wang 226040387"

# Load data
iris = load_iris()

# We only consider binary class classification problem (first 100 examples)
# and 2-d feature, i.e., 'sepal width (cm)' and 'petal width (cm)'.
X_clean = iris.data[:100, [1, 3]]
Y_clean = iris.target[:100]

# Create a copy for outlier testing by appending one outlier as (([4, 0.7), 1) 
# to test the sensitivity
X_outlier =  np.vstack([X_clean, [4, 0.7]]) # a vertical stack of arrays, add a new row to the bottom of the array 
Y_outlier = np.append(Y_clean, [1,]) 


# Define the plot area, step size and axis labels
x_min = 0
x_max = X_clean[:, 0].max() + 0.5
y_min = 0
y_max = X_clean[:, 1].max() + 0.5
h = 0.01  # step size in the mesh
x_label = iris.feature_names[1]
y_label = iris.feature_names[3]

#TODO  ++insert/modify the code below++ 

X_clean_3d = np.c_[X_clean, X_clean[:, 0] ** 2]
X_outlier_3d = np.c_[X_outlier, X_outlier[:, 0] ** 2]

# each model, 2d/3d, each dimension, with/without
def run_experiment(model_name, dims, model_factory, plot_function,
                   X_train_clean, X_train_outlier,
                   X_raw_clean, X_raw_outlier,
                   filename):
    """Train one model type twice (without/with outlier) and draw a 1x2 figure.

    Parameters
    ----------
    model_name : logistic/linear Svc
    dims : 2,3
    model_factory : function: logistic regression/ linear svc
    plot_function : 2d/3d
    X_train_clean / X_train_outlier : Feature matrices used for fitting WITHOUT / WITH the outlier.
    X_raw_clean / X_raw_outlier :  used for scatter-plotting points.
    filename :  save the finished figure.

    Returns
    -------
    (model_clean, model_outlier)
        The two fitted models, later used to compare their coefficients.
    """
    # figsize=(12, 5) gives each of the two subplots enough horizontal room
    # for the long title text (model + dimensions + condition + student ID).
    fig, axes = plt.subplots(1, 2, figsize=(12, 5)) # 1 row, 2 column, two figures
    fitted_models = []

    # The loop runs twice: once(index=0) for the clean data(without), once(index=1) for outlier data.(with)
    # Tuple unpacking assigns each element to a meaningful variable name.
    for idx, (data_type, X_train, X_raw, Y) in enumerate([
        ("without", X_train_clean, X_raw_clean, Y_clean),
        ("with",    X_train_outlier, X_raw_outlier, Y_outlier)
    ]):
        # Build and fit a brand-new model for this condition.
        model = model_factory()
        model.fit(X_train, Y)

        # Predictions on the TRAINING data; ans calculate error
        Y_pred = model.predict(X_train)
        error_mask = (Y != Y_pred)
        X_err = X_raw[error_mask]

        print(f"[{model_name} {dims}D ({data_type} outliers)] "
              f"training errors: {int(np.sum(error_mask))} / {len(Y)}")

        # 1) plot 2d/3d, axes[idx], which figure(left/right), 
        # it generate predicted color

        plot_function(axes[idx], model, x_min, x_max, y_min, y_max,
                      x_label, y_label, h)

        # 2) Scatter the true labels of the training examples. 
        #  c=Y colours points by class, scatter point color represents true label; edgecolor='k' adds a thin black outline.
        axes[idx].scatter(X_raw[:, 0], X_raw[:, 1], c=Y,
                          cmap=plt.cm.RdYlBu, edgecolor='k', linewidth=0.5)

        # 3) Highlight the appended outlier (last row) with a magenta circle.
        if data_type == "with":
            axes[idx].scatter(X_raw[-1, 0], X_raw[-1, 1], # last row, the outlier, 0 is x coordinate, 1 is y coordinate
                              marker='o', s=150, facecolors='none',
                              edgecolors='magenta', linewidth=2,
                              label='Outlier')

        # 4) Mark prediction errors with black 'x' markers.
        if len(X_err) > 0:
            axes[idx].scatter(X_err[:, 0], X_err[:, 1], # coordinates of the error points
                              marker='x', c='k', s=80, label='Errors')

        # 5) Title 
        axes[idx].set_title(
            f"Decision boundary of a {model_name} trained on {dims}-D features "
            f"{data_type} outliers by {STU_ID}",
            fontsize=6.5
        )
        axes[idx].axis("tight")

        # Show a legend only when at least one labelled artist was added.
        if data_type == "with":
            axes[idx].legend(loc='upper right')

        fitted_models.append(model)

    # Adjust spacing, save the figure to disk, and display it.
    plt.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.show()

    return fitted_models[0], fitted_models[1] # return the two fitted models, later used to compare their coefficients.


# ======================================================================
# Q4-1: Plain Logistic Regression (NO penalty) trained on 2-D features.
# ======================================================================
lr2d_clean, lr2d_outlier = run_experiment(
    model_name="Plain Logistic Regression", dims=2,
    model_factory=lambda: LogisticRegression(penalty=None, random_state=0,
                                             max_iter=10000),
    plot_function=plot_mesh_labels,
    X_train_clean=X_clean, X_train_outlier=X_outlier,
    X_raw_clean=X_clean, X_raw_outlier=X_outlier,
    filename="Q4-1_LR_2D.png"
)

# ======================================================================
# Q4-2: Plain Logistic Regression (NO penalty) trained on 3-D features.
# ======================================================================
lr3d_clean, lr3d_outlier = run_experiment(
    model_name="Plain Logistic Regression", dims=3,
    model_factory=lambda: LogisticRegression(penalty=None, random_state=0,
                                             max_iter=10000),
    plot_function=plot_mesh_labels_3d,
    X_train_clean=X_clean_3d, X_train_outlier=X_outlier_3d,
    X_raw_clean=X_clean, X_raw_outlier=X_outlier,
    filename="Q4-2_LR_3D.png"
)

# ======================================================================
# Q4-3: LinearSVC trained on the extended 3-D features.
# max_iter=1000000 gives the solver enough iterations to converge;
# dual=True uses the dual formulation, as required by the assignment.
# ======================================================================
svc_clean, svc_outlier = run_experiment(
    model_name="LinearSVC", dims=3,
    model_factory=lambda: LinearSVC(max_iter=1000000, dual=True, random_state=0),
    plot_function=plot_mesh_labels_3d,
    X_train_clean=X_clean_3d, X_train_outlier=X_outlier_3d,
    X_raw_clean=X_clean, X_raw_outlier=X_outlier,
    filename="Q4-3_LinearSVC_3D.png"
)


# ----------------------------------------------------------------------
# Quantitative outlier-sensitivity comparison used to answer Q4-4/Q4-5.
# We measure how much the learned coefficients move after adding one outlier.
# A larger coefficient shift means the decision boundary is more sensitive.
# ----------------------------------------------------------------------
def coefficient_change(clean_model, outlier_model):
    """Return the Euclidean norm of (coef_with_outlier - coef_without)."""
    # model.coef_ is a 2-D array of shape (n_classes, n_features) for binary
    # classification; .ravel() flattens it so subtraction is element-wise.
    # model.intercept_ is the learned bias term.
    delta_coef = outlier_model.coef_.ravel() - clean_model.coef_.ravel()
    delta_intercept = outlier_model.intercept_.ravel() - clean_model.intercept_.ravel()
    return float(np.linalg.norm(delta_coef)), float(np.linalg.norm(delta_intercept))


lr2d_shift = coefficient_change(lr2d_clean, lr2d_outlier)
lr3d_shift = coefficient_change(lr3d_clean, lr3d_outlier)
svc_shift = coefficient_change(svc_clean, svc_outlier)

print("\n" + "=" * 70)
print("Coefficient changes caused by adding ONE outlier")
print("=" * 70)
print(f"LR 2-D     : ||delta coef||={lr2d_shift[0]:.6f}, "
      f"||delta intercept||={lr2d_shift[1]:.6f}")
print(f"LR 3-D     : ||delta coef||={lr3d_shift[0]:.6f}, "
      f"||delta intercept||={lr3d_shift[1]:.6f}")
print(f"LinearSVC 3-D: ||delta coef||={svc_shift[0]:.6f}, "
      f"||delta intercept||={svc_shift[1]:.6f}")


def mesh_flip_fraction(clean_model, outlier_model, dims, step=0.02):
    """Fraction of display-grid points whose predicted class changes.

    This is an intuitive measure of how much the visible decision boundary
    moves after adding the outlier.  A larger fraction means the model is
    more sensitive (the boundary sweeps across more of the plot area).
    """
    # Build the same 2-D display grid used by the plots.
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step),
                         np.arange(y_min, y_max, step))
    mesh_2d = np.c_[xx.ravel(), yy.ravel()]

    # Add the squared-sepal-width column only for models trained on 3 features.
    if dims == 3:
        mesh = np.c_[mesh_2d, mesh_2d[:, 0] ** 2]
    else:
        mesh = mesh_2d

    # Compare the class predicted by the clean model with the class predicted
    # by the model that saw the outlier.  np.mean over a Boolean array gives
    # the fraction of changed labels.
    clean_pred = clean_model.predict(mesh)
    outlier_pred = outlier_model.predict(mesh)
    return float(np.mean(clean_pred != outlier_pred))


# Compute the visible decision-boundary movement for all three experiments.
flip_lr2d = mesh_flip_fraction(lr2d_clean, lr2d_outlier, dims=2)
flip_lr3d = mesh_flip_fraction(lr3d_clean, lr3d_outlier, dims=3)
flip_svc = mesh_flip_fraction(svc_clean, svc_outlier, dims=3)

print("\n" + "=" * 70)
print("Fraction of display-grid predictions that FLIP after adding the outlier")
print("(larger value = decision boundary moves more = more sensitive)")
print("=" * 70)
print(f"LR 2-D      : {flip_lr2d:.4f}")
print(f"LR 3-D      : {flip_lr3d:.4f}")
print(f"LinearSVC 3-D: {flip_svc:.4f}")






