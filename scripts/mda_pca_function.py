import pandas as pd
import numpy as np
import sklearn
from numpy.linalg import eig
from sklearn.model_selection import train_test_split

def pca(train_df):
    """
    Gives the Principle Components.

    :train_df: numpy 2D array, data to reduce the dimensionality.

    :return: numpy 2D array, Soreted eigen vectors.
    :return: numpy 2D array, varience captured by components.
    """

    #computing the covarience matrix
    covarience_mat = np.cov(train_df, rowvar=False)
    print(covarience_mat.shape)
    #computing eigen values and eigen vectors
    eigen_val, eigen_vec = eig(covarience_mat)
    index = np.argsort(eigen_val)[::-1]
    #sorting the eigen values
    sorted_eigen_val = eigen_val[index]
    varience_captured = sorted_eigen_val/np.sum(sorted_eigen_val)
    #sort the eigenvectors according to index
    sorted_eigen_vec = eigen_vec[:,index]
    #selecting the 70 components
    
    # principle_comp = sorted_eigen_vec[:,0:principle_components]
    # principle_comp.shape 

    return  sorted_eigen_vec, varience_captured




def mda(X_train, comp):
    # Ensure all feature columns (except last label column) are numeric
    X_features = X_train.iloc[:, 1:-1].apply(pd.to_numeric)
    y_labels = X_train.iloc[:, -1].values
    K = len(np.unique(y_labels))

    # Store per-class data and means
    data = []
    means = []
    for k in range(K):
        class_data = X_features[y_labels == k].values
        data.append(class_data)
        means.append(np.mean(class_data, axis=0))
    M = means

    # Initialize Sw with correct shape (n_features x n_features)
    n_features = X_features.shape[1]
    Sw = np.zeros((n_features, n_features))

    for k in range(K):
        diff = data[k] - M[k]
        Sw += np.dot(diff.T, diff)

    # Between-class scatter
    overall_mean = np.mean(X_features.values, axis=0)
    S_b = np.zeros((n_features, n_features))
    for c in range(K):
        n_c = data[c].shape[0]
        mean_diff = (M[c] - overall_mean).reshape(-1, 1)
        S_b += n_c * np.dot(mean_diff, mean_diff.T)

    # Eigen decomposition
    S_w_inv = np.linalg.pinv(Sw)  # use pinv for stability
    eigvals, eigvecs = np.linalg.eig(np.dot(S_w_inv, S_b))

    # Sort eigenvectors by descending eigenvalues
    index = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, index]

    # Select top 'comp' components
    components = eigvecs[:, :comp]

    return components