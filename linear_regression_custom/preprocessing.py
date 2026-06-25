
import pandas as pd
import numpy as np


def load_data(file_path):
    """
    Load CSV file
    """
    data = pd.read_csv(file_path)
    return data


def handle_missing_values(data):
    """
    Fill missing numeric values with column mean
    """
    numeric_columns = data.select_dtypes(include=[np.number]).columns

    for column in numeric_columns:
        mean_value = data[column].mean()
        data[column] = data[column].fillna(mean_value)

    return data


def split_features_target(data, target_column):
    """
    Separate features (X) and target (y)
    """
    X = data.drop(columns=[target_column]).values
    y = data[target_column].values

    return X, y


def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    """
    Manual Train Test Split (80/20)
    """

    np.random.seed(random_state)

    indices = np.arange(len(X))
    np.random.shuffle(indices)

    test_count = int(len(X) * test_size)

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


class StandardScalerCustom:
    """
    Manual Standard Scaler
    """

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X):

        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        # avoid divide by zero
        self.std[self.std == 0] = 1

    def transform(self, X):

        return (X - self.mean) / self.std

    def fit_transform(self, X):

        self.fit(X)
        return self.transform(X)  
