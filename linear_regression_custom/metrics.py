import numpy as np


def mean_absolute_error(y_true, y_pred):
    """
    Calculate Mean Absolute Error (MAE)
    """
    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true, y_pred):
    """
    Calculate Mean Squared Error (MSE)
    """
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    """
    Calculate Root Mean Squared Error (RMSE)
    """
    mse = mean_squared_error(y_true, y_pred)
    return np.sqrt(mse)


def r2_score(y_true, y_pred):
    """
    Calculate R² Score
    """

    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)

    ss_residual = np.sum((y_true - y_pred) ** 2)

    r2 = 1 - (ss_residual / ss_total)

    return r2