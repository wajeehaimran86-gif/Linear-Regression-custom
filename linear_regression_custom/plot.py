import matplotlib.pyplot as plt

def plot_results(y_true, y_pred):

    plt.scatter(y_true, y_pred, color='blue', label='Predictions')

    # perfect line reference
    plt.plot([min(y_true), max(y_true)],
             [min(y_true), max(y_true)],
             color='red', label='Perfect Fit')

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Linear Regression Results")
    plt.legend()
    plt.grid(True)

    plt.show()