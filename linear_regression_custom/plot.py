import matplotlib.pyplot as plt

def plot_results(X, y, y_pred):

    plt.scatter(X, y, color='blue', label='Actual Data')
    plt.plot(X, y_pred, color='red', label='Predicted Line')

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Linear Regression Result")
    plt.legend()
    plt.grid(True)

    plt.show()