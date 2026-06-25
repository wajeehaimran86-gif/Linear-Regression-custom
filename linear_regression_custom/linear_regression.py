import numpy as np


class LinearRegressionCustom:

    def __init__(self, learning_rate=0.01, epochs=1000):

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0.0

        self.loss_history = []


    def initialize_parameters(self, n_features):
        """
        Initialize weights and bias
        """

        self.weights = np.zeros(n_features)
        self.bias = 0


    def predict(self, X):
        """
        Predict output values
        """

        return np.dot(X, self.weights) + self.bias


    def compute_loss(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def fit(self, X, y):
        """
        Train the model using Gradient Descent
        """

        n_samples, n_features = X.shape

        self.initialize_parameters(n_features)

        for epoch in range(self.epochs):

            # Step 1: Predictions
            y_pred = self.predict(X)

            # Step 2: Error
            error = y_pred - y

            # Step 3: Calculate Gradients
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Step 4: Update Parameters
            self.weights = self.weights - self.learning_rate * dw
            self.bias = self.bias - self.learning_rate * db

            # Step 5: Calculate Loss
            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)

            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs} | Loss = {loss:.4f}")