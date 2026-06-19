import numpy as np
from linear_regression import LinearRegressionCustom
from plot import plot_results

# Data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 5, 4, 5])

# Model
model = LinearRegressionCustom(learning_rate=0.01, epochs=1000)

# Train
model.fit(X, y)

# Predict
y_pred = model.predict(X)

# Plot
plot_results(X, y, y_pred)