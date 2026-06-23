import argparse
import os
import pandas as pd

from preprocessing import (
    load_data,
    handle_missing_values,
    split_features_target,
    train_test_split_custom,
    StandardScalerCustom
)

from linear_regression import LinearRegressionCustom
from plot import plot_results

from metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True,
                        help="Path of CSV dataset")

    parser.add_argument("--target", required=True,
                        help="Target column name")

    parser.add_argument("--epochs", type=int, default=1000)

    parser.add_argument("--lr", type=float, default=0.01)

    args = parser.parse_args()

    # -------------------------------
    # Load Dataset
    # -------------------------------
    data = load_data(args.data)

    print("=" * 50)
    print("CUSTOM LINEAR REGRESSION")
    print("=" * 50)

    print(f"\nRows Loaded    : {data.shape[0]}")
    print(f"Columns Loaded : {data.shape[1]}")

    # -------------------------------
    # Missing Values
    # -------------------------------
    data = handle_missing_values(data)

    # -------------------------------
    # Features & Target
    # -------------------------------
    X, y = split_features_target(data, args.target)

    print("\nInput Features:")
    for column in data.columns:
        if column != args.target:
            print("-", column)

    print("\nTarget Column:")
    print(args.target)

    # -------------------------------
    # Train Test Split
    # -------------------------------
    X_train, X_test, y_train, y_test = train_test_split_custom(X, y)

    print("\nTraining Samples :", len(X_train))
    print("Testing Samples  :", len(X_test))

    # -------------------------------
    # Feature Scaling
    # -------------------------------
    scaler = StandardScalerCustom()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # -------------------------------
    # Model
    # -------------------------------
    model = LinearRegressionCustom(
        learning_rate=args.lr,
        epochs=args.epochs
    )

    model.fit(X_train, y_train)

    # -------------------------------
    # Prediction
    # -------------------------------
    predictions = model.predict(X_test)

    # -------------------------------
    # Plot Results (FIXED)
    # -------------------------------
    plot_results(y_test, predictions)

    # -------------------------------
    # Metrics
    # -------------------------------
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 50)
    print("MODEL RESULTS")
    print("=" * 50)

    print("\nWeights:")
    print(model.weights)

    print("\nBias:")
    print(model.bias)

    print("\nMAE :", round(mae, 4))
    print("MSE :", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2  :", round(r2, 4))

    # -------------------------------
    # Save Predictions
    # -------------------------------
    os.makedirs("outputs", exist_ok=True)

    prediction_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    })

    output_path = "outputs/predictions.csv"
    prediction_df.to_csv(output_path, index=False)

    print("\nPredictions saved to:")
    print(output_path)


if __name__ == "__main__":
    main()