# Custom Linear Regression from Scratch

## Project Description

This project implements a **Linear Regression model from scratch** using Python without using any machine learning libraries such as Scikit-learn. The model is trained using **Gradient Descent** and evaluated using manually implemented evaluation metrics.

The dataset contains information about students' study habits and predicts their final exam scores.

---

## Project Structure

```
Linear-Regression-Custom/
│
├── data/
│   └── student_scores_10000_optimized.csv
│
├── outputs/
│   └── predictions.csv
│
├── preprocessing.py
├── linear_regression.py
├── metrics.py
├── main.py
├── data_generator.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Dataset Features

The dataset contains the following columns:

* study_hours_per_week
* attendance_percentage
* previous_test_score
* assignments_completed
* practice_questions_solved
* sleep_hours_per_day

### Target Variable

* final_exam_score

---

## Features Implemented

* Load dataset from CSV
* Handle missing values
* Custom Train-Test Split
* Custom Feature Scaling (Standardization)
* Linear Regression from Scratch
* Gradient Descent Optimization
* Manual Prediction
* Manual Performance Metrics

---

## Evaluation Metrics

The following metrics are implemented manually:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

---

## Libraries Used

* Python
* NumPy
* Pandas
* Matplotlib

---

## How to Run

Run the following command from the project directory:

```bash
python main.py --data data/student_scores_10000_optimized.csv --target final_exam_score --epochs 1000 --lr 0.01
```

---

## Output

After execution, the program:

* Loads the dataset
* Trains the Linear Regression model
* Predicts the test data
* Calculates evaluation metrics
* Saves predictions to:

```
outputs/predictions.csv
```

---

## Sample Results

```
MAE  : 2.3672
MSE  : 8.7081
RMSE : 2.9509
R²   : 0.9226
```

---

## Author

Submitted by:

**Name:** Wajeeha Imran
