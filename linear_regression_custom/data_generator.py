import pandas as pd
import random

# Same random data every time
random.seed(42)

hours = []
scores = []

# Generate 100 student records
for i in range(100):
    study_hours = round(random.uniform(1, 10), 1)

    # Formula for score with small random noise
    score = (study_hours * 10) + random.randint(-5, 5)

    # Keep score between 0 and 100
    score = max(0, min(100, score))

    hours.append(study_hours)
    scores.append(score)

# Create DataFrame
data = pd.DataFrame({
    "Hours": hours,
    "Scores": scores
})

# Save CSV
data.to_csv("data/student_scores.csv", index=False)

print("Dataset generated successfully!")
print(data.head())