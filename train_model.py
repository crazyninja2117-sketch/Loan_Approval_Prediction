import pandas as pd
import pickle

from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("loan.csv")

# Features
X = data.drop("Loan_Status", axis=1)

# Target
y = data["Loan_Status"]

# Model
model = LogisticRegression()

# Train
model.fit(X, y)

# Save model
pickle.dump(model, open("loan_model.pkl", "wb"))

print("Model Saved Successfully!")