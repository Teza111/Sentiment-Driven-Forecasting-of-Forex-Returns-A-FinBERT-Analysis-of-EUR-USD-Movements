import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, precision_score, mean_absolute_error, r2_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# === Step 1: Load Data ===
df = pd.read_csv("Filtered___Aggregated_Forex_Sentiment.csv", parse_dates=["Date"])
df.rename(columns={"Date": "date", "Sentiment_Score": "sentiment"}, inplace=True)
df = df.sort_values("date").copy()

# === Step 2: Thursday Filtering ===
df_thursday = df[df['date'].dt.dayofweek == 3].copy()

# === Step 3: Calculate 5-Day Forward Return ===
df_thursday["return_5d"] = df_thursday["Close"].shift(-5) / df_thursday["Close"] - 1
df_thursday["return_5d"] *= 100
df_thursday.dropna(subset=["return_5d"], inplace=True)

# === Step 4: Strong Sentiment Filtering (|score| >= 0.3) ===
df_strong = df_thursday[abs(df_thursday["sentiment"]) >= 0.3].copy()

# === Step 5: Linear Regression Model ===
X = df_strong[["sentiment"]].values
y = df_strong["return_5d"].values
model = LinearRegression().fit(X, y)
df_strong["predicted_return"] = model.predict(X)

correlation, _ = pearsonr(df_strong["sentiment"], df_strong["return_5d"])
print("Correlation with 5-Day Return:", round(correlation, 4))

# === Step 6: Label Directions ===
df_strong["actual_direction"] = df_strong["return_5d"].apply(lambda x: "positive" if x > 0.1 else "negative" if x < -0.1 else "neutral")
df_strong["predicted_direction"] = df_strong["predicted_return"].apply(lambda x: "positive" if x > 0.1 else "negative" if x < -0.1 else "neutral")
df_eval = df_strong[(df_strong["actual_direction"] != "neutral") & (df_strong["predicted_direction"] != "neutral")].copy()

# === Step 7: Evaluation Metrics ===
accuracy = accuracy_score(df_eval["actual_direction"], df_eval["predicted_direction"]) * 100
precision = precision_score(df_eval["actual_direction"], df_eval["predicted_direction"], average='macro') * 100
mae = mean_absolute_error(df_strong["return_5d"], df_strong["predicted_return"])
r2 = r2_score(df_strong["return_5d"], df_strong["predicted_return"])

# === Step 8: Print Results ===
print("Accuracy: {:.2f}%".format(accuracy))
print("Precision: {:.2f}%".format(precision))
print("MAE: {:.2f}%".format(mae))
print("R²: {:.4f}".format(r2))

# === Step 9: Save Output ===
df_strong.to_csv("Strong_Thursday_Regression_Evaluation.csv", index=False)
