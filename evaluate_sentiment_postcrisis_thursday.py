import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, precision_score, mean_absolute_error, r2_score
from scipy.stats import pearsonr

df = pd.read_csv("Strong_Thursday_Regression_Evaluation.csv", parse_dates=["date"])

# Exclude 2007–2009 crisis
df = df[(df['date'] < '2007-01-01') | (df['date'] > '2009-12-31')].copy()

# Refit regression
X = df[["sentiment"]]
y = df["return_5d"]
model = LinearRegression().fit(X, y)
df["predicted_return"] = model.predict(X)

# Label directions
df["actual_direction"] = df["return_5d"].apply(lambda x: "positive" if x > 0.1 else "negative" if x < -0.1 else "neutral")
df["predicted_direction"] = df["predicted_return"].apply(lambda x: "positive" if x > 0.1 else "negative" if x < -0.1 else "neutral")

# Evaluate
df_eval = df[(df["actual_direction"] != "neutral") & (df["predicted_direction"] != "neutral")]
print("Accuracy:", round(accuracy_score(df_eval["actual_direction"], df_eval["predicted_direction"]) * 100, 2))
print("Precision:", round(precision_score(df_eval["actual_direction"], df_eval["predicted_direction"], average='macro') * 100, 2))
print("MAE:", round(mean_absolute_error(df['return_5d'], df['predicted_return']), 2))
print("R²:", round(r2_score(df['return_5d'], df['predicted_return']), 4))
print("Correlation:", round(pearsonr(df["sentiment"], df["return_5d"])[0], 4))
