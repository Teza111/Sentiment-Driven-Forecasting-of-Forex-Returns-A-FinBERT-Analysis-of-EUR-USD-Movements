import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load merged dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/merged_sentiment_forex.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Convert sentiment labels to numeric values
sentiment_mapping = {"negative": -1, "neutral": 0, "positive": 1}
df["Pretrained_Sentiment_Score"] = df["Pretrained_Sentiment"].map(sentiment_mapping)
df["Finetuned_Sentiment_Score"] = df["Finetuned_Sentiment"].map(sentiment_mapping)

# Compute daily Forex returns if not already present
if "Return" not in df.columns:
    df["Return"] = df["Close"].pct_change()

# Filter for strong sentiment threshold (±0.9)
extreme_df = df[(df["Pretrained_Sentiment_Score"].abs() >= 0.5) | (df["Finetuned_Sentiment_Score"].abs() >= 0.5)].copy()

# Print dataset sizes
print(f"📊 Original dataset size: {len(df)} rows")
print(f"📉 Strong sentiment dataset size (before lagging): {len(extreme_df)} rows")

# Reduce lag period to 1 day to avoid excessive data loss
lags = [1]  # Only applying a 1-day lag

# Create lagged sentiment columns
for lag in lags:
    extreme_df[f"Pretrained_Sentiment_Lag_{lag}"] = extreme_df["Pretrained_Sentiment_Score"].shift(lag)
    extreme_df[f"Finetuned_Sentiment_Lag_{lag}"] = extreme_df["Finetuned_Sentiment_Score"].shift(lag)

# Drop NaN rows after shifting to prevent invalid regression
extreme_df.dropna(inplace=True)

# Print dataset size after lagging
print(f"📊 Strong sentiment dataset size (after lagging): {len(extreme_df)} rows")

# Ensure enough data exists for correlation analysis
if len(extreme_df) < 30:
    raise ValueError("❌ Not enough valid data points after lagging to compute correlation!")

# Compute correlation
correlation_results = extreme_df[[
    "Pretrained_Sentiment_Lag_1",
    "Finetuned_Sentiment_Lag_1",
    "Return"
]].corr()

# Compute R2 score using Linear Regression
X = extreme_df[["Pretrained_Sentiment_Lag_1", "Finetuned_Sentiment_Lag_1"]]
y = extreme_df["Return"]

# Ensure no NaN values before fitting the model
if X.isnull().values.any() or y.isnull().values.any():
    print("⚠️ Warning: NaN values detected. Dropping rows with NaNs.")
    extreme_df = extreme_df.dropna()
    X = extreme_df[["Pretrained_Sentiment_Lag_1", "Finetuned_Sentiment_Lag_1"]]
    y = extreme_df["Return"]

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)

# Save correlation and R2 results
correlation_results.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/strong_sentiment_forex_correlation.csv")

print("✅ Correlation analysis for strong sentiment threshold saved to 'strong_sentiment_forex_correlation.csv'.")
print(correlation_results)
print(f"📈 R2 Score: {r2:.6f}")
