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

# Reduce sentiment threshold to ±0.5 to keep more data
filtered_df = df[(df["Pretrained_Sentiment_Score"].abs() >= 0.5) | (df["Finetuned_Sentiment_Score"].abs() >= 0.5)].copy()

# Apply 3-day rolling average instead of lagging
filtered_df["Pretrained_Sentiment_Rolling"] = filtered_df["Pretrained_Sentiment_Score"].rolling(window=3, min_periods=1).mean()
filtered_df["Finetuned_Sentiment_Rolling"] = filtered_df["Finetuned_Sentiment_Score"].rolling(window=3, min_periods=1).mean()

# Print dataset sizes
print(f"📊 Original dataset size: {len(df)} rows")
print(f"📉 Filtered sentiment dataset size: {len(filtered_df)} rows")

# Ensure enough data exists for correlation analysis
if len(filtered_df) < 30:
    raise ValueError("❌ Not enough valid data points for correlation analysis!")

# Compute correlation
correlation_results = filtered_df[[
    "Pretrained_Sentiment_Rolling",
    "Finetuned_Sentiment_Rolling",
    "Return"
]].corr()

# Compute R2 score using Linear Regression
X = filtered_df[["Pretrained_Sentiment_Rolling", "Finetuned_Sentiment_Rolling"]]
y = filtered_df["Return"]

# Ensure no NaN values before fitting the model
if X.isnull().values.any() or y.isnull().values.any():
    print("⚠️ Warning: NaN values detected. Dropping rows with NaNs.")
    filtered_df.dropna(inplace=True)
    X = filtered_df[["Pretrained_Sentiment_Rolling", "Finetuned_Sentiment_Rolling"]]
    y = filtered_df["Return"]

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)

# Save correlation and R2 results
correlation_results.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/rolling_sentiment_forex_correlation.csv")

print("✅ Correlation analysis using rolling sentiment saved to 'rolling_sentiment_forex_correlation.csv'.")
print(correlation_results)
print(f"📈 R2 Score: {r2:.6f}")
