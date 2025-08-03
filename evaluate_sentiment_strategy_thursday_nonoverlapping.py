import pandas as pd
from datetime import timedelta
from sklearn.metrics import accuracy_score, precision_score, mean_absolute_error, r2_score
from scipy.stats import pearsonr

# === Step 1: Load sentiment and forex datasets ===
sentiment_df = pd.read_csv("Filtered___Aggregated_Forex_Sentiment.csv", parse_dates=["date"])
forex_df = pd.read_csv("Merged_Forex_Sentiment_Data.csv", parse_dates=["Date"])
forex_df.rename(columns={"Date": "date"}, inplace=True)

# === Step 2: Filter only Thursday sentiment ===
sentiment_df = sentiment_df[sentiment_df['date'].dt.dayofweek == 3]  # 3 = Thursday

# === Step 3: Merge and align with 5-day future return ===
merged = pd.merge(sentiment_df, forex_df[['date', 'Close']], on='date', how='inner')
merged = merged.sort_values('date')
merged['return_5d'] = merged['Close'].shift(-5) / merged['Close'] - 1
merged['return_5d'] *= 100  # Convert to percentage

# === Step 4: Label return direction ===
merged['actual_direction'] = merged['return_5d'].apply(lambda x: 'positive' if x > 0.1 else 'negative' if x < -0.1 else 'neutral')

# === Step 5: Label predicted direction based on sentiment thresholds ===
merged['predicted_direction'] = merged['sentiment'].apply(lambda x: 'positive' if x > 0.05 else 'negative' if x < -0.05 else 'neutral')

# === Step 6: Evaluation ===
accuracy = accuracy_score(merged['actual_direction'], merged['predicted_direction']) * 100
precision = precision_score(merged['actual_direction'], merged['predicted_direction'], average='macro') * 100
mae = mean_absolute_error(merged['return_5d'], merged['sentiment'])  # approximation
r2 = r2_score(merged['return_5d'], merged['sentiment'])
corr, _ = pearsonr(merged['sentiment'], merged['return_5d'])

# === Step 7: Output results ===
print(f"✅ Thursday-Based Sentiment Strategy Results:")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision: {precision:.2f}%")
print(f"MAE: {mae:.2f}%")
print(f"R²: {r2:.4f}")
print(f"Correlation with 5-day return: {corr:.4f}")

# === Optional: Export merged result for plotting ===
merged.to_csv("Thursday_Sentiment_Evaluation.csv", index=False)
