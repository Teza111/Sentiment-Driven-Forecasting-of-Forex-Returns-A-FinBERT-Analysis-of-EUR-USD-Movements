
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, accuracy_score, precision_score, r2_score
from scipy.stats import pearsonr

# === Load Data ===
df = pd.read_csv("Filtered___Aggregated_Forex_Sentiment.csv", parse_dates=['Date'])

# === Clean and filter ===
df = df[['Date', 'Sentiment_Score', 'Return']].dropna()
df = df[df['Date'].dt.dayofweek == 3]  # Thursday only
df = df[df['Sentiment_Score'].abs() >= 0.3]  # Strong sentiment

# === Split into train/test ===
train_df = df[(df['Date'] >= '2004-01-01') & (df['Date'] <= '2007-12-31')]
test_df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2014-12-31')]

# === Train model on 2004–2007 ===
model = LinearRegression()
X_train = train_df[['Sentiment_Score']]
y_train = train_df['Return']
model.fit(X_train, y_train)

# === Predict on 2011–2014 ===
X_test = test_df[['Sentiment_Score']]
y_test = test_df['Return']
y_pred = model.predict(X_test)

# === Classification setup ===
def classify(x):
    if x > 0.001:
        return 'positive'
    elif x < -0.001:
        return 'negative'
    else:
        return 'neutral'

y_true_cls = y_test.apply(classify)
y_pred_cls = pd.Series(y_pred, index=y_test.index).apply(classify)

# === Evaluation ===
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
accuracy = accuracy_score(y_true_cls, y_pred_cls)
precision = precision_score(y_true_cls, y_pred_cls, average='macro')
correlation, _ = pearsonr(y_test, y_pred)

# === Print results ===
print("Out-of-Sample Evaluation (Train: 2004–2007 → Test: 2011–2014):")
print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
print(f"Correlation with 5-Day Return: {correlation:.4f}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"MAE: {mae:.2f}")
print(f"R²: {r2:.4f}")
# === Optional: Save predictions for plotting
results_df = pd.DataFrame({
    "Date": test_df["Date"],
    "Sentiment_Score": X_test["Sentiment_Score"],
    "Actual_Return_5D": y_test,
    "Predicted_Return_5D": y_pred
})
results_df.to_csv("out_of_sample_predictions_strong.csv", index=False)
print("✅ Results saved to 'out_of_sample_predictions_strong.csv'")
