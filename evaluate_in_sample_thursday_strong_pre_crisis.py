
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, accuracy_score, precision_score, r2_score
from scipy.stats import pearsonr

# === Configuration ===
CSV_PATH = 'final_sentiment_returns.csv'  # Change to your CSV filename
DATE_COLUMN = 'date'
SENTIMENT_COLUMN = 'Sentiment_Score'
RETURN_COLUMN = 'Return'
START_DATE = '2004-01-01'
END_DATE = '2007-12-31'

# === Load Data ===
df = pd.read_csv(CSV_PATH, parse_dates=[DATE_COLUMN])
df = df[[DATE_COLUMN, SENTIMENT_COLUMN, RETURN_COLUMN]].copy()
df = df.dropna(subset=[SENTIMENT_COLUMN, RETURN_COLUMN])

# === Filter: In-sample without financial crisis ===
mask = (df[DATE_COLUMN] >= START_DATE) & (df[DATE_COLUMN] <= END_DATE)
df_in_sample = df[mask].copy()

# === Regression Model ===
X = df_in_sample[[SENTIMENT_COLUMN]]
y = df_in_sample[RETURN_COLUMN]
model = LinearRegression().fit(X, y)
y_pred = model.predict(X)

# === Classification Based on Direction ===
threshold = 0.001  # 0.1%
y_class = np.where(y > threshold, 'positive', np.where(y < -threshold, 'negative', 'neutral'))
y_pred_class = np.where(y_pred > threshold, 'positive', np.where(y_pred < -threshold, 'negative', 'neutral'))

# === Evaluation Metrics ===
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)
accuracy = accuracy_score(y_class, y_pred_class)
precision = precision_score(y_class, y_pred_class, average='macro')
correlation, _ = pearsonr(y, y_pred)

# === Results ===
print("In-Sample Evaluation (2004–2007, Pre-Crisis):")
print(f"Number of Signals: {len(df_in_sample)}")
print(f"Correlation with 5-Day Return: {correlation:.4f}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"MAE: {mae:.2f}")
print(f"R²: {r2:.4f}")
