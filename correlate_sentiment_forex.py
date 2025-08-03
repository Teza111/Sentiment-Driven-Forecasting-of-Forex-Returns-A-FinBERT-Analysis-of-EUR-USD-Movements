import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np

# Load fine-tuned Forex FinBERT model and tokenizer
model_path = "./finbert_finetuned_forex"
model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained(model_path)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Load the historical Forex news dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_related_news.csv"
df = pd.read_csv(file_path, parse_dates=["date"])

# Ensure the text column is correctly named and use only headlines
if "headline" not in df.columns:
    raise KeyError("❌ 'headline' column not found in dataset!")

# Define sentiment label mapping
sentiment_labels = {0: "negative", 1: "neutral", 2: "positive"}

def predict_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    prediction = torch.argmax(logits, dim=-1).item()
    return sentiment_labels[prediction]

# Apply sentiment prediction only on headlines
print("🔄 Predicting Sentiment for Forex Headlines using GPU (if available)...")
df["Finetuned_Sentiment"] = df["headline"].apply(predict_sentiment)

# Load Forex price data
forex_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data_fixed.csv"
forex_df = pd.read_csv(forex_file, parse_dates=["Date"])

# Ensure correct column names for merging
df = df.rename(columns={"date": "Date"})

# Map sentiment labels to numerical values
sentiment_mapping = {"negative": -1, "neutral": 0, "positive": 1}
df["Finetuned_Sentiment_Score"] = df["Finetuned_Sentiment"].map(sentiment_mapping)

# Aggregate daily sentiment scores (average for each day)
daily_sentiment = df.groupby("Date")["Finetuned_Sentiment_Score"].mean().reset_index()

# Ensure Forex data contains required columns
if "Return" not in forex_df.columns or "volatility" not in forex_df.columns:
    print("❌ Missing 'Return' or 'volatility' columns in Forex dataset! Calculating returns and volatility.")
    forex_df = forex_df.sort_values("Date")
    forex_df["Return"] = forex_df["Close"].pct_change() * 100  # Percentage return
    forex_df["volatility"] = forex_df["Return"].rolling(window=7).std()  # 7-day rolling volatility

# Merge with Forex data
merged_df = pd.merge(forex_df, daily_sentiment, on="Date", how="inner")

# Calculate correlation
correlation_results = merged_df[["Finetuned_Sentiment_Score", "Return", "volatility"]].corr()
print("\n📊 Correlation Matrix between Finetuned Sentiment and Forex Metrics:\n")
print(correlation_results)

# Calculate R2 Score
X = merged_df[["Finetuned_Sentiment_Score"]].values
y = merged_df["Return"].values

# Remove NaN values
valid_indices = ~np.isnan(X).flatten() & ~np.isnan(y)
X, y = X[valid_indices], y[valid_indices]

if len(X) > 0 and len(y) > 0:
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    print(f"📈 R2 Score: {r2:.6f}")
else:
    print("❌ Not enough valid data points to compute R2 score.")

# Save results
correlation_results.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/correlation_finetuned_forex.csv")
print("✅ Correlation analysis saved to 'correlation_finetuned_forex.csv'")