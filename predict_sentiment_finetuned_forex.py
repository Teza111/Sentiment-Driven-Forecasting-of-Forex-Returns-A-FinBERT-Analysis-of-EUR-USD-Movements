import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Load fine-tuned Forex FinBERT model and tokenizer
model_path = "./finbert_finetuned_forex"
model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained(model_path)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Load the historical Forex news dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/cleaned_news_data.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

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

# Save the results
df.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_news_finetuned_sentiment.csv", index=False)

print("✅ Sentiment prediction completed! Results saved to 'forex_news_finetuned_sentiment.csv'")
