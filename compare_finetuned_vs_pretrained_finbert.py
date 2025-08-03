import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from tqdm import tqdm  # Progress bar for large datasets

# Load the Forex-filtered news dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_related_news.csv"
df = pd.read_csv(file_path)

# Load Pretrained FinBERT (ProsusAI version)
pretrained_model = BertForSequenceClassification.from_pretrained("ProsusAI/finbert")
pretrained_tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")

# Load Fine-Tuned FinBERT
finetuned_model_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/finbert_finetuned"
finetuned_model = BertForSequenceClassification.from_pretrained(finetuned_model_path)
finetuned_tokenizer = BertTokenizer.from_pretrained(finetuned_model_path)

# Move models to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_model.to(device)
finetuned_model.to(device)

# Function to get sentiment predictions in small batches
def predict_sentiment(texts, model, tokenizer, batch_size=8):
    sentiments = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Processing Batches"):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, truncation=True, padding=True, max_length=512, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        sentiment_labels = {0: "negative", 1: "neutral", 2: "positive"}
        sentiments.extend([sentiment_labels[pred.item()] for pred in predictions])

    return sentiments

# Run sentiment analysis using both models with batch processing
df["Pretrained_Sentiment"] = predict_sentiment(df["text"].tolist(), pretrained_model, pretrained_tokenizer, batch_size=8)
df["Finetuned_Sentiment"] = predict_sentiment(df["text"].tolist(), finetuned_model, finetuned_tokenizer, batch_size=8)

# Save results
df.to_csv("forex_news_filtered_sentiment_comparison.csv", index=False)

print("Sentiment comparison saved to 'forex_news_filtered_sentiment_comparison.csv'.")
print(df[["text", "Pretrained_Sentiment", "Finetuned_Sentiment"]].head())
