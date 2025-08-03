import pandas as pd

# Load the dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/US_economic_news_predictions.csv"
df = pd.read_csv(file_path)

# Define EUR/USD-related keywords
eurusd_keywords = [
    "EUR/USD", "EURUSD", "Euro to Dollar", "Dollar to Euro", "Euro exchange rate",
    "EUR exchange rate", "USD exchange rate", "USD/EUR", "currency pair",
    "euro depreciation", "euro appreciation", "dollar strength", "dollar weakness",
    "euro strength", "euro weakness", "ECB", "Federal Reserve", "interest rates",
    "monetary policy", "inflation", "GDP", "trade balance", "economic outlook",
    "forex trading", "FX market", "foreign exchange", "currency markets"
]

# Function to check if text contains EUR/USD-related keywords
def contains_eurusd_keywords(text):
    if pd.isna(text):
        return False
    text = text.lower()  # Convert to lowercase for case-insensitive matching
    return any(keyword.lower() in text for keyword in eurusd_keywords)

# Filter dataset where either the headline or text contains EUR/USD-related keywords
df_filtered = df[df["headline"].apply(contains_eurusd_keywords) | df["text"].apply(contains_eurusd_keywords)]

# Save the filtered dataset
filtered_file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_related_news.csv"
df_filtered.to_csv(filtered_file_path, index=False)

print(f"Filtered EUR/USD-related news saved to: {filtered_file_path}")
print(f"Number of EUR/USD-related news articles: {len(df_filtered)}")
