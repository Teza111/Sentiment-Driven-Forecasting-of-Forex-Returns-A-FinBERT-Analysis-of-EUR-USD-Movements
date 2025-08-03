import requests
import pandas as pd

api_key = "5169bbebaaac489a99aba9b47f85a770"
url = f"https://newsapi.org/v2/everything?q=forex&language=en&sortBy=publishedAt&apiKey={api_key}"

response = requests.get(url)
data = response.json()

# Extract news articles
articles = data["articles"]
news_data = [{"Date": article["publishedAt"], "Title": article["title"], "Source": article["source"]["name"], "URL": article["url"]} for article in articles]

# Convert to DataFrame and save
df = pd.DataFrame(news_data)
df.to_csv("forex_news_api.csv", index=False)

print(df.head())
