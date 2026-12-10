
import pandas as pd
from transformers import pipeline

# Load dataset
df = pd.read_csv(
    "data/metainfo.csv",
    sep=";",
    encoding="utf-8-sig",
    engine="python"
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Load sentiment model
print("Loading sentiment model...")

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

# Sentiment analysis
def analyze_sentiment(text):
    result = sentiment_analyzer(
        str(text),
        truncation=True,
        max_length=512
    )[0]

    return result["label"], result["score"]

print("Analyzing customer calls...")

df[["Sentiment", "Sentiment_Confidence"]] = df["Transcription"].apply(
    lambda text: pd.Series(analyze_sentiment(text))
)

# Display results
print("\nSentiment Results:")
print(df[["call_id", "Sentiment", "Sentiment_Confidence"]].head())

# Save output
df.to_csv(
    "call_centre_sentiment_results.csv",
    index=False
)

print("\nSentiment Analysis Completed!")
print("Results saved successfully!")
