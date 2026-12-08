import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        # Get API credentials from environment variables
        self.groq_api_key = os.getenv("GROQ_API_KEY")

        # using sentiment analysis specific model using pipeline
        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        self.messages = [
            {
                'role': 'system',
                'content': "classify the sentiment of the text as positive','negative' or 'neutral'",
            },
            {
                'role': 'user',
                'content': 'I absolutely loved this restaurant'

            },
            {
                'role': 'assistant',
                'content': 'sentiment:positive'
            }
            , {
                'role': 'user',
                'content': 'the wait time was too long'
            },
            {
                'role': 'assistant',
                'content': 'sentiment:negative'
            },
            {
                'role': 'user',
                'content': 'it was an average experience,nothing special'
            },
            {
                'role': 'assistant',
                'content': 'sentiment:neutral'
            }
        ]

    def sentiment_analysis(self, text):
        levels = ['positive', 'negative', 'neutral']
        results = self.classifier(text, candidate_labels=levels)
        return results


def main():
    analyzer = Analyzer()

    result = analyzer.sentiment_analysis(
        'The movie is boring'
    )

    print("\nSentiment Analysis Result")

    for label, score in zip(
            result["labels"],
            result["scores"]
    ):
        print(f"{label}: {score:.4f}")

    print("\nFinal Sentiment:", result["labels"][0])


if __name__ == "__main__":
    main()
