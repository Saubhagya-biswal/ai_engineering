import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        # Get API credentials from environment variables
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.llm = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=self.groq_api_key,
        )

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
            ,{
                'role':'user',
                'content':'the wait time was too long'
            },
            {
                'role':'assistant',
                'content':'sentiment:negative'
            },
            {
                'role':'user',
                'content':'it was an average experience,nothing special'
            },
            {
                'role':'assistant',
                'content':'sentiment:neutral'
            }
        ]

    def sentiment_analysis(self, text):
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-120b',
            temperature=0.1,
            messages=[*self.messages,
                      {'role': 'user', 'content': text
                       }
                      ])
        return response.choices[0].message.content


def main():
    analyzer = Analyzer()
    result = analyzer.sentiment_analysis('The movie is boring')
    print(result)


if __name__ == "__main__":
    main()
