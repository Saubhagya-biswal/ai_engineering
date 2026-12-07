import os
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoTokenizer
from huggingface_hub import whoami
import tiktoken
import time

# Load environment variables from .env
load_dotenv()


class ChatBot:

    def __init__(self):

        # Initialize token usage counters
        self.total_tokens_used = 0
        self.input_token = 0
        self.output_token = 0

        # Get API credentials from environment variables
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.hf_token = os.getenv("HUGGING_FACE_ACCESS_TOKEN")

        # Validate credentials without printing their values
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is missing from .env")

        if not self.hf_token:
            raise ValueError("HUGGING_FACE_ACCESS_TOKEN is missing from .env")

        # Initialize conversation history
        self.messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant.
                Your name is Saubha_Bot.
                Introduce yourself as Saubha_Bot and answer questions
                in a friendly manner.
                Give short and helpful answers.
                Be concise and avoid unnecessary details.""",
            }
        ]

        # Initialize Groq client using OpenAI-compatible API
        self.llm = OpenAI(
            base_url="https://api.groq.com/openai/v1", api_key=self.groq_api_key
        )

        # Load Hugging Face tokenizer with explicit authentication
        print("Loading Hugging Face tokenizer...")

        self.encoding = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B", token=self.hf_token
        )

        # self.encoding = tiktoken.get_encoding("cl100k_base")
        print(whoami(token=self.hf_token))

        print("Hugging Face tokenizer loaded successfully!")

    def trim_conversation_history(self, max_number_of_messages=10):
        if len(self.messages) > max_number_of_messages:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        self.messages = [*system_messages, *other_messages[-max_number_of_messages:]]

    def bot_answer(self, input_text):

        # Add user message to conversation history
        self.messages.append({"role": "user", "content": input_text})

        # Send conversation to Groq API
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.messages,
            temperature=1,
            max_completion_tokens=2048,
            stream=True,  # Enable streaming response
        )

        # streaming response
        res_rest = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    res_rest += delta
                    time.sleep(0.05)

                if chunk.usage:
                    self.total_tokens_used += chunk.usage.total_tokens
                    self.input_token += chunk.usage.prompt_tokens
                    self.output_token += chunk.usage.completion_tokens

        print()  # New line after streaming response

        # Save assistant response in conversation history
        self.messages.append({"role": "assistant", "content": res_rest})

        # applying sliding window to trim conversation history
        self.trim_conversation_history(max_number_of_messages=10)
        return res_rest

    def chat_bot(self):

        print("\nWelcome to Saubha_Bot!")
        print("Type 'Bye' to exit.\n")

        while True:

            # Check token limit before accepting input
            print(f"\n[DEBUG] Current total tokens: {self.total_tokens_used}")

            if self.total_tokens_used >= 1000:
                print("\n[WARNING] Token limit reached!")
                print("You have used 300 or more tokens.")
                print("Please try again tomorrow.")
                break

            # Get user input
            input_text_from_user = input("Enter your message: ").strip()

            # Exit condition
            if input_text_from_user.lower() == "bye":
                print("Exiting the chatbot. Goodbye!")
                break

            # Empty input validation
            if not input_text_from_user:
                print("Please enter a message.")
                continue

            # Count input tokens
            encoded_input = self.encoding.encode(input_text_from_user)

            print(f"Input tokens used: {len(encoded_input)}")

            # Restrict individual input to 20 tokens
            if len(encoded_input) > 20:
                print("Your prompt exceeds the limit. Try a shorter prompt.")
                continue

            # Generate response
            bot_response = self.bot_answer(input_text_from_user)

            print("\nSaubha_Bot:", bot_response)
            print("-" * 60)

    def reports(self):

        print("\n========== CHATBOT REPORT ==========")

        # Display conversation history
        for message in self.messages:
            print(f"\n{message['role'].upper()}:")
            print(message["content"])

        # Display token usage
        print("\n========== TOKEN USAGE ==========")

        print(f"Total tokens used: {self.total_tokens_used}")
        print(f"Input tokens used: {self.input_token}")
        print(f"Output tokens used: {self.output_token}")

        # Estimated cost using your original rates
        estimated_cost = (
            (self.input_token * 0.05) + (self.output_token * 0.08)
        ) / 1_000_000

        print(f"Estimated cost: ${estimated_cost:.8f}")


def main():

    # Create chatbot object
    chat_bot = ChatBot()

    # Start chatbot
    chat_bot.chat_bot()

    # Display final usage report
    chat_bot.reports()


if __name__ == "__main__":
    main()
