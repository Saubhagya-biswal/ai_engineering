import os
import dotenv
from langchain_groq import ChatGroq
from langchain.messages import SystemMessage, HumanMessage, AIMessage

dotenv.load_dotenv()


class Agent:
    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b",
        temperature: float = 0.3,
        max_tokens: int = 500,
    ):
        self.groq_api_key = os.getenv("GROQ_API_KEY")

        self.llm = ChatGroq(
            model=model_name,
            groq_api_key=self.groq_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        self.iteration = 0

        self.messages = [
            SystemMessage("Give concise and short answers to the user questions."),
        ]

    def chat_loop(self):
        while True:
            self.iteration += 1

            print(f"\nIteration: {self.iteration}")

            user_input = input("User: type your message (or 'exit' to quit): ").strip()

            if user_input.lower() in ("exit", "quit"):
                print("Exiting the chat. Goodbye!")
                break

            self.messages.append(HumanMessage(user_input))

            response = self.llm.invoke(self.messages)
            self.messages.append(response)

            print(f"AI: {response.content}")


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
