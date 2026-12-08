import os
import dotenv
from langchain_groq import ChatGroq
from langchain.messages import SystemMessage, HumanMessage
from langchain.agents import create_agent

dotenv.load_dotenv()


def get_weather_info(location: str) -> str:
    """Get the current weather information for the specified location."""

    return f"Weather in {location}: Temperature 25°C, Condition Sunny."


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
            SystemMessage("""Give concise and short answers to user questions.
                Use the required tools when needed.
                If the user asks about weather, use the
                get_weather_info tool.""")
        ]

        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather_info],
        )

    def chat_loop(self):
        while True:
            user_input = input(
                "\nUser: type your message (or 'exit' to quit): "
            ).strip()

            if user_input.lower() in ("exit", "quit"):
                print("Exiting the chat. Goodbye!")
                break

            if not user_input:
                continue

            self.iteration += 1
            print(f"\nIteration: {self.iteration}")

            self.messages.append(HumanMessage(content=user_input))

            response = self.agent.invoke({"messages": self.messages})

            # Get the latest AI response
            ai_response = response["messages"][-1]

            print(f"AI: {ai_response.content}")

            # Update conversation history
            self.messages = response["messages"]


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
