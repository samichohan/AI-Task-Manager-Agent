"""CLI entry point for ProductivityPal."""

import uuid

from agents import agent_executor


def run() -> None:
    print("ProductivityPal Started! (type 'exit' to quit)\n")
    history = []

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            continue

        response = agent_executor.invoke(
            {
                "input": user_input,
                "request_id": str(uuid.uuid4()),
                "chat_history": history,
            }
        )
        answer = response["output"]
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": answer})
        print(f"\nBot: {answer}\n")


if __name__ == "__main__":
    run()
