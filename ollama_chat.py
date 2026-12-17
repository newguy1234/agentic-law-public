"""Chat with a small local Ollama model that can call the paper DB tools (OpenAI tool-calling style).

    ollama pull qwen2.5:1.5b
    .venv\\Scripts\\python.exe ollama_chat.py
"""

import os

from openai import OpenAI

from scraper.tools import OPENAI_TOOLS, call_tool

MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")  # any Ollama model tagged "tools"
client = OpenAI(base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434/v1"), api_key="ollama")

SYSTEM = (
    "You answer questions about academic papers. Always call a tool before answering: "
    "search_papers for text, search_figures for diagrams, list_papers to see which papers exist. "
    "Answer only from the tool results and name the paper you used."
)


def ask(messages: list[dict], max_tool_rounds: int = 4) -> str:
    for _ in range(max_tool_rounds):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=OPENAI_TOOLS)
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            return message.content or ""
        for tool_call in message.tool_calls:
            result = call_tool(tool_call.function.name, tool_call.function.arguments)
            print(f"  [tool] {tool_call.function.name}({tool_call.function.arguments})")
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})
    return "(stopped after too many tool calls)"


if __name__ == "__main__":
    messages = [{"role": "system", "content": SYSTEM}]
    print(f"Chatting with {MODEL}. Type 'quit' to exit.")
    while (question := input("\nYou: ").strip()).lower() not in {"quit", "exit"}:
        messages.append({"role": "user", "content": question})
        print(f"\n{MODEL}: {ask(messages)}")
