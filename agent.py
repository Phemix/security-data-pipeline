"""
agent.py

The agent harness: runs the tool-use loop against the Anthropic API, with
tools supplied by the @tool decorator/registry in tool_decorator.py.

Requires: pip install anthropic requests
Requires: export ANTHROPIC_API_KEY=sk-ant-...
Requires: export MASSIVE_API_KEY=...   (free tier at massive.com)
"""

import os
from anthropic import Anthropic

from tool_decorator import get_all_schemas, TOOL_FUNCTIONS
import market_tools  # noqa: F401 -- importing this runs the @tool decorators,
                      # which is what populates the registry. Without this
                      # import, TOOL_REGISTRY would be empty.
import multi_ticker  # noqa: F401 -- registers compare_tickers
import news_embeddings  # noqa: F401 -- registers search_news_history

MODEL = "claude-sonnet-4-6"
MAX_TURNS = 6


class StockAgent:
    def __init__(self, system_prompt: str = ""):
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.system_prompt = system_prompt
        self.messages = []

    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})

        for turn in range(MAX_TURNS):
            response = self.client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=self.system_prompt,
                tools=get_all_schemas(),  # schemas from the @tool registry
                messages=self.messages,
            )
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                final_text = "".join(
                    b.text for b in response.content if b.type == "text"
                )
                return final_text

            tool_calls = [b for b in response.content if b.type == "tool_use"]
            
        tool_results = []
        for call in tool_calls:
            fn = TOOL_FUNCTIONS.get(call.name)
            print(f"[calling {call.name}({call.input})]")
            is_error = False
            if fn is None:
                result = f"Unknown tool: {call.name}"
                is_error = True
            else:
                try:
                    result = fn(**call.input)
                except Exception as e:
                    result = f"Error calling {call.name}: {type(e).__name__}: {e}"
                    is_error = True
            if not isinstance(result, str):
                result = json.dumps(result, default=str)
            print(f"[{'error' if is_error else 'result'}: {result[:200]}]")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": result,
                "is_error": is_error,
            })

        self.messages.append({"role": "user", "content": tool_results})

        return "Max turns reached without a final answer."


if __name__ == "__main__":
    agent = StockAgent(
        system_prompt=(
            "You are a stock research assistant. Use the available tools "
            "to answer questions about specific stock tickers with real "
            "data, and search_news_history for questions about previously "
            "ingested news across any ticker. Be concise."
        )
    )

    print("Stock research agent -- type a question, or 'quit' to exit.")
    while True:
        user_input = input("\n> ")
        if user_input.strip().lower() in ("quit", "exit"):
            break
        answer = agent.run(user_input)
        print(f"\n{answer}")