#!/usr/bin/env python3
"""
s01_agent_loop.py - The Agent Loop

The entire secret of an AI coding agent in one pattern:

    while response contains function_call:
        response = LLM(messages, tools)
        execute tools
        append results

    +----------+      +-------+      +---------+
    |   User   | ---> |  LLM  | ---> |  Tool   |
    |  prompt  |      |       |      | execute |
    +----------+      +---+---+      +----+----+
                          ^               |
                          | function output|
                          +---------------+
                          (loop continues)

This is the core loop: feed tool results back to the model
until the model decides to stop. Production agents layer
policy, hooks, and lifecycle controls on top.

Usage:
    pip install openai python-dotenv
    OPENAI_API_KEY=... OPENAI_BASE_URL=... python s01_agent_loop/code.py
"""

import json
import os
import subprocess
from pathlib import Path

try:
    import readline
    # macOS 的 libedit 在处理中文输入时有退格问题，这四行修复它
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL"),
)
MODEL = os.environ["MODEL_ID"]

SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

# ── Tool definition: just bash ────────────────────────────
TOOLS = [{
    "type": "function",
    "name": "bash",
    "description": "Run a shell command.",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
        "additionalProperties": False,
    },
}]


# ── Tool execution ────────────────────────────────────────
def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


def json_default(value):
    """Convert OpenAI SDK response items into printable JSON values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


# ── The core pattern: a while loop that calls tools until the model stops ──
def agent_loop(messages: list):
    round_number = 0
    while True:
        round_number += 1
        request_payload = {
            "model": MODEL,
            "instructions": SYSTEM,
            "input": messages,
            "tools": TOOLS,
        }

        print(f"\n========== REQUEST #{round_number} ==========")
        print(json.dumps(request_payload, indent=2, ensure_ascii=False,
                         default=json_default))
        print("=================================\n")

        response = client.responses.create(**request_payload)

        print(f"\n========== RESPONSE #{round_number} ==========")
        print(response.model_dump_json(indent=2))
        print("==================================\n")

        # Preserve all model output, including reasoning and function calls.
        messages.extend(response.output)

        tool_calls = [item for item in response.output
                      if item.type == "function_call"]

        # No function call means the model has finished this turn.
        if not tool_calls:
            return response.output_text

        # Execute every function call and feed its result back into the loop.
        for call in tool_calls:
            try:
                arguments = json.loads(call.arguments)
                command = arguments["command"]
                print(f"\033[33m$ {command}\033[0m")
                output = run_bash(command)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                output = f"Error: Invalid tool arguments: {e}"
            print(output[:200])
            messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": output,
            })


# ── Entry point ──────────────────────────────────────────
if __name__ == "__main__":
    print("s01: Agent Loop")
    print("输入问题，回车发送。输入 q 退出。\n")

    history = []
    while True:
        try:
            query = input("\033[36ms01 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        final_text = agent_loop(history)
        if final_text:
            print(final_text)
        print()
