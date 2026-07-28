"""OpenAI Chat Completions adapter for the course's block-based agent loops."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from openai import OpenAI


@dataclass
class TextBlock:
    type: str
    text: str

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolUseBlock:
    type: str
    id: str
    name: str
    input: dict[str, Any]

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int

    def model_dump(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class MessageResponse:
    content: list[TextBlock | ToolUseBlock]
    stop_reason: str
    usage: Usage

    def model_dump(self) -> dict[str, Any]:
        return {
            "content": [block.model_dump() for block in self.content],
            "stop_reason": self.stop_reason,
            "usage": self.usage.model_dump(),
        }

    def model_dump_json(self, indent: int | None = None) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False, indent=indent)


def _value(block: Any, name: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False, default=str)
    return str(content)


def _system_text(system: Any) -> str:
    if isinstance(system, str) or system is None:
        return system or ""
    parts = []
    for block in system:
        if _value(block, "type") == "text":
            parts.append(str(_value(block, "text", "")))
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(part for part in parts if part)


def _assistant_message(content: Any) -> dict[str, Any]:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}

    text_parts = []
    tool_calls = []
    for block in content or []:
        block_type = _value(block, "type")
        if block_type == "text":
            text_parts.append(str(_value(block, "text", "")))
        elif block_type == "tool_use":
            tool_calls.append({
                "id": str(_value(block, "id")),
                "type": "function",
                "function": {
                    "name": str(_value(block, "name")),
                    "arguments": json.dumps(
                        _value(block, "input", {}), ensure_ascii=False
                    ),
                },
            })

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts) or None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _user_messages(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        return [{"role": "user", "content": _stringify_content(content)}]

    text_parts = []
    tool_messages = []
    for block in content:
        block_type = _value(block, "type")
        if block_type == "tool_result":
            tool_messages.append({
                "role": "tool",
                "tool_call_id": str(_value(block, "tool_use_id")),
                "content": _stringify_content(_value(block, "content", "")),
            })
        elif block_type == "text":
            text_parts.append(str(_value(block, "text", "")))
        elif isinstance(block, str):
            text_parts.append(block)
        else:
            text_parts.append(_stringify_content(block))

    messages = []
    if text_parts:
        messages.append({"role": "user", "content": "\n".join(text_parts)})
    messages.extend(tool_messages)
    return messages


def to_openai_messages(messages: list[dict[str, Any]], system: Any = None):
    converted = []
    system_content = _system_text(system)
    if system_content:
        converted.append({"role": "system", "content": system_content})

    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "assistant":
            converted.append(_assistant_message(content))
        elif role == "user":
            converted.extend(_user_messages(content))
        elif role == "tool":
            converted.append({
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "content": _stringify_content(content),
            })
        elif role == "system":
            converted.append({"role": "system", "content": _stringify_content(content)})
    return converted


def to_openai_tools(tools: list[dict[str, Any]] | None):
    converted = []
    for tool in tools or []:
        if tool.get("type") == "function" and "function" in tool:
            converted.append(tool)
            continue
        converted.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object"}),
            },
        })
    return converted


def _parse_arguments(arguments: str) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"_raw_arguments": arguments}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


class _Messages:
    def __init__(self, client: OpenAI):
        self._client = client

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        system: Any = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> MessageResponse:
        request: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(messages, system),
        }
        openai_tools = to_openai_tools(tools)
        if openai_tools:
            request["tools"] = openai_tools
        if max_tokens is not None:
            request["max_completion_tokens"] = max_tokens
        request.update(kwargs)

        response = self._client.chat.completions.create(**request)
        choice = response.choices[0]
        message = choice.message
        content: list[TextBlock | ToolUseBlock] = []
        if message.content:
            content.append(TextBlock(type="text", text=message.content))
        for tool_call in message.tool_calls or []:
            content.append(ToolUseBlock(
                type="tool_use",
                id=tool_call.id,
                name=tool_call.function.name,
                input=_parse_arguments(tool_call.function.arguments),
            ))

        finish_reason = choice.finish_reason
        stop_reason = {
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }.get(finish_reason, "end_turn")
        raw_usage = response.usage
        usage = Usage(
            input_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        )
        return MessageResponse(content=content, stop_reason=stop_reason, usage=usage)


class OpenAIChatClient:
    """Expose the course's messages.create API while using OpenAI underneath."""

    def __init__(self, *, api_key: str, base_url: str | None = None):
        self.openai = OpenAI(api_key=api_key, base_url=base_url)
        self.messages = _Messages(self.openai)
