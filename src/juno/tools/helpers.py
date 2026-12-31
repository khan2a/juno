"""Helpers for constructing tool definitions."""

from __future__ import annotations

import inspect
from typing import get_type_hints


def function_to_input_schema(func) -> dict:
    """Convert a function's signature to a JSON Schema for tool parameters."""
    try:
        hints = get_type_hints(func)
    except (NameError, TypeError):
        hints = {
            name: parameter.annotation
            for name, parameter in inspect.signature(func).parameters.items()
            if parameter.annotation is not inspect.Parameter.empty
        }

    properties = {}
    required = []

    for name, parameter in inspect.signature(func).parameters.items():
        if name in ("self", "context"):
            continue

        hint = hints.get(name)
        prop = {"type": _json_schema_type(hint)}

        origin = getattr(hint, "__origin__", None)
        if origin is list and getattr(hint, "__args__", None):
            item_type = hint.__args__[0]
            if hasattr(item_type, "model_json_schema"):
                prop["items"] = item_type.model_json_schema()
            else:
                prop["items"] = {"type": _json_schema_type(item_type)}
        elif hasattr(hint, "model_json_schema"):
            prop = hint.model_json_schema()

        prop["description"] = f"Parameter: {name}"
        properties[name] = prop

        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    schema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _json_schema_type(hint) -> str:
    if hint is int:
        return "integer"
    if hint is float:
        return "number"
    if hint is bool:
        return "boolean"
    if hint is list or getattr(hint, "__origin__", None) is list:
        return "array"
    return "string"


def format_tool_definition(name: str, description: str, parameters: dict) -> dict:
    """Format a tool definition in the OpenAI function-calling format."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def function_to_tool_definition(func) -> dict:
    """Convert a Python function to an OpenAI-format tool definition."""
    return format_tool_definition(
        func.__name__,
        inspect.getdoc(func) or f"Function: {func.__name__}",
        function_to_input_schema(func),
    )
