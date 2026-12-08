"""
tool_decorator.py

A minimal @tool decorator in the style of @mcp.tool: it reads a function's
type hints and docstring, builds the tool schema automatically, and
registers the function so the agent can look it up by name.
"""

import inspect
from typing import get_type_hints

# The registry: every function decorated with @tool ends up in here,
# keyed by name. This is what the harness will loop over later to build
# the `tools=[...]` list for the API call.
TOOL_REGISTRY: dict[str, dict] = {}
TOOL_FUNCTIONS: dict[str, callable] = {}


def python_type_to_json_type(py_type: type) -> str:
    """Map a Python type (str, float, int, bool, list) to the matching JSON
    Schema type string the Anthropic API expects:
        str -> "string", float -> "number", int -> "integer",
        bool -> "boolean", list -> "array"

    Unrecognized types (including typing generics like list[str]) fall
    back to "string" rather than raising.
    """
    if py_type is str:
        return "string"
    if py_type is float:
        return "number"
    if py_type is int:
        return "integer"
    if py_type is bool:
        return "boolean"
    if py_type is list:
        return "array"

    # Fallback for unrecognized types
    return "string"
   
   


def tool(name: str | None = None):
    """
    Register a function as a tool. Inspects its signature, builds the
    schema dict, stores it in the registry, and returns the function
    unchanged so it can still be called directly.
    """
    def decorator(func):
        hints = get_type_hints(func)
        params = inspect.signature(func).parameters

        properties = {}
        required = []
        for param_name, param in params.items():
            py_type = hints.get(param_name, str)
            properties[param_name] = {
                "type": python_type_to_json_type(py_type)
            }
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        tool_name = name or func.__name__
        schema = {
            "name": tool_name,
            "description": (func.__doc__ or "").strip(),
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }

        TOOL_REGISTRY[tool_name] = schema
        TOOL_FUNCTIONS[tool_name] = func
        return func

    return decorator


def get_all_schemas() -> list[dict]:
    """Return all registered tool schemas, for the `tools=` argument of the API call."""
    return list(TOOL_REGISTRY.values())


# --- Self-check: prints the generated schema for an example tool ---
if __name__ == "__main__":
    @tool(name="example")
    def example(city: str, radius: float, limit: int = 5) -> str:
        """An example tool used to demonstrate schema generation."""
        return "ok"

    import json
    print(json.dumps(TOOL_REGISTRY["example"], indent=2))
    # Expected shape:
    # city   -> "string"
    # radius -> "number"
    # limit  -> "integer", and NOT in "required" (it has a default)
