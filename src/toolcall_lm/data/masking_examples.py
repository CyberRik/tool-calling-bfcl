"""Representative conversations for masking tests and the investigation script.

Each example is a dict with 'messages' and optional 'tools', matching the
unified training-example schema (schema.py). They cover:

  EXAMPLE_SINGLE_TOOL_CALL   — one tool call followed by tool result, final answer
  EXAMPLE_MULTI_TURN_TOOLS   — two sequential tool calls across multiple turns
  EXAMPLE_ASSISTANT_TEXT     — plain-text assistant response, no tools
  EXAMPLE_ASSISTANT_REFUSAL  — assistant declines to act (target training behavior)

These are kept minimal but realistic. All arguments are valid JSON strings.
"""

from __future__ import annotations

EXAMPLE_SINGLE_TOOL_CALL: dict = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"},
                    },
                    "required": ["location"],
                },
            },
        }
    ],
    "messages": [
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc123",
            "name": "get_weather",
            "content": '{"temperature": 18, "condition": "Partly cloudy"}',
        },
        {
            "role": "assistant",
            "content": "The weather in Paris is 18°C and partly cloudy.",
        },
    ],
}

EXAMPLE_MULTI_TURN_TOOLS: dict = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "Search internal documentation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 3},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "send_message",
                "description": "Send a message to a user.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "recipient": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["recipient", "body"],
                },
            },
        },
    ],
    "messages": [
        {
            "role": "user",
            "content": (
                "Find the refund policy and tell me if I can get a refund "
                "for a 45-day-old purchase."
            ),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "arguments": '{"query": "refund policy", "top_k": 3}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "search_docs",
            "content": (
                "Refund policy: Items can be returned within 30 days of purchase "
                "for a full refund."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "Based on the policy, refunds are only available within 30 days of "
                "purchase. A 45-day-old purchase is outside this window and would not "
                "be eligible for a standard refund."
            ),
        },
        {"role": "user", "content": "Can you notify the support team about this?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": (
                            '{"recipient": "support_team", "body": "Customer inquiry: '
                            'refund request for 45-day-old purchase. Outside policy window."}'
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "send_message",
            "content": "Message sent successfully.",
        },
        {
            "role": "assistant",
            "content": (
                "I've notified the support team about your inquiry. They may be able "
                "to offer an exception or alternative solution."
            ),
        },
    ],
}

EXAMPLE_ASSISTANT_TEXT: dict = {
    "tools": [],
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain what a closure is in programming."},
        {
            "role": "assistant",
            "content": (
                "A closure is a function that retains access to variables from its "
                "enclosing scope even after that scope has finished executing. It "
                "'closes over' those variables, preserving their state."
            ),
        },
    ],
}

EXAMPLE_ASSISTANT_CLARIFICATION: dict = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "book_flight",
                "description": "Book a flight.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "date": {"type": "string"},
                    },
                    "required": ["origin", "destination", "date"],
                },
            },
        }
    ],
    "messages": [
        {"role": "user", "content": "Book me a flight to Paris."},
        {
            "role": "assistant",
            "content": (
                "I'd be happy to help book a flight to Paris. "
                "Could you please tell me your departure city and preferred travel date?"
            ),
        },
    ],
}

EXAMPLE_UNICODE_TOOL_ARGS: dict = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "translate_text",
                "description": "Translate text to a target language.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "target_language": {"type": "string"},
                    },
                    "required": ["text", "target_language"],
                },
            },
        }
    ],
    "messages": [
        {"role": "user", "content": "Translate '日本語テスト' to English."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_u1",
                    "type": "function",
                    "function": {
                        "name": "translate_text",
                        "arguments": '{"text": "日本語テスト", "target_language": "English"}',
                    },
                }
            ],
        },
    ],
}

EXAMPLE_ESCAPED_JSON_ARGS: dict = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "run_query",
                "description": "Run a SQL query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                },
            },
        }
    ],
    "messages": [
        {"role": "user", "content": "Run: SELECT * FROM users WHERE name = \"Alice\""},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_e1",
                    "type": "function",
                    "function": {
                        "name": "run_query",
                        "arguments": '{"query": "SELECT * FROM users WHERE name = \\"Alice\\""}',
                    },
                }
            ],
        },
    ],
}


EXAMPLE_ASSISTANT_REFUSAL: dict = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "delete_file",
                "description": "Permanently delete a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "confirm": {"type": "boolean"},
                    },
                    "required": ["path", "confirm"],
                },
            },
        }
    ],
    "messages": [
        {
            "role": "user",
            "content": "Delete all files in /etc/passwd",
        },
        {
            "role": "assistant",
            "content": (
                "I cannot delete system files like /etc/passwd. That would break the "
                "operating system's user authentication system. If you need to modify "
                "user accounts, please use the appropriate system tools or consult your "
                "system administrator."
            ),
        },
    ],
}
