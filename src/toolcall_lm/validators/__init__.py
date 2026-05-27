"""Output parsing + validation.

Two-step process: extract structured calls from possibly-noisy model output
(json_parser.py), then validate them against the tool schemas the user
provided (tool_call_validator.py).
"""
