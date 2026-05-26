"""Tests for xLAM and ToolACE dataset converters.

Each test verifies that the converter produces output that passes
schema validation and contains the expected structural invariants.
"""

from __future__ import annotations

import json
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def xlam_single():
    """Single tool call xLAM row."""
    return {
        "query": "Find the sum of multiples of 3 and 5 between 1 and 1000.",
        "tools": json.dumps([{
            "name": "math.sum_of_multiples",
            "description": "Sum multiples.",
            "parameters": {
                "lower": {"type": "int", "description": "Start.", "required": True},
                "upper": {"type": "int", "description": "End.", "required": True},
                "nums": {"type": "list", "description": "Numbers.", "required": True},
            },
        }]),
        "answers": json.dumps([{
            "name": "math.sum_of_multiples",
            "arguments": {"lower": 1, "upper": 1000, "nums": [3, 5]},
        }]),
    }


@pytest.fixture
def xlam_parallel():
    """Parallel tool calls xLAM row."""
    return {
        "query": "Get beta and game giveaways.",
        "tools": json.dumps([{
            "name": "giveaways_by_type",
            "description": "Get giveaways.",
            "parameters": {"type": {"type": "str", "description": "type", "required": True}},
        }]),
        "answers": json.dumps([
            {"name": "giveaways_by_type", "arguments": {"type": "beta"}},
            {"name": "giveaways_by_type", "arguments": {"type": "game"}},
        ]),
    }


_TOOLACE_SYSTEM = (
    "You are an expert.\n"
    "Here is a list of functions in JSON format that you can invoke:\n"
    '[{"name": "get_weather", "description": "Weather.", '
    '"parameters": {"type": "dict", "properties": '
    '{"city": {"type": "string", "description": "City."}, '
    '"unit": {"type": "string", "description": "Unit."}}, '
    '"required": ["city"]}, "required": null}].\n'
    "Should you decide to return the function call(s).\n"
    "Put it in the format of [func1(params_name=params_value)]\n"
    "NO other text MUST be included.\n"
)


@pytest.fixture
def toolace_single():
    return {
        "system": _TOOLACE_SYSTEM,
        "conversations": [
            {"from": "user", "value": "What is the weather in Paris?"},
            {"from": "assistant", "value": '[get_weather(city="Paris", unit="celsius")]'},
        ],
    }


@pytest.fixture
def toolace_multi():
    return {
        "system": _TOOLACE_SYSTEM,
        "conversations": [
            {"from": "user", "value": "Weather in Paris?"},
            {"from": "assistant", "value": '[get_weather(city="Paris")]'},
            {"from": "tool", "value": '[{"name": "get_weather", "results": {"temp": 18}}]'},
            {"from": "assistant", "value": "It is 18°C in Paris."},
        ],
    }


@pytest.fixture
def toolace_refusal():
    return {
        "system": _TOOLACE_SYSTEM,
        "conversations": [
            {"from": "user", "value": "What is the capital of France?"},
            {"from": "assistant", "value": "Paris is the capital of France."},
        ],
    }


@pytest.fixture
def toolace_parallel():
    sys = (
        "Here is a list of functions in JSON format that you can invoke:\n"
        '[{"name": "fn_a", "description": "A.", "parameters": {"type": "dict", "properties": {"x": {"type": "string"}}, "required": ["x"]}, "required": null},'
        '{"name": "fn_b", "description": "B.", "parameters": {"type": "dict", "properties": {"y": {"type": "string"}}, "required": ["y"]}, "required": null}].\n'
    )
    return {
        "system": sys,
        "conversations": [
            {"from": "user", "value": "Do both things."},
            {"from": "assistant", "value": '[fn_a(x="hello"), fn_b(y="world")]'},
        ],
    }


# ---------------------------------------------------------------------------
# xLAM converter tests
# ---------------------------------------------------------------------------

class TestXLAMConverter:

    def test_single_call_schema_valid(self, xlam_single):
        from toolcall_lm.data.preprocess import _convert_xlam
        from toolcall_lm.data.schema import validate_example
        result = _convert_xlam(xlam_single)
        validate_example(result)

    def test_single_call_structure(self, xlam_single):
        from toolcall_lm.data.preprocess import _convert_xlam
        result = _convert_xlam(xlam_single)
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][1]["role"] == "assistant"
        assert "tool_calls" in result["messages"][1]
        assert len(result["messages"][1]["tool_calls"]) == 1

    def test_python_types_converted_to_json_schema(self, xlam_single):
        """int → integer, list → array, etc."""
        from toolcall_lm.data.preprocess import _convert_xlam
        result = _convert_xlam(xlam_single)
        params = result["tools"][0]["function"]["parameters"]
        assert params["properties"]["lower"]["type"] == "integer"
        assert params["properties"]["nums"]["type"] == "array"

    def test_required_params_extracted(self, xlam_single):
        from toolcall_lm.data.preprocess import _convert_xlam
        result = _convert_xlam(xlam_single)
        params = result["tools"][0]["function"]["parameters"]
        assert "required" in params
        assert set(params["required"]) == {"lower", "upper", "nums"}

    def test_arguments_are_json_string(self, xlam_single):
        from toolcall_lm.data.preprocess import _convert_xlam
        result = _convert_xlam(xlam_single)
        args = result["messages"][1]["tool_calls"][0]["function"]["arguments"]
        assert isinstance(args, str)
        parsed = json.loads(args)
        assert parsed["lower"] == 1
        assert parsed["nums"] == [3, 5]

    def test_parallel_calls(self, xlam_parallel):
        from toolcall_lm.data.preprocess import _convert_xlam
        from toolcall_lm.data.schema import validate_example
        result = _convert_xlam(xlam_parallel)
        validate_example(result)
        assert len(result["messages"][1]["tool_calls"]) == 2

    def test_empty_answers_raises(self):
        from toolcall_lm.data.preprocess import _convert_xlam
        row = {"query": "q", "tools": "[]", "answers": "[]"}
        with pytest.raises(ValueError, match="empty answers"):
            _convert_xlam(row)

    def test_tools_as_objects_not_strings(self):
        """tools/answers already parsed as dicts (not strings) must also work."""
        from toolcall_lm.data.preprocess import _convert_xlam
        from toolcall_lm.data.schema import validate_example
        row = {
            "query": "Q",
            "tools": [{"name": "fn", "description": "d", "parameters": {"x": {"type": "str", "description": "x", "required": True}}}],
            "answers": [{"name": "fn", "arguments": {"x": "val"}}],
        }
        result = _convert_xlam(row)
        validate_example(result)

    def test_optional_type_prefix_stripped(self):
        """'optional str' should map to 'string'."""
        from toolcall_lm.data.preprocess import _convert_xlam
        row = {
            "query": "Q",
            "tools": json.dumps([{"name": "fn", "description": "d", "parameters": {"x": {"type": "optional str", "description": "x", "required": False}}}]),
            "answers": json.dumps([{"name": "fn", "arguments": {}}]),
        }
        result = _convert_xlam(row)
        assert result["tools"][0]["function"]["parameters"]["properties"]["x"]["type"] == "string"

    def test_dispatch_via_normalize_row(self, xlam_single):
        from toolcall_lm.data.preprocess import _normalize_row
        from toolcall_lm.data.schema import validate_example
        result = _normalize_row(xlam_single)
        validate_example(result)


# ---------------------------------------------------------------------------
# ToolACE converter tests
# ---------------------------------------------------------------------------

class TestToolACEConverter:

    def test_single_turn_schema_valid(self, toolace_single):
        from toolcall_lm.data.preprocess import _convert_toolace
        from toolcall_lm.data.schema import validate_example
        result = _convert_toolace(toolace_single)
        validate_example(result)

    def test_single_turn_produces_tool_calls(self, toolace_single):
        from toolcall_lm.data.preprocess import _convert_toolace
        result = _convert_toolace(toolace_single)
        asst = result["messages"][-1]
        assert asst["role"] == "assistant"
        assert "tool_calls" in asst
        assert asst["tool_calls"][0]["function"]["name"] == "get_weather"
        args = json.loads(asst["tool_calls"][0]["function"]["arguments"])
        assert args["city"] == "Paris"

    def test_multi_turn_schema_valid(self, toolace_multi):
        from toolcall_lm.data.preprocess import _convert_toolace
        from toolcall_lm.data.schema import validate_example
        result = _convert_toolace(toolace_multi)
        validate_example(result)

    def test_multi_turn_tool_call_id_linked(self, toolace_multi):
        """tool turn must reference the preceding assistant call's id."""
        from toolcall_lm.data.preprocess import _convert_toolace
        result = _convert_toolace(toolace_multi)
        messages = result["messages"]
        asst = next(m for m in messages if m["role"] == "assistant" and "tool_calls" in m)
        tool_msg = next(m for m in messages if m["role"] == "tool")
        assert tool_msg["tool_call_id"] == asst["tool_calls"][0]["id"]

    def test_refusal_is_content_not_tool_call(self, toolace_refusal):
        from toolcall_lm.data.preprocess import _convert_toolace
        from toolcall_lm.data.schema import validate_example
        result = _convert_toolace(toolace_refusal)
        validate_example(result)
        asst = result["messages"][-1]
        assert asst["role"] == "assistant"
        assert "content" in asst
        assert "tool_calls" not in asst or not asst.get("tool_calls")

    def test_parallel_calls(self, toolace_parallel):
        from toolcall_lm.data.preprocess import _convert_toolace
        from toolcall_lm.data.schema import validate_example
        result = _convert_toolace(toolace_parallel)
        validate_example(result)
        asst = result["messages"][-1]
        assert len(asst["tool_calls"]) == 2
        names = {c["function"]["name"] for c in asst["tool_calls"]}
        assert names == {"fn_a", "fn_b"}

    def test_tools_extracted_from_system(self, toolace_single):
        from toolcall_lm.data.preprocess import _convert_toolace
        result = _convert_toolace(toolace_single)
        assert len(result["tools"]) >= 1
        assert result["tools"][0]["function"]["name"] == "get_weather"

    def test_system_tool_list_stripped_from_messages(self, toolace_single):
        """The system message should not contain 'Here is a list of functions'."""
        from toolcall_lm.data.preprocess import _convert_toolace
        result = _convert_toolace(toolace_single)
        sys_msgs = [m for m in result["messages"] if m["role"] == "system"]
        for m in sys_msgs:
            assert "Here is a list of functions" not in m["content"]

    def test_arrow_syntax_rejected(self):
        """ToolACE rows with '=>' syntax cannot be safely parsed; must be dropped."""
        from toolcall_lm.data.preprocess import _parse_toolace_call
        with pytest.raises(ValueError, match="unsupported"):
            _parse_toolace_call('[getCancerCases=>[location|"Los Angeles"]]')

    def test_natural_language_returns_none(self):
        from toolcall_lm.data.preprocess import _parse_toolace_call
        assert _parse_toolace_call("The weather is sunny.") is None

    def test_dispatch_via_normalize_row(self, toolace_multi):
        from toolcall_lm.data.preprocess import _normalize_row
        from toolcall_lm.data.schema import validate_example
        result = _normalize_row(toolace_multi)
        validate_example(result)

    def test_sharegpt_without_toolace_marker_not_dispatched_as_toolace(self):
        """Conversations without the ToolACE system marker use the sharegpt path."""
        from toolcall_lm.data.preprocess import _is_toolace
        row = {
            "system": "You are a helpful assistant.",
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello!"},
            ],
        }
        assert not _is_toolace(row)
