import json
from toolcall_lm.data.preprocess import _convert_toolace

def test_toolace():
    row = {
        "system": "You are an expert in composing functions. Here is a list of functions in JSON format that you can invoke:\n[{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}] .\nAnswer the user.",
        "conversations": [
            {"from": "user", "value": "Weather in London?"},
            {"from": "assistant", "value": "[get_weather(city=\"London\")]"},
            {"from": "tool", "value": "[{\"name\": \"get_weather\", \"results\": {\"temp\": 20}}]"},
            {"from": "assistant", "value": "It is 20 degrees in London."}
        ]
    }
    
    out = _convert_toolace(row)
    print("OUTPUT:", json.dumps(out, indent=2))

if __name__ == "__main__":
    test_toolace()
