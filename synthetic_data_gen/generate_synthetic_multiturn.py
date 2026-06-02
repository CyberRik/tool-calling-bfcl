import json
import re
from vllm import LLM, SamplingParams

# Combine GorillaFileSystem and TwitterAPI for complexity
TOOLS_SCHEMA = """[
    {
        "name": "GorillaFileSystem.ls", 
        "description": "List directory contents", 
        "parameters": {"type": "object", "properties": {"dir": {"type": "string"}}}
    },
    {
        "name": "GorillaFileSystem.find", 
        "description": "Search for files in a directory hierarchy", 
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string", "default": "."}}}
    },
    {
        "name": "TwitterAPI.post_tweet", 
        "description": "Post a tweet to Twitter.", 
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["content"]}
    },
    {
        "name": "TwitterAPI.comment", 
        "description": "Comment on a tweet.", 
        "parameters": {"type": "object", "properties": {"tweet_id": {"type": "integer"}, "comment_content": {"type": "string"}}, "required": ["tweet_id", "comment_content"]}
    }
]"""

def main():
    print("Loading model...")
    # NOTE: Adjust tensor_parallel_size if you have multiple GPUs (e.g. tensor_parallel_size=2)
    llm = LLM(model="/home/team-a/Desktop/qwen2.5-72b-instruct-awq", quantization="awq")
    sampling_params = SamplingParams(temperature=0.7, max_tokens=2048)

    prompt_template = f"""You are an expert in function-calling agentic systems. Your task is to generate high-quality, synthetic training data for a multi-turn conversation.

Available functions: 
{TOOLS_SCHEMA}

Generate a multi-turn conversation.
Turn 1: User task. Assistant outputs [func(args)].
Turn 2: Simulate a 'Tool execution error' or 'Missing parameter' result from the environment.
Turn 3: Assistant must perform self-correction and output the fixed [func(corrected_args)].
Turn 4: The environment returns success. Assistant must output '[]' to signal turn completion.

Output ONLY a JSONL conversation format representing this exact flow. The JSONL should have a 'messages' key.
Example of expected output format (one line per example):
{{"messages": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "[func(...)]"}}, {{"role": "tool", "content": "Error..."}}, {{"role": "assistant", "content": "[func(...)]"}}, {{"role": "tool", "content": "Success"}}, {{"role": "assistant", "content": "[]"}}]}}

Generate 5 independent examples. Output strictly in valid JSONL format. Do not include markdown code blocks.
"""

    print("Generating examples...")
    outputs = llm.generate([prompt_template], sampling_params)
    
    generated_text = outputs[0].outputs[0].text
    
    # Robustly parse out JSONL lines
    valid_lines = []
    for line in generated_text.split('\\n'):
        line = line.strip()
        if not line:
            continue
        try:
            # Strip markdown if model misbehaved
            if line.startswith('```'):
                continue
            parsed = json.loads(line)
            if "messages" in parsed:
                valid_lines.append(json.dumps(parsed))
        except json.JSONDecodeError:
            continue

    output_file = "../data/train/raw/synthetic_multiturn.jsonl"
    with open(output_file, "a") as f:
        for line in valid_lines:
            f.write(line + "\\n")
            
    print(f"Successfully generated {len(valid_lines)} multi-turn examples and appended to {output_file}")

if __name__ == "__main__":
    main()
