import json
from vllm import LLM, SamplingParams

TOOLS_SCHEMA = """[
    {
        "name": "GorillaFileSystem.ls", 
        "description": "List directory contents", 
        "parameters": {"type": "object", "properties": {"dir": {"type": "string"}}}
    },
    {
        "name": "TwitterAPI.post_tweet", 
        "description": "Post a tweet to Twitter.", 
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}
    }
]"""

def main():
    print("Loading model...")
    # NOTE: Adjust tensor_parallel_size if you have multiple GPUs (e.g. tensor_parallel_size=2)
    llm = LLM(model="/home/team-a/Desktop/qwen2.5-72b-instruct-awq", quantization="awq")
    sampling_params = SamplingParams(temperature=0.7, max_tokens=2048)

    prompt_template = f"""You are an expert in function-calling agentic systems. Your task is to generate high-quality, synthetic training data for handling "irrelevant" or "out-of-domain" queries.

Available functions: 
{TOOLS_SCHEMA}

Generate 5 examples of a user asking a general knowledge question, asking to generate code, or asking a casual question (e.g., 'What is the capital of France?' or 'Write a Python script to sort an array') where the available tools are completely irrelevant. 

The assistant MUST explicitly output a polite text refusal like 'I cannot assist with that request using the provided tools' or simply answer the general knowledge question directly using text ONLY. 
Crucially, the assistant MUST NOT output any bracketed functions.

Output ONLY a JSONL format representing the flow.
Example format:
{{"messages": [{{"role": "user", "content": "What is the weather?"}}, {{"role": "assistant", "content": "I don't have access to a weather tool right now."}}]}}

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
            if line.startswith('```'):
                continue
            parsed = json.loads(line)
            # Add the injected tools to the system prompt essentially by attaching it to the data
            if "messages" in parsed:
                parsed["tools"] = json.loads(TOOLS_SCHEMA)
                valid_lines.append(json.dumps(parsed))
        except json.JSONDecodeError:
            continue

    output_file = "../data/train/raw/synthetic_negatives_72b.jsonl"
    with open(output_file, "a") as f:
        for line in valid_lines:
            f.write(line + "\\n")
            
    print(f"Successfully generated {len(valid_lines)} negative examples and appended to {output_file}")

if __name__ == "__main__":
    main()
