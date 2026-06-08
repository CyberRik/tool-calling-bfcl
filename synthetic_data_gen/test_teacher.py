from vllm import LLM, SamplingParams
import time

# 1. Update this path to where your Qwen 72B model is actually located!
MODEL_PATH = "/home/team-a/Desktop/qwen2.5-72b-instruct-awq"

print(f"Loading Teacher Model from: {MODEL_PATH} ...")
start_time = time.time()

try:
    # 2. Initialize vLLM. If you have multiple GPUs, add tensor_parallel_size=N
    llm = LLM(model=MODEL_PATH, quantization="awq", gpu_memory_utilization=0.85)
    print(f"Model loaded successfully in {time.time() - start_time:.2f} seconds.")
    
    # 3. Define a simple test prompt
    prompt = "You are a helpful assistant. Please write a one sentence greeting to the engineering team."
    sampling_params = SamplingParams(temperature=0.7, max_tokens=50)
    
    print("\nGenerating response...")
    outputs = llm.generate([prompt], sampling_params)
    
    print("\n=== Model Output ===")
    print(outputs[0].outputs[0].text.strip())
    print("====================")
    print("\nTeacher model is working correctly!")
    
except Exception as e:
    print(f"\nFailed to load or generate with the model. Error: {e}")
