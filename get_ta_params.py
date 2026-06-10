from transformers import TrainingArguments
import inspect
print(sorted(inspect.signature(TrainingArguments.__init__).parameters.keys()))
