# The pipeline
from transformers import pipeline

gpt2_pipeline = pipeline(task="text-generation", model="openai-community/gpt2")

print(gpt2_pipeline("What if AI"))

# Adjusting Pipeline Parameters

from transformers import pipeline

gptgpt2_pipeline = pipeline(task="text-generation", model="openai-community/gpt2")

result = gpt2_pipeline("What if AI", max_new_tokens=10, num_return_sequences=2)

for result in results:
    print (result['generated_text'])

# Using inference providers

import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="together"
    api_key=os.environ["HF_TOKEN"],
)

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-v3",
    messages=[
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ],
)

print(completion.choices[0].message)

# Downloading a dataset

from datasets import load_dataset

data = load_dataset("IVN-RIN/BioBERT_Italian", split="train")

# Filter for pattern " bella "

filtered = data.filter(lambda row: " bella " in row ['text'])
print(filtered)

# Select the first two rows

sliced = filtered.select(range(2))

print(sliced)

# Extract the 'text' for the first row

print(sliced[0]['text'])

