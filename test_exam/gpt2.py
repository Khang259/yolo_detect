from transformers import pipeline, set_seed
generator = pipeline('text-generation', model='gpt2')
set_seed(42)
generator("Hello, I'm a language model,", max_length=30, num_return_sequences=5)
outputs = generator("Hello, I'm a language model,", max_length=30, num_return_sequences=5)
print(f"This is the generator text for testing: {generator}")
print(outputs[0]["generated_text"])