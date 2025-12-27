from transformer_lens import HookedTransformer
import torch

# Load model
model = HookedTransformer.from_pretrained(
    "google/gemma-2-2b-it",
    device="cuda",
    dtype=torch.float16
)

# Quick test
test_prompt = "Hello, how are you?"
output = model.generate(test_prompt, max_new_tokens=50, temperature=0.7)
print(output)