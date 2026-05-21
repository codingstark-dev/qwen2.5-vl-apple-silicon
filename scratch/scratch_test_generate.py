import sys
import os
import numpy as np
import mlx.core as mx
import mlx_vlm
from mlx_vlm.utils import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
model, processor = load(model_path)

# Create a dummy RGB NumPy image
np_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)

prompt = "Identify the color of the image."
formatted_prompt = apply_chat_template(
    processor,
    model.config,
    prompt,
    num_images=1
)

try:
    print("--- Running generate() with list of NumPy arrays ---")
    output = generate(
        model,
        processor,
        prompt=formatted_prompt,
        image=[np_img],
        max_tokens=10
    )
    print("Success! Output:", output)
except Exception as e:
    print("Failed to run generate with NumPy arrays:", e)
    import traceback
    traceback.print_exc()
