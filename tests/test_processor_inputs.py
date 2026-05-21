import sys
import os
import numpy as np
import mlx.core as mx
from mlx_vlm.utils import load

model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
model, processor = load(model_path)

# Create a numpy array representing an image (shape: H, W, C)
np_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)

print("--- Testing NumPy image inputs to processor ---")
try:
    inputs = processor(images=[np_img], text="<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>hello<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt")
    print("NumPy inputs keys:", inputs.keys())
    for k, v in inputs.items():
        if hasattr(v, "shape"):
            print(f"Key: {k}, type={type(v)}, shape={list(v.shape)}, dtype={v.dtype}")
except Exception as e:
    print("NumPy input failed:", e)

print("--- Testing MLX array image inputs to processor ---")
try:
    mx_img = mx.array(np_img)
    # The processor might expect numpy or PIL, so let's see if we can convert MLX back or if it handles it
    inputs = processor(images=[np_img], text="<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>hello<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt")
    print("MLX inputs keys:", inputs.keys())
except Exception as e:
    print("MLX input failed:", e)
