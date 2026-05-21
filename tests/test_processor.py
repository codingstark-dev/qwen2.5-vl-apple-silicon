import sys
import os
import mlx.core as mx
import mlx_vlm
from mlx_vlm.utils import load
from PIL import Image

model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
model, processor = load(model_path)

# Let's create a dummy image
img = Image.new("RGB", (224, 224), color="red")

# Process inputs
inputs = processor(images=[img], text="<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>hello<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt")
print("Inputs keys:", inputs.keys())
for k, v in inputs.items():
    if hasattr(v, "shape"):
        print(f"Key: {k}, type={type(v)}, shape={list(v.shape)}, dtype={v.dtype}")
    elif isinstance(v, list):
        print(f"Key: {k}, type=list, len={len(v)}")
        if len(v) > 0 and hasattr(v[0], "shape"):
            print(f"  First element shape={list(v[0].shape)}, dtype={v[0].dtype}")
    else:
        print(f"Key: {k}, type={type(v)}, val={v}")

