import sys
import os
import time
import numpy as np
import mlx.core as mx
import mlx_vlm
from mlx_vlm.utils import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from Foundation import NSURL
import AVFoundation
from Quartz import CoreVideo
from PIL import Image
import objc

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

print("📦 Loading model...")
t_load_start = time.perf_counter()
model, processor = load(model_path)
print(f"Model loaded in {time.perf_counter() - t_load_start:.2f} seconds.")

# Read sample buffers using AVAssetReader
url = NSURL.fileURLWithPath_(video_path)
asset = AVFoundation.AVAsset.assetWithURL_(url)
tracks = asset.tracksWithMediaType_(AVFoundation.AVMediaTypeVideo)
track = tracks[0]

reader, error = AVFoundation.AVAssetReader.alloc().initWithAsset_error_(asset, None)
output_settings = {'PixelFormatType': 1111970369} # BGRA
output = AVFoundation.AVAssetReaderTrackOutput.alloc().initWithTrack_outputSettings_(track, output_settings)
reader.addOutput_(output)
reader.startReading()

pixel_buffers = []
while reader.status() == AVFoundation.AVAssetReaderStatusReading and len(pixel_buffers) < 16:
    sample_buffer = output.copyNextSampleBuffer()
    if sample_buffer is None:
        break
    pb = AVFoundation.CMSampleBufferGetImageBuffer(sample_buffer)
    if pb:
        pixel_buffers.append(pb)

print(f"Extracted {len(pixel_buffers)} live pixel buffers.")

# Let's profile the texture processing step by step
t0 = time.perf_counter()
frames = []
for pb in pixel_buffers:
    CoreVideo.CVPixelBufferLockBaseAddress(pb, 0)
    try:
        width = CoreVideo.CVPixelBufferGetWidth(pb)
        height = CoreVideo.CVPixelBufferGetHeight(pb)
        bytes_per_row = CoreVideo.CVPixelBufferGetBytesPerRow(pb)
        base_address = CoreVideo.CVPixelBufferGetBaseAddress(pb)
        
        buffer_size = bytes_per_row * height
        buf = base_address.as_buffer(buffer_size)
        
        # NumPy zero-copy view
        np_arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, bytes_per_row // 4, 4))[:, :width, :]
        
        # Channel swap BGRA to RGB (creates a copy)
        rgb_arr = np_arr[:, :, [2, 1, 0]]
        
        # Resize using CV2 (CPU)
        import cv2
        resized = cv2.resize(rgb_arr, (168, 168))
        frames.append(resized)
    finally:
        CoreVideo.CVPixelBufferUnlockBaseAddress(pb, 0)

t1 = time.perf_counter()
print(f"Step 1: Locked, copied, swapped & resized 16 textures to CPU NumPy in {(t1 - t0)*1000:.2f} ms")

# Convert to PIL Images just to see PIL overhead
pil_frames = [Image.fromarray(f) for f in frames]
t2 = time.perf_counter()
print(f"Step 2: Converted to PIL Images in {(t2 - t1)*1000:.2f} ms")

# Running processor
t3 = time.perf_counter()
prompt = "Analyze the video."
formatted_prompt = apply_chat_template(
    processor,
    model.config,
    prompt,
    num_images=len(frames)
)
inputs = processor(images=pil_frames, text=formatted_prompt, return_tensors="pt")
t4 = time.perf_counter()
print(f"Step 3: Processor (PIL input) execution in {(t4 - t3)*1000:.2f} ms")

# Running processor with NumPy arrays directly
t5 = time.perf_counter()
inputs_np = processor(images=frames, text=formatted_prompt, return_tensors="pt")
t6 = time.perf_counter()
print(f"Step 4: Processor (NumPy input) execution in {(t6 - t5)*1000:.2f} ms")

# Run actual inference using generate (we can also do it directly)
t7 = time.perf_counter()
output_text = generate(
    model,
    processor,
    prompt=formatted_prompt,
    image=pil_frames,
    temp=0.1,
    max_tokens=64
)
t8 = time.perf_counter()
print(f"Step 5: Full generate() inference in {t8 - t7:.2f} seconds.")
print("Inference Output:", output_text)
