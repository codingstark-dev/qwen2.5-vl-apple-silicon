import time
import os
import cv2
import numpy as np
from PIL import Image
import mlx.core as mx
import mlx_vlm
from mlx_vlm.utils import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

PRESETS = {
    "fast": 168 * 168,
    "balanced": 224 * 224,
    "detail": 448 * 448
}

def load_and_benchmark(video_path, num_frames=16, preset="balanced"):
    print(f"\n==========================================")
    print(f"🚀 BENCHMARK: preset='{preset}', num_frames={num_frames}")
    print(f"==========================================")
    
    # 1. Load model
    tic = time.perf_counter()
    model, processor = load("mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    load_time = time.perf_counter() - tic
    print(f"📦 Model loaded in {load_time:.2f} seconds.")
    
    # Override processor limits dynamically
    pixel_budget = PRESETS[preset]
    min_pixels = min(3136, pixel_budget)
    
    processor.image_processor.max_pixels = pixel_budget
    processor.image_processor.min_pixels = min_pixels
    if hasattr(processor, "video_processor"):
        processor.video_processor.max_pixels = pixel_budget
        processor.video_processor.min_pixels = min_pixels
        
    # 2. Extract and process frames
    tic = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    pil_images = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_images.append(Image.fromarray(frame_rgb))
    cap.release()
    process_time = time.perf_counter() - tic
    print(f"🎬 Video processed in {process_time:.2f} seconds. Extracted {len(pil_images)} frames.")
    
    # 3. Generate
    prompt = (
        "Analyze the video and return a structured JSON mapping the scene description "
        "and event durations. Use format: "
        '{"scene": "<description>", "events": [{"event": "<action>", "span": [start_sec, end_sec]}]}'
    )
    
    # Apply correct chat template formatting matching Qwen2.5-VL requirements
    formatted_prompt = apply_chat_template(
        processor,
        model.config,
        prompt,
        num_images=len(pil_images)
    )
    
    # Reset peak memory before starting generation
    mx.metal.reset_peak_memory()
    
    tic = time.perf_counter()
    output = generate(
        model,
        processor,
        prompt=formatted_prompt,
        image=pil_images,
        verbose=True,
        max_tokens=256
    )
    inference_time = time.perf_counter() - tic
    
    print(f"\n✨ Generation completed in {inference_time:.2f} seconds.")
    print(f"Peak memory: {mx.metal.get_peak_memory() / 1e9:.2f} GB")
    return inference_time

if __name__ == "__main__":
    video_path = "sample_clip.mp4"
    if not os.path.exists(video_path):
        print(f"❌ Error: {video_path} not found.")
        exit(1)
        
    times = {}
    for preset in ["fast", "balanced", "detail"]:
        try:
            t = load_and_benchmark(video_path, num_frames=16, preset=preset)
            times[preset] = t
        except Exception as e:
            print(f"❌ Error during {preset} benchmark: {e}")
            
    print("\n==========================================")
    print("📊 SPEEDUP COMPARISON SUMMARY:")
    print("==========================================")
    for preset, t in times.items():
        print(f"   - {preset.capitalize()} preset: {t:.2f} seconds")
