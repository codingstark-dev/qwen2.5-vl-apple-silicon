import sys
import os
import time
import numpy as np
import Quartz
import Quartz.CoreGraphics as CG
from Foundation import NSURL
from AVFoundation import AVAsset, AVAssetImageGenerator
from CoreMedia import CMTimeMake, CMTimeMakeWithSeconds
from PIL import Image

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
url = NSURL.fileURLWithPath_(video_path)
asset = AVAsset.assetWithURL_(url)

duration = asset.duration().value / asset.duration().timescale
print(f"Video duration: {duration:.2f} seconds")

# We want 16 frames, so candidate count is 48
candidate_count = 48
seconds = np.linspace(0.0, duration - 0.1, candidate_count)

print("\n--- Testing Native GPU Downsampling (maximumSize = 64x64) ---")
t0 = time.perf_counter()

generator = AVAssetImageGenerator.alloc().initWithAsset_(asset)
generator.setAppliesPreferredTrackTransform_(True)
# Set maximum size to 64x64
generator.setMaximumSize_((64, 64))

# Keep tolerances as default (approximate/fast)
grayscales = []
actual_secs = []

for sec in seconds:
    time_struct = CMTimeMakeWithSeconds(sec, 600)
    cg_image, actual_time = generator.copyCGImageAtTime_actualTime_error_(time_struct, None, None)
    if cg_image:
        width = CG.CGImageGetWidth(cg_image)
        height = CG.CGImageGetHeight(cg_image)
        bytes_per_row = CG.CGImageGetBytesPerRow(cg_image)
        provider = CG.CGImageGetDataProvider(cg_image)
        pixel_data = CG.CGDataProviderCopyData(provider)
        np_arr = np.frombuffer(pixel_data, dtype=np.uint8).reshape((height, bytes_per_row // 4, 4))[:, :width, :]
        # Convert to grayscale: 0.299R + 0.587G + 0.114B
        gray = 0.299 * np_arr[:, :, 2] + 0.587 * np_arr[:, :, 1] + 0.114 * np_arr[:, :, 0]
        grayscales.append(gray)
        actual_secs.append(sec)

t1 = time.perf_counter()
print(f"Decoded/downsampled {len(grayscales)} candidates in {t1 - t0:.6f} seconds (average {(t1-t0)/len(grayscales):.6f}s per candidate)")
if len(grayscales) > 0:
    print(f"Candidate shape: {grayscales[0].shape}")

# Now let's test decoding only 16 selected frames with exact tolerance
print("\n--- Testing High-Resolution Exact Decoding for 16 selected frames ---")
t2 = time.perf_counter()

highres_generator = AVAssetImageGenerator.alloc().initWithAsset_(asset)
highres_generator.setAppliesPreferredTrackTransform_(True)
highres_generator.setMaximumSize_((224, 224))
zero_time = CMTimeMake(0, 1)
highres_generator.setRequestedTimeToleranceBefore_(zero_time)
highres_generator.setRequestedTimeToleranceAfter_(zero_time)

selected_indices = np.linspace(0, len(actual_secs) - 1, 16, dtype=int)
selected_secs = [actual_secs[idx] for idx in selected_indices]

highres_frames = []
for sec in selected_secs:
    time_struct = CMTimeMakeWithSeconds(sec, 600)
    cg_image, actual_time = highres_generator.copyCGImageAtTime_actualTime_error_(time_struct, None, None)
    if cg_image:
        width = CG.CGImageGetWidth(cg_image)
        height = CG.CGImageGetHeight(cg_image)
        bytes_per_row = CG.CGImageGetBytesPerRow(cg_image)
        provider = CG.CGImageGetDataProvider(cg_image)
        pixel_data = CG.CGDataProviderCopyData(provider)
        np_arr = np.frombuffer(pixel_data, dtype=np.uint8).reshape((height, bytes_per_row // 4, 4))[:, :width, :]
        highres_frames.append(Image.fromarray(np_arr[:, :, [2, 1, 0]]))

t3 = time.perf_counter()
print(f"Decoded {len(highres_frames)} high-res exact frames in {t3 - t2:.6f} seconds (average {(t3-t2)/len(highres_frames):.6f}s per frame)")
print(f"Total native pipeline time (Downsampling candidates + Decoding selected): {t1 - t0 + t3 - t2:.6f} seconds!")
