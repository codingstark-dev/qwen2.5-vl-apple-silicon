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

# Test 1: Approximate (Default)
generator1 = AVAssetImageGenerator.alloc().initWithAsset_(asset)
generator1.setAppliesPreferredTrackTransform_(True)

duration = asset.duration().value / asset.duration().timescale
seconds = np.linspace(0.0, duration - 0.1, 16)

print(f"--- Test 1: AVAssetImageGenerator (Approximate) ---")
t0 = time.perf_counter()
frames1 = []
for sec in seconds:
    time_struct = CMTimeMakeWithSeconds(sec, 600)
    cg_image, actual_time = generator1.copyCGImageAtTime_actualTime_error_(time_struct, None, None)
    if cg_image:
        width = CG.CGImageGetWidth(cg_image)
        height = CG.CGImageGetHeight(cg_image)
        bytes_per_row = CG.CGImageGetBytesPerRow(cg_image)
        provider = CG.CGImageGetDataProvider(cg_image)
        pixel_data = CG.CGDataProviderCopyData(provider)
        np_arr = np.frombuffer(pixel_data, dtype=np.uint8).reshape((height, bytes_per_row // 4, 4))[:, :width, :]
        frames1.append(Image.fromarray(np_arr[:, :, [2, 1, 0]]))
t1 = time.perf_counter()
print(f"Generated {len(frames1)} approximate frames in {t1 - t0:.6f} seconds (average {(t1-t0)/len(frames1):.6f}s/frame)")

# Test 2: Exact (Tolerance = Zero)
print(f"\n--- Test 2: AVAssetImageGenerator (Exact) ---")
generator2 = AVAssetImageGenerator.alloc().initWithAsset_(asset)
generator2.setAppliesPreferredTrackTransform_(True)

# Set tolerances to zero
zero_time = CMTimeMake(0, 1)
generator2.setRequestedTimeToleranceBefore_(zero_time)
generator2.setRequestedTimeToleranceAfter_(zero_time)

t0 = time.perf_counter()
frames2 = []
for sec in seconds:
    time_struct = CMTimeMakeWithSeconds(sec, 600)
    cg_image, actual_time = generator2.copyCGImageAtTime_actualTime_error_(time_struct, None, None)
    if cg_image:
        width = CG.CGImageGetWidth(cg_image)
        height = CG.CGImageGetHeight(cg_image)
        bytes_per_row = CG.CGImageGetBytesPerRow(cg_image)
        provider = CG.CGImageGetDataProvider(cg_image)
        pixel_data = CG.CGDataProviderCopyData(provider)
        np_arr = np.frombuffer(pixel_data, dtype=np.uint8).reshape((height, bytes_per_row // 4, 4))[:, :width, :]
        frames2.append(Image.fromarray(np_arr[:, :, [2, 1, 0]]))
t1 = time.perf_counter()
print(f"Generated {len(frames2)} exact frames in {t1 - t0:.6f} seconds (average {(t1-t0)/len(frames2):.6f}s/frame)")
