import sys
import os
import time
import numpy as np
import mlx.core as mx
import AVFoundation
from Quartz import CoreVideo
from Foundation import NSURL

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"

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

def mlx_resize_bilinear(array, new_height, new_width):
    H, W, C = array.shape
    y_dst = mx.arange(new_height)
    x_dst = mx.arange(new_width)
    y_src = (y_dst + 0.5) * (H / new_height) - 0.5
    x_src = (x_dst + 0.5) * (W / new_width) - 0.5
    
    y_low = mx.clip(mx.floor(y_src).astype(mx.int32), 0, H - 1)
    y_high = mx.clip(y_low + 1, 0, H - 1)
    y_weight = mx.clip(y_src - mx.floor(y_src), 0.0, 1.0)
    
    x_low = mx.clip(mx.floor(x_src).astype(mx.int32), 0, W - 1)
    x_high = mx.clip(x_low + 1, 0, W - 1)
    x_weight = mx.clip(x_src - mx.floor(x_src), 0.0, 1.0)
    
    y_low_idx = y_low[:, None]
    y_high_idx = y_high[:, None]
    
    p00 = array[y_low_idx, x_low]
    p01 = array[y_low_idx, x_high]
    p10 = array[y_high_idx, x_low]
    p11 = array[y_high_idx, x_high]
    
    w_x = x_weight[None, :, None]
    p0 = p00 * (1.0 - w_x) + p01 * w_x
    p1 = p10 * (1.0 - w_x) + p11 * w_x
    
    w_y = y_weight[:, None, None]
    return p0 * (1.0 - w_y) + p1 * w_y

# Warm up MLX bilinear resize on GPU
mx.eval(mlx_resize_bilinear(mx.zeros((1080, 1920, 3)), 224, 224))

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
        
        # NumPy zero-copy view of BGRA
        np_arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, bytes_per_row // 4, 4))[:, :width, :]
        
        # GPU zero-copy wrap
        mlx_bgra = mx.array(np_arr)
        
        # Swap BGRA to RGB on GPU
        mlx_rgb = mlx_bgra[:, :, [2, 1, 0]]
        
        # Resize bilinear on GPU
        mlx_resized = mlx_resize_bilinear(mlx_rgb, 224, 224)
        
        # Evaluate to complete GPU computation
        mx.eval(mlx_resized)
        
        # Convert to NumPy view (zero copy)
        resized_np = np.array(mlx_resized)
        frames.append(resized_np)
        
    finally:
        CoreVideo.CVPixelBufferUnlockBaseAddress(pb, 0)

t1 = time.perf_counter()
print(f"GPU Native-to-Native swap & resize for 16 textures took: {(t1 - t0)*1000:.2f} ms!")
print(f"Resulting frame shape: {frames[0].shape}, type: {type(frames[0])}")
