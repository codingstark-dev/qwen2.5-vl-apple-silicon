import sys
import os
import time
import numpy as np
import ctypes
from Foundation import NSURL
import AVFoundation
from Quartz import CoreVideo
import objc

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
url = NSURL.fileURLWithPath_(video_path)
asset = AVFoundation.AVAsset.assetWithURL_(url)
tracks = asset.tracksWithMediaType_(AVFoundation.AVMediaTypeVideo)
if len(tracks) == 0:
    print("No video tracks found")
    sys.exit(1)

track = tracks[0]
reader, error = AVFoundation.AVAssetReader.alloc().initWithAsset_error_(asset, None)

# BGRA output settings
output_settings = {
    'PixelFormatType': 1111970369
}

output = AVFoundation.AVAssetReaderTrackOutput.alloc().initWithTrack_outputSettings_(track, output_settings)
reader.addOutput_(output)

if not reader.startReading():
    print("Failed to start reading:", reader.error())
    sys.exit(1)

while reader.status() == AVFoundation.AVAssetReaderStatusReading:
    sample_buffer = output.copyNextSampleBuffer()
    if sample_buffer is None:
        break
    
    pixel_buffer = AVFoundation.CMSampleBufferGetImageBuffer(sample_buffer)
    if pixel_buffer:
        CoreVideo.CVPixelBufferLockBaseAddress(pixel_buffer, 0)
        try:
            width = CoreVideo.CVPixelBufferGetWidth(pixel_buffer)
            height = CoreVideo.CVPixelBufferGetHeight(pixel_buffer)
            bytes_per_row = CoreVideo.CVPixelBufferGetBytesPerRow(pixel_buffer)
            base_address = CoreVideo.CVPixelBufferGetBaseAddress(pixel_buffer)
            
            # Use as_buffer method
            buffer_size = bytes_per_row * height
            buf = base_address.as_buffer(buffer_size)
            print("Buffer type:", type(buf))
            print("Buffer length:", len(buf))
            
            # Convert to numpy array
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(height, bytes_per_row)
            
            # Crop to actual width and reshape to BGRA (4 channels)
            cropped_arr = arr[:, :width * 4].reshape(height, width, 4)
            print("NumPy array shape:", cropped_arr.shape)
            print("NumPy array dtype:", cropped_arr.dtype)
            
            # Check the values
            print("First pixel BGRA values:", cropped_arr[0, 0])
            
            # Let's test if we can convert it to MLX array directly!
            # Since MLX is loaded, let's try importing mlx.core
            import mlx.core as mx
            mlx_arr = mx.array(cropped_arr)
            print("MLX array shape:", mlx_arr.shape)
            print("MLX array dtype:", mlx_arr.dtype)
            
        except Exception as e:
            print("Error occurred:", e)
        finally:
            CoreVideo.CVPixelBufferUnlockBaseAddress(pixel_buffer, 0)
        break
