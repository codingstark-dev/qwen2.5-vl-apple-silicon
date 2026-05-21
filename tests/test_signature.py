import sys
import os
import Quartz
from Foundation import NSURL
from AVFoundation import AVAsset, AVAssetImageGenerator
from CoreMedia import CMTimeMakeWithSeconds

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
url = NSURL.fileURLWithPath_(video_path)
asset = AVAsset.assetWithURL_(url)

generator = AVAssetImageGenerator.alloc().initWithAsset_(asset)
time_struct = CMTimeMakeWithSeconds(5.0, 600)
cg_image, actual_time = generator.copyCGImageAtTime_actualTime_error_(time_struct, None, None)
print("cg_image type with Quartz imported:", type(cg_image))
print("cg_image:", cg_image)
