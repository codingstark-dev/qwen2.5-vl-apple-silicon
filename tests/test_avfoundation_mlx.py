import sys
import os
import mlx.core as mx
import mlx_vlm
from mlx_vlm.utils import load

print("Loaded MLX and MLX-VLM")

import objc
from Foundation import NSURL
from AVFoundation import AVAsset, AVAssetImageGenerator
import Quartz
import Quartz.CoreGraphics as CG
from CoreMedia import CMTimeMake, CMTimeMakeWithSeconds

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
url = NSURL.fileURLWithPath_(video_path)
asset = AVAsset.assetWithURL_(url)

print("Asset:", asset)
try:
    dur = asset.duration()
    print("Duration:", dur)
    print("Duration type:", type(dur))
    print("Duration value:", getattr(dur, "value", None))
    print("Duration timescale:", getattr(dur, "timescale", None))
except Exception as e:
    import traceback
    traceback.print_exc()
