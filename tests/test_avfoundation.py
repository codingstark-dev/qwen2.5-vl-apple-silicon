import sys
import os
import time
from Foundation import NSURL
import AVFoundation
import objc

video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
url = NSURL.fileURLWithPath_(video_path)
asset = AVFoundation.AVAsset.assetWithURL_(url)
tracks = asset.tracksWithMediaType_(AVFoundation.AVMediaTypeVideo)
print("Tracks count:", len(tracks))
if len(tracks) > 0:
    track = tracks[0]
    print("Track duration:", track.timeRange().duration.value / track.timeRange().duration.timescale)
