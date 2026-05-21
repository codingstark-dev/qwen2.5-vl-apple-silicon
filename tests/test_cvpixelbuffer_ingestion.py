#!/usr/bin/env python3
import sys
import os
import time
import json
import numpy as np

# Ensure parent folder (repository root) is in Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from inference import SovereignVideoVLM, HAS_AVFOUNDATION

if not HAS_AVFOUNDATION:
    print("❌ Error: AVFoundation / PyObjC bindings are not active or available on this system.")
    sys.exit(1)

import objc
from Foundation import NSURL
import AVFoundation
from Quartz import CoreVideo
import mlx.core as mx

def main():
    video_path = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"
    if not os.path.exists(video_path):
        print(f"❌ Error: {video_path} not found.")
        sys.exit(1)
        
    print("\n===========================================")
    # Print the sovereign video VLM title
    print("🎬 TESTING NATIVE-TO-NATIVE CVPixelBuffer INGESTION")
    print("===========================================\n")
    
    # 1. Initialize SovereignVideoVLM
    marlin = SovereignVideoVLM("mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    if marlin.model is None:
        print("⚠️ Model is in simulation mode. Running test with simulation pipeline.")
        
    # 2. Extract 16 live CVPixelBuffers using AVAssetReader
    print("🎬 Extracting 16 raw CVPixelBuffer textures from sample_clip.mp4...")
    url = NSURL.fileURLWithPath_(video_path)
    asset = AVFoundation.AVAsset.assetWithURL_(url)
    tracks = asset.tracksWithMediaType_(AVFoundation.AVMediaTypeVideo)
    
    if len(tracks) == 0:
        print("❌ Error: No video tracks found in asset.")
        sys.exit(1)
        
    track = tracks[0]
    reader, error = AVFoundation.AVAssetReader.alloc().initWithAsset_error_(asset, None)
    if not reader:
        print("❌ Error initializing AVAssetReader:", error)
        sys.exit(1)
        
    output_settings = {'PixelFormatType': 1111970369}  # BGRA
    output = AVFoundation.AVAssetReaderTrackOutput.alloc().initWithTrack_outputSettings_(track, output_settings)
    reader.addOutput_(output)
    
    if not reader.startReading():
        print("❌ Error starting reading:", reader.error())
        sys.exit(1)
        
    pixel_buffers = []
    while reader.status() == AVFoundation.AVAssetReaderStatusReading and len(pixel_buffers) < 16:
        sample_buffer = output.copyNextSampleBuffer()
        if sample_buffer is None:
            break
        pb = AVFoundation.CMSampleBufferGetImageBuffer(sample_buffer)
        if pb:
            pixel_buffers.append(pb)
            
    print(f"✅ Successfully extracted {len(pixel_buffers)} live CVPixelBuffers!")
    
    if len(pixel_buffers) < 16:
        print(f"⚠️ Warning: Only got {len(pixel_buffers)} frames.")
        
    # 3. Process textures through direct process_textures API
    print("\n🚀 Ingesting CVPixelBuffers directly into marlin.process_textures()...")
    
    prompt = (
        "Analyze the video and return a structured JSON mapping the scene description "
        "and event durations with exact timestamps. Use format: "
        '{"scene": "<description>", "events": [{"event": "<action>", "span": [start_sec, end_sec]}]}'
    )
    
    presets_to_test = ["fast", "balanced", "detail"]
    
    for preset in presets_to_test:
        print(f"\n⚡ Ingesting under GPU speed preset: '{preset}'...")
        
        # Warmup and timing
        t0 = time.perf_counter()
        raw_json_output = marlin.process_textures(pixel_buffers, prompt, speed_preset=preset)
        elapsed = time.perf_counter() - t0
        
        print(f"✨ COMPLETED '{preset}' in {elapsed:.4f} seconds!")
        
        # Parse output for display
        try:
            parsed = json.loads(raw_json_output)
            print(f"📝 Structured JSON Caption:\n{json.dumps(parsed, indent=2)}")
        except json.JSONDecodeError:
            print("⚠️ Standard JSON parsing failed. Executing structural regex fallback extraction...")
            parsed = marlin._parse_json_via_regex(raw_json_output)
            print(f"📝 Structured JSON Caption (Parsed via Robust Regex Fallback):\n{json.dumps(parsed, indent=2)}")
            
        print("-" * 50)
        
    # Show memory statistics
    print(f"\n👑 Peak Metal Unified Memory: {mx.metal.get_peak_memory() / 1e9:.2f} GB")
    print("✅ All CVPixelBuffer direct texture tests complete!")

if __name__ == "__main__":
    main()
