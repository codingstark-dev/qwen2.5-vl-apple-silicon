import cv2
import time
import numpy as np
from PIL import Image

video_file = "/Users/himanshum/Projects/mlx/qwen-fine-tune/sample_clip.mp4"

t0 = time.perf_counter()
cap = cv2.VideoCapture(video_file)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps

seconds = np.linspace(0.0, duration - 0.1, 16)
indices = [int(sec * fps) for sec in seconds]

frames = []
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if not ret:
        break
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frames.append(Image.fromarray(frame_rgb))
cap.release()
t1 = time.perf_counter()

print(f"OpenCV seek extracted {len(frames)} frames in {t1 - t0:.6f} seconds (average {(t1-t0)/len(frames):.6f}s/frame)")
