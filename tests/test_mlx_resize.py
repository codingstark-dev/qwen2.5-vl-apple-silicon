import sys
import os
import time
import numpy as np
import mlx.core as mx

# Create a random image on CPU
np_img = np.random.randint(0, 256, (1080, 1920, 3), dtype=np.uint8)

# Convert to MLX
mx_img = mx.array(np_img)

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

# Run once to compile / warm up
out = mlx_resize_bilinear(mx_img, 224, 224)
mx.eval(out)

# Profile MLX GPU resize
t0 = time.perf_counter()
for _ in range(100):
    out = mlx_resize_bilinear(mx_img, 224, 224)
    mx.eval(out)
t1 = time.perf_counter()
print(f"MLX Bilinear Resize (1080p -> 224x224): {(t1 - t0)*1000/100:.3f} ms per image on GPU!")

# Let's compare with OpenCV CPU resize
import cv2
t0 = time.perf_counter()
for _ in range(100):
    out_cv = cv2.resize(np_img, (224, 224), interpolation=cv2.INTER_LINEAR)
t1 = time.perf_counter()
print(f"OpenCV Bilinear Resize (1080p -> 224x224): {(t1 - t0)*1000/100:.3f} ms per image on CPU!")
