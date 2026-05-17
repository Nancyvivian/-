import torch
import time
import glob
import numpy as np
from ultralytics import YOLO

# =========================
# 1. 模型加载
# =========================
model = YOLO(r"D:\dataset\runs\detect\v8m_exp\weights\best.pt")
model.to("cuda")

# =========================
# 2. 读取数据集
# =========================
images = glob.glob(r"D:\dataset\test_t\images\*.jpg")

if len(images) == 0:
    raise ValueError("未找到测试图片，请检查路径")

print(f"Total images: {len(images)}")

# =========================
# 3. FPS统计参数
# =========================
NUM_RUNS = 10        # 重复次数
WARMUP_ITERS = 50    # warm-up次数（只执行一次）
TEST_ITERS = 200    # 每轮测试帧数（提高稳定性）

fps_list = []


print("\nWarming up GPU...")
for i in range(WARMUP_ITERS):
    model.predict(images[0], verbose=False, device=0)

torch.cuda.synchronize()

print("Warm-up done.\n")

# =========================
# 5. 多次测量
# =========================
for run in range(NUM_RUNS):

    print(f"Run {run + 1}/{NUM_RUNS}")

    # 确保GPU状态同步
    torch.cuda.synchronize()

    t0 = time.perf_counter()

    for i in range(TEST_ITERS):
        img = images[i % len(images)]
        model.predict(img, verbose=False, device=0)

    torch.cuda.synchronize()

    t1 = time.perf_counter()

    fps = TEST_ITERS / (t1 - t0)
    fps_list.append(fps)

    print(f"FPS: {fps:.2f}")

# =========================
# 6. 统计结果
# =========================
fps_mean = np.mean(fps_list)
fps_std = np.std(fps_list)
fps_max = np.max(fps_list)
fps_min = np.min(fps_list)

print("\n==================== RESULT ====================")
print(f"Mean FPS : {fps_mean:.2f}")
print(f"Std FPS  : {fps_std:.2f}")
print(f"Max FPS  : {fps_max:.2f}")
print(f"Min FPS  : {fps_min:.2f}")
print("===============================================")