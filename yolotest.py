import cv2
# 这个脚本用于单张标签文件是否正确
# ====== 1. 路径设置 ======
img_path = r"D:\dataset\test_t\images"      # 改成你的图片路径
txt_path = r"D:\dataset\test_t\labels"      # 改成你的YOLO标注文件路径

# ====== 2. 读取图片 ======
img = cv2.imread(img_path)

if img is None:
    print("图片读取失败，请检查路径")
    exit()

h, w, _ = img.shape

# ====== 3. 读取txt ======
with open(txt_path, "r") as f:
    lines = f.readlines()

# ====== 4. 遍历每一行标注 ======
for line in lines:
    data = line.strip().split()

    # YOLO格式: class x_center y_center width height
    cls = int(data[0])
    x_center = float(data[1])
    y_center = float(data[2])
    bw = float(data[3])
    bh = float(data[4])

    # ====== 5. 归一化坐标 → 像素坐标 ======
    x_center *= w
    y_center *= h
    bw *= w
    bh *= h

    # 左上角 & 右下角
    x1 = int(x_center - bw / 2)
    y1 = int(y_center - bh / 2)
    x2 = int(x_center + bw / 2)
    y2 = int(y_center + bh / 2)

    # ====== 6. 画框 ======
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 类别文字（可选）
    cv2.putText(img, str(cls), (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255), 2)

# ====== 7. 显示结果 ======
cv2.imshow("YOLO Label Test", img)
cv2.waitKey(0)
cv2.destroyAllWindows()