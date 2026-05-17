import cv2
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
# 这个脚本用于批量可视化标准框
# 1. 路径配置
img_dir = r"D:\dataset\test_t\images"
txt_dir = r"D:\dataset\test_t\labels"
save_dir = r"D:\dataset\test_t\output"

os.makedirs(save_dir, exist_ok=True)

class_names = {
    0: "纵向裂缝",
    1: "横向裂缝",
    2: "网状裂缝",
    3: "块状裂缝"
}

# 3. 类别颜色（BGR）
class_colors = {
    0: (0, 0, 255),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (0, 255, 255)
}

# 4. 中文绘制函数（PIL）
def put_chinese(img, text, position, color=(255, 255, 255)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 20)
    draw.text(position, text, font=font, fill=color)

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# 5. 批量处理
for img_name in os.listdir(img_dir):

    if not img_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
        continue

    img_path = os.path.join(img_dir, img_name)
    txt_path = os.path.join(txt_dir, os.path.splitext(img_name)[0] + ".txt")

    img = cv2.imread(img_path)

    if img is None:
        print(f"读取失败: {img_name}")
        continue

    h, w, _ = img.shape

    # 6. 无标注（负样本）
    if not os.path.exists(txt_path):
        cv2.imwrite(os.path.join(save_dir, img_name), img)
        print(f"无标注: {img_name}")
        continue

    with open(txt_path, "r") as f:
        lines = f.readlines()

    # 7. 逐行解析
    for line in lines:
        data = line.strip().split()
        if len(data) < 5:
            continue

        cls = int(data[0])
        x_center = float(data[1]) * w
        y_center = float(data[2]) * h
        bw = float(data[3]) * w
        bh = float(data[4]) * h

        x1 = int(x_center - bw / 2)
        y1 = int(y_center - bh / 2)
        x2 = int(x_center + bw / 2)
        y2 = int(y_center + bh / 2)

        # 8. 边界裁剪（框）
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        label = class_names.get(cls, str(cls))
        color = class_colors.get(cls, (255, 255, 255))

        # 9. 画检测框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # 10. 标签尺寸
        label_w = 90
        label_h = 28
        padding = 5

        # 默认在框上方
        text_x = x1
        text_y = y1 - label_h

        # 11. 上下边界
        if text_y < 0:
            text_y = y2

        if text_y + label_h > h:
            text_y = h - label_h

        # 12. 左右边界
        if text_x < 0:
            text_x = 0

        if text_x + label_w > w:
            text_x = w - label_w

        # 13. 标签背景
        cv2.rectangle(
            img,
            (text_x, text_y),
            (text_x + label_w, text_y + label_h),
            color,
            -1
        )

        # 14. 中文标签
        img = put_chinese(
            img,
            label,
            (text_x + padding, text_y + 3),
            (255, 255, 255)
        )

    save_path = os.path.join(save_dir, img_name)
    cv2.imwrite(save_path, img)

    print(f"已处理: {img_name}")

print("全部处理完成")