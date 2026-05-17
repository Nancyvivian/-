import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2


# =========================
# 手动选择天气类型
# =========================
WEATHER_TYPE = "sunny"
# 可选：
# "sunny"
# "cloudy"
# "rain"
# "fog"


# =========================
# 输入输出路径
# =========================
IMG_DIR = r"D:\dataset\train_t\images"
LABEL_DIR = r"D:\dataset\train_t\annotations"

SAVE_IMG_DIR = r"D:\dataset\weather_test\images"
SAVE_LABEL_DIR = r"D:\dataset\weather_test\annotations"

IMAGE_EXTENSIONS = (".jpg", ".png", ".jpeg")


def build_transform(weather_type):
    """
    根据天气类型构建增强。
    """

    # =========================
    # 强光晴天参数
    # =========================
    if weather_type == "sunny":
        transform = A.Compose(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=(0.05, 0.15),   # 亮度
                    contrast_limit=(0.10, 0.25),    # 对比度
                    p=1,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
            ),
        )

    # =========================
    # 阴天参数
    # =========================
    elif weather_type == "cloudy":
        transform = A.Compose(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=(-0.40, -0.20),  # 降低亮度
                    contrast_limit=(-0.20, 0.00),     # 降低对比度
                    p=1,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
            ),
        )

    # =========================
    # 雨天参数
    # =========================
    elif weather_type == "rain":
        transform = A.Compose(
            [
                A.RandomRain(
                    slant_range=(-10, 10),        # 雨滴倾斜角
                    drop_length=15,               # 雨滴长度
                    drop_width=1,                 # 雨滴宽度
                    drop_color=(200, 200, 200),  # 雨滴颜色
                    blur_value=3,                 # 模糊程度
                    brightness_coefficient=0.85, # 整体亮度
                    p=1,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
            ),
        )

    # =========================
    # 雾天参数
    # =========================
    elif weather_type == "fog":
        transform = A.Compose(
            [
                A.RandomFog(
                    fog_coef_range=(0.08, 0.20), # 雾浓度
                    alpha_coef=0.05,             # 雾透明度
                    p=1,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
            ),
        )

    else:
        raise ValueError(f"未知天气类型: {weather_type}")

    return transform


def load_yolo_label(label_path):
    """
    读取 YOLO 标签
    """
    bboxes = []
    class_labels = []

    if not os.path.exists(label_path):
        return bboxes, class_labels

    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):

            data = line.strip().split()

            if not data:
                continue

            if len(data) != 5:
                raise ValueError(
                    f"{label_path} 第 {line_no} 行不是 YOLO 格式"
                )

            class_id = int(float(data[0]))
            bbox = [float(v) for v in data[1:]]

            class_labels.append(class_id)
            bboxes.append(bbox)

    return bboxes, class_labels


def save_yolo_label(label_path, bboxes, class_labels):
    """
    保存 YOLO 标签
    """
    with open(label_path, "w", encoding="utf-8") as f:

        for label, bbox in zip(class_labels, bboxes):

            x_center, y_center, width, height = bbox

            f.write(
                f"{label} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}\n"
            )


def augment_dataset():

    if not os.path.isdir(IMG_DIR):
        raise FileNotFoundError(f"图片目录不存在: {IMG_DIR}")

    os.makedirs(SAVE_IMG_DIR, exist_ok=True)
    os.makedirs(SAVE_LABEL_DIR, exist_ok=True)

    transform = build_transform(WEATHER_TYPE)

    img_files = [
        f for f in os.listdir(IMG_DIR)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    for img_name in img_files:

        img_path = os.path.join(IMG_DIR, img_name)

        label_path = os.path.join(
            LABEL_DIR,
            os.path.splitext(img_name)[0] + ".txt",
        )

        image = cv2.imread(img_path)

        if image is None:
            print(f"图片读取失败: {img_name}")
            continue

        try:
            bboxes, class_labels = load_yolo_label(label_path)

        except Exception as e:
            print(f"标签读取失败: {img_name}")
            print(e)
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        try:
            transformed = transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels,
            )

        except Exception as e:
            print(f"增强失败: {img_name}")
            print(e)
            continue

        aug_image = cv2.cvtColor(
            transformed["image"],
            cv2.COLOR_RGB2BGR
        )

        aug_bboxes = transformed["bboxes"]
        aug_labels = transformed["class_labels"]

        # 文件名加天气后缀
        base_name = os.path.splitext(img_name)[0]

        save_img_path = os.path.join(
            SAVE_IMG_DIR,
            f"{base_name}_{WEATHER_TYPE}.jpg"
        )

        save_label_path = os.path.join(
            SAVE_LABEL_DIR,
            f"{base_name}_{WEATHER_TYPE}.txt"
        )

        cv2.imwrite(save_img_path, aug_image)

        save_yolo_label(
            save_label_path,
            aug_bboxes,
            aug_labels,
        )

        print(f"完成: {img_name}")

    print(f"\n{WEATHER_TYPE} 天气增强完成！")


if __name__ == "__main__":
    augment_dataset()