import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2


# 输入输出路径
IMG_DIR = r"D:\dataset\train\images"
LABEL_DIR = r"D:\dataset\train\labels"

SAVE_IMG_DIR = r"D:\dataset\train_t\images"
SAVE_LABEL_DIR = r"D:\dataset\train_t\labels"

IMAGE_EXTENSIONS = (".jpg", ".png", ".jpeg")


def build_transform():
    """构建随机天气增强策略。"""
    return A.Compose(
        [
            A.OneOf(
                [
                    # 强光晴天（提高亮度与对比度，模拟阳光强烈环境）
                    A.RandomBrightnessContrast(
                        brightness_limit=(0.05, 0.25),#亮度变化范围
                        contrast_limit=(0.05, 0.18),#对比度变化范围
                        p=1,
                    ),
                    # 弱光阴天（降低亮度与对比度，模拟阴天光照不足环境）
                    A.RandomBrightnessContrast(
                        brightness_limit=(-0.35, -0.15),#亮度变化范围
                        contrast_limit=(-0.2, 0.0),#对比度变化范围
                        p=1,
                    ),
                    # 雨天（添加雨滴纹理并降低整体亮度，模拟降雨天气）
                    A.RandomRain(
                        slant_range=(-10, 10),#雨滴倾斜范围（逆时针-10度到顺时针10度）
                        drop_length=12,#雨滴长度
                        drop_width=1,#雨滴宽度
                        drop_color=(200, 200, 200),#雨滴颜色（灰）
                        blur_value=3,#雨滴模糊程度
                        brightness_coefficient=0.85,#整体亮度调整（<1变暗，>1变亮）
                        p=1,
                    ),
                ],
                p=1,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
        ),
    )


def load_yolo_label(label_path):
    """读取 YOLO 标签文件。"""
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
                raise ValueError(f"{label_path} 第 {line_no} 行不是 YOLO 格式")

            class_id = int(float(data[0]))
            bbox = [float(value) for value in data[1:]]

            class_labels.append(class_id)
            bboxes.append(bbox)

    return bboxes, class_labels


def save_yolo_label(label_path, bboxes, class_labels):
    """保存 YOLO 标签文件。"""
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


def augment_dataset(
    img_dir=IMG_DIR,
    label_dir=LABEL_DIR,
    save_img_dir=SAVE_IMG_DIR,
    save_label_dir=SAVE_LABEL_DIR,
):
    """批量增强图片和对应 YOLO 标签。"""
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"图片目录不存在: {img_dir}")

    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(save_label_dir, exist_ok=True)

    transform = build_transform()
    img_files = [
        f for f in os.listdir(img_dir) if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    for img_name in img_files:
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(
            label_dir,
            os.path.splitext(img_name)[0] + ".txt",
        )

        image = cv2.imread(img_path)
        if image is None:
            print(f"图片读取失败: {img_name}")
            continue

        try:
            bboxes, class_labels = load_yolo_label(label_path)
        except ValueError as exc:
            print(f"标签读取失败: {img_name}")
            print(exc)
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        try:
            transformed = transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels,
            )
        except Exception as exc:
            print(f"增强失败: {img_name}")
            print(exc)
            continue

        aug_image = cv2.cvtColor(transformed["image"], cv2.COLOR_RGB2BGR)
        aug_bboxes = transformed["bboxes"]
        aug_labels = transformed["class_labels"]

        save_img_path = os.path.join(save_img_dir, img_name)
        cv2.imwrite(save_img_path, aug_image)

        save_label_path = os.path.join(
            save_label_dir,
            os.path.splitext(img_name)[0] + ".txt",
        )
        save_yolo_label(
            save_label_path,
            aug_bboxes,
            aug_labels,
        )

        print(f"增强完成: {img_name}")

    print("\n全部天气增强完成！")


if __name__ == "__main__":
    augment_dataset()
