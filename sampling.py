import os
import random
import shutil
from pathlib import Path

def sample_dataset(
    image_dir,
    annotation_dir,
    output_image_dir,
    output_annotation_dir,
    sample_num,
    image_suffixes=('.jpg', '.png', '.jpeg'),
    ann_suffix='.xml'   # xml就改成 '.xml'
):
    # 创建输出目录
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_annotation_dir, exist_ok=True)

    # 获取所有图片
    image_paths = []
    for suffix in image_suffixes:
        image_paths.extend(Path(image_dir).glob(f'*{suffix}'))

    image_paths = list(image_paths)

    if sample_num > len(image_paths):
        raise ValueError(f"数据集只有 {len(image_paths)} 张图，抽不了 {sample_num} 张")

    # 随机抽样
    sampled_images = random.sample(image_paths, sample_num)

    for img_path in sampled_images:
        # 复制图片
        shutil.copy(img_path, Path(output_image_dir) / img_path.name)

        # 找对应标注
        ann_name = img_path.stem + ann_suffix
        ann_path = Path(annotation_dir) / ann_name

        if ann_path.exists():
            shutil.copy(ann_path, Path(output_annotation_dir) / ann_name)
        else:
            print(f"⚠️ 警告：没有找到标注 {ann_name}")

    print(f"✅ 抽取完成：{sample_num} 张图片 + 对应标注")


# ================= 使用示例 =================
if __name__ == "__main__":
    sample_dataset(
        image_dir=r"D:\dataset\images",
        annotation_dir=r"D:\dataset\annotations",
        output_image_dir=r"D:\sampled\images",
        output_annotation_dir=r"D:\sampled\annotations",
        sample_num=1000,   # 抽取数量
        ann_suffix='.txt'  # YOLO是.txt，VOC是.xml
    )