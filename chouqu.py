import os
import random
import shutil

def random_sample_dataset(
    images_dir,
    labels_dir,
    output_images_dir,
    output_labels_dir,
    sample_num=100,
    with_label_only=True  # 是否只抽有标注的
):
    # 创建输出目录
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)

    # 获取所有图片
    image_files = [
        f for f in os.listdir(images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    print(f"总图片数: {len(image_files)}")

    valid_images = []

    # 筛选有无标注
    for img in image_files:
        label_name = os.path.splitext(img)[0] + ".xml" #格式是xml，如果是txt则改成txt·
        label_path = os.path.join(labels_dir, label_name)

        if with_label_only:
            if os.path.exists(label_path):
                valid_images.append(img)
        else:
            valid_images.append(img)

    print(f"可用图片数: {len(valid_images)}")

    # 防止抽样数量超过
    if sample_num > len(valid_images):
        print("⚠️ 样本数大于可用数据，自动调整")
        sample_num = len(valid_images)

    # 随机抽取
    sampled_images = random.sample(valid_images, sample_num)

    # 开始复制
    count = 0
    for img in sampled_images:
        img_path = os.path.join(images_dir, img)
        shutil.copy(img_path, os.path.join(output_images_dir, img))

        label_name = os.path.splitext(img)[0] + ".xml"
        label_path = os.path.join(labels_dir, label_name)

        if os.path.exists(label_path):
            shutil.copy(label_path, os.path.join(output_labels_dir, label_name))
        else:
            # 没有标注的情况（如果允许）
            print(f"无标注: {img}")

        count += 1

    print(f"✅ 抽取完成: {count} 张")

if __name__ == "__main__":
    random_sample_dataset(
        images_dir=r"D:\毕设数据集\原始数据\US\train\images",
        labels_dir=r"D:\毕设数据集\原始数据\US\train\annotations\xmls",
        output_images_dir=r"D:\毕设数据集\dataset\US\images",
        output_labels_dir=r"D:\毕设数据集\dataset\US\annotations",
        sample_num=600,
        with_label_only=True
    )