import os
import random
import shutil

# ========= 修改国家的地址 =========
image_dir = r"D:\毕设数据集\抽取数据\India\images"
ann_dir = r"D:\毕设数据集\抽取数据\India\annotations\txt"

output_dir = r"D:\dataset"

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15
# ===================================

# 获取所有图片
images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
print(f"总图片数: {len(images)}")

# 打乱顺序
random.shuffle(images)

# 计算数量
total = len(images)
train_num = int(total * train_ratio)
val_num = int(total * val_ratio)

train_imgs = images[:train_num]
val_imgs = images[train_num:train_num + val_num]
test_imgs = images[train_num + val_num:]

def copy_files(img_list, split_name):
    img_out = os.path.join(output_dir, split_name, "images")
    ann_out = os.path.join(output_dir, split_name, "annotations")

    os.makedirs(img_out, exist_ok=True)
    os.makedirs(ann_out, exist_ok=True)

    for img_name in img_list:
        img_path = os.path.join(image_dir, img_name)

        # 对应 annotation（自动匹配 xml/txt）
        base_name = os.path.splitext(img_name)[0]
        ann_path_xml = os.path.join(ann_dir, base_name + ".xml")
        ann_path_txt = os.path.join(ann_dir, base_name + ".txt")

        # 拷贝图片
        shutil.copy(img_path, img_out)

        # 拷贝标注（存在才拷贝）
        if os.path.exists(ann_path_xml):
            shutil.copy(ann_path_xml, ann_out)
        elif os.path.exists(ann_path_txt):
            shutil.copy(ann_path_txt, ann_out)
        else:
            print(f"⚠️ 没有标注: {img_name}")

# 执行划分
copy_files(train_imgs, "train")
copy_files(val_imgs, "val")
copy_files(test_imgs, "test")

print("✅ 数据集划分完成！")