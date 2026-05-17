import os
import cv2
import albumentations as A

# ===== 路径 =====
img_dir = r"D:\dataset\test_t\test_1\images"
label_dir = r"D:\dataset\test_t\test_1\annotations"

save_img_dir = r"D:\dataset\test_t\test_2\images"
save_label_dir = r"D:\dataset\test_t\test_2\annotations"

os.makedirs(save_img_dir, exist_ok=True)
os.makedirs(save_label_dir, exist_ok=True)


# ===== 构建增强策略(光照变化（独立）+天气变化（独立）) =====
def build_transform():
    return A.Compose([
        # ===== 光照变化 =====
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,   #亮度变化范围
                contrast_limit=0.2,     #对比度变化范围
                p=1.0                   #百分百应用概率
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,       # 小范围颜色变化
                sat_shift_limit=20,       # 饱和度变化
                val_shift_limit=10,       # 亮度微调
                p=1.0
            ),
            #A.CLAHE(p=1.0),#局部对比度增强（类似于局部直方图均衡化）
        ], p=0.8),

        # ===== 天气变化 =====
        A.OneOf([
            #阴影
            A.RandomShadow(
                shadow_roi=(0, 0.5, 1, 1),  #(x_min, y_min, x_max, y_max)
                num_shadows_lower=1,        #最少一块
                num_shadows_upper=2,
                shadow_dimension=5,         #生成阴影时多边形的边数（复杂度） 
                p=0.5
            ),
            #雾
            A.RandomFog(
                fog_coef_lower=0.1, 
                fog_coef_upper=0.3, 
                alpha_coef=0.1,     #控制雾的“透明度叠加程度”，越大越明显
                p=0.3
            ),
            #雨
            A.RandomRain(
                slant_lower=-10,    #倾斜角度逆时针
                slant_upper=10,     #倾斜角度顺时针
                drop_length=10,     #雨滴长度
                drop_width=1,       #雨滴宽度
                drop_color=(200, 200, 200),#颜色
                blur_value=3,       #动态模糊（越大越模糊）
                brightness_coefficient=0.9, #1.0 → 不变，<1 → 变暗，1 → 变亮
                p=0.3                       #应用概率
            ),
        ], p=0.8),
    

'''
        # ===== 几何变化 =====
        A.HorizontalFlip(p=0.5),      #有50%概率把图片左右镜像

        A.Affine(
            translate_percent=0.03,   #平移范围（相对于图像尺寸的百分比）
            scale=(0.95, 1.05),       #缩放范围
            rotate=(-10, 10),         #旋转角度范围
            p=0.3                     #概率
        ),
'''

    ], bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels']
    ))


# ===== 读取 YOLO 标签 =====
def load_yolo_label(txt_path):
    bboxes = []
    labels = []

    with open(txt_path, 'r') as f:
        for line in f.readlines():
            cls, x, y, w, h = map(float, line.strip().split())
            bboxes.append([x, y, w, h])
            labels.append(int(cls))

    return bboxes, labels


# ===== 保存 YOLO 标签 =====
def save_yolo_label(txt_path, bboxes, labels):
    with open(txt_path, 'w') as f:
        for bbox, cls in zip(bboxes, labels):
            f.write(f"{cls} {' '.join(map(str, bbox))}\n")


# ===== 主流程 =====
def augment_dataset(augment_times=3):
    transform = build_transform()  # 只创建一次（更高效）

    for img_name in os.listdir(img_dir):

        if not img_name.endswith(('.jpg', '.png')):
            continue

        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(
            label_dir,
            img_name.replace('.jpg', '.txt').replace('.png', '.txt')
        )

        # 没标签直接跳过（检测任务必须）
        if not os.path.exists(label_path):
            continue

        image = cv2.imread(img_path)
        bboxes, labels = load_yolo_label(label_path)

        # ===== 每张图做多次增强 =====
        for i in range(augment_times):

            augmented = transform(
                image=image,
                bboxes=bboxes,
                class_labels=labels
            )

            aug_img = augmented['image']
            aug_boxes = augmented['bboxes']
            aug_labels = augmented['class_labels']

            # ===== 新文件名 =====
            new_name = img_name.replace('.', f"_aug{i}.")

            # ===== 保存 =====
            cv2.imwrite(os.path.join(save_img_dir, new_name), aug_img)

            save_yolo_label(
                os.path.join(
                    save_label_dir,
                    new_name.replace('.jpg', '.txt').replace('.png', '.txt')
                ),
                aug_boxes,
                aug_labels
            )

    print("✅ 数据增强完成！")


# ===== 运行 =====
if __name__ == "__main__":
    augment_dataset(augment_times=3)