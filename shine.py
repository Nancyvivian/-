import cv2
import albumentations as A

# ===== 读取图片 =====
img_path = r"D:\dataset\test_t\test_1\images\China_ (2).jpg"   # 改成你的图片路径
image = cv2.imread(img_path)

# ===== 定义增强 =====
transform = A.Compose([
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
])

# ===== 执行增强 =====
augmented = transform(image=image)
aug_img = augmented["image"]

# ===== 显示对比 =====
cv2.imshow("Original", image)
cv2.imshow("Rain", aug_img)
cv2.waitKey(0)
cv2.destroyAllWindows()