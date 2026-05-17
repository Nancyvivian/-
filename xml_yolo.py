import os
import xml.etree.ElementTree as ET

# ====== 地址 ======
xml_dir = r"D:\毕设数据集\抽取数据\US\annotations\xmls"
img_dir = r"D:\毕设数据集\抽取数据\US\images"   # 用于读取图片尺寸
txt_dir = r"D:\毕设数据集\抽取数据\US\annotations\txt"

classes = ["D00", "D10", "D20", "D30"]   # 按类别改
# =========================

os.makedirs(txt_dir, exist_ok=True)

def convert_box(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]

    xmin, xmax, ymin, ymax = box

    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0
    w = xmax - xmin
    h = ymax - ymin

    return (
        x_center * dw,
        y_center * dh,
        w * dw,
        h * dh
    )

for xml_file in os.listdir(xml_dir):
    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(xml_dir, xml_file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 读取图像尺寸
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    txt_path = os.path.join(txt_dir, xml_file.replace(".xml", ".txt"))

    with open(txt_path, "w") as f:
        for obj in root.iter("object"):

            cls = obj.find("name").text.strip()

            # 跳过不需要的类别
            if cls not in classes:
                continue

            cls_id = classes.index(cls)

            xmlbox = obj.find("bndbox")
            xmin = float(xmlbox.find("xmin").text)
            xmax = float(xmlbox.find("xmax").text)
            ymin = float(xmlbox.find("ymin").text)
            ymax = float(xmlbox.find("ymax").text)

            bbox = convert_box((w, h), (xmin, xmax, ymin, ymax))

            f.write(f"{cls_id} {' '.join([str(round(x,6)) for x in bbox])}\n")

print("✅ XML → YOLO 转换完成！")