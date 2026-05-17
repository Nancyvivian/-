import os
#检查是不是没有D30
labels_path = r"D:\dataset\labels\val"

target_class = 3  # 假设D30对应class id = 3

found = False

for file in os.listdir(labels_path):
    if file.endswith(".txt"):
        file_path = os.path.join(labels_path, file)
        
        with open(file_path, "r") as f:
            for line in f.readlines():
                cls = int(line.split()[0])
                if cls == target_class:
                    print(f"Found in: {file}")
                    found = True

if not found:
    print("❌ 没有找到 D30 (class id = 3)")
else:
    print("✅ 存在 D30")