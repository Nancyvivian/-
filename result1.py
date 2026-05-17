import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"D:\\dataset\\runs\\detect\\train-4\\results.csv")

# 去掉空格列名（YOLO有时候会带空格）
df.columns = df.columns.str.strip()

plt.figure()

plt.plot(df['epoch'], df['train/box_loss'], label='train box loss')
plt.plot(df['epoch'], df['val/box_loss'], label='val box loss')

plt.legend()
plt.title('Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()