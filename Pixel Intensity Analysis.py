import os
import numpy as np
from PIL import Image

root = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\train"

pixel_means = []

for cls in os.listdir(root)[:20]:
    class_path = os.path.join(root, cls)
    if os.path.isdir(class_path):
        for img_name in os.listdir(class_path)[:5]:
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path)
                img = np.array(img)
                pixel_means.append(img.mean())
            except:
                pass

print("===== AVERAGE PIXEL INTENSITY =====")
print(sum(pixel_means) / len(pixel_means))
