import os
from PIL import Image

root = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\train"

ratios = []

for cls in os.listdir(root)[:20]:
    class_path = os.path.join(root, cls)
    if os.path.isdir(class_path):
        for img_name in os.listdir(class_path)[:5]:
            img_path = os.path.join(class_path, img_name)
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    ratios.append(w / h)
            except:
                pass

print("===== SAMPLE ASPECT RATIOS =====")
print(ratios[:10])
