import os
from PIL import Image

root = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\train"

bad_files = []

for cls in os.listdir(root):
    class_path = os.path.join(root, cls)
    if os.path.isdir(class_path):
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except:
                bad_files.append(img_path)

print("===== CORRUPTED IMAGES =====")
print("Total Corrupted Images:", len(bad_files))
