import os
import random
import matplotlib.pyplot as plt
from PIL import Image

root = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\train"

classes = [cls for cls in os.listdir(root) if os.path.isdir(os.path.join(root, cls))]

plt.figure(figsize=(8,8))

for i in range(9):
    cls = random.choice(classes)
    img_name = random.choice(os.listdir(os.path.join(root, cls)))
    img_path = os.path.join(root, cls, img_name)

    img = Image.open(img_path)

    plt.subplot(3,3,i+1)
    plt.imshow(img)
    plt.title(cls[:15])
    plt.axis("off")

plt.tight_layout()
plt.show()
