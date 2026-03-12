import os

root = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\train"

class_counts = {}

for cls in os.listdir(root):
    class_path = os.path.join(root, cls)
    if os.path.isdir(class_path):
        class_counts[cls] = len(os.listdir(class_path))

sorted_classes = sorted(class_counts.items(), key=lambda x: x[1])

print("===== LOWEST 5 CLASSES =====")
for item in sorted_classes[:5]:
    print(item)

print("\n===== HIGHEST 5 CLASSES =====")
for item in sorted_classes[-5:]:
    print(item)
