
import os
import shutil
import random
from tqdm import tqdm

base_path = '../data'
splits = ['train', 'val', 'test']
classes = ['Clean', 'Dusty', 'Bird-Drop', 'Electrical-Damage', 'Physical-Damage', 'Snow-Covered']

for split in splits:
    for cls in classes:
        os.makedirs(os.path.join(base_path, split, cls), exist_ok=True)


# Source directory (all images are stored here class-wise)
source_dir = '../Faulty_solar_panel'  # adjust if your notebook is deeper

# Destination base directory
dest_base = '../data'  # change if needed
splits = ['train', 'val', 'test']
split_ratio = [0.7, 0.15, 0.15]  # train, val, test

# Classes
classes = ['Clean', 'Dusty', 'Bird-Drop', 'Electrical-Damage', 'Physical-Damage', 'Snow-Covered']
# Create folders
for split in splits:
    for cls in classes:
        os.makedirs(os.path.join(dest_base, split, cls), exist_ok=True)

# Split and copy images
for cls in classes:
    cls_path = os.path.join(source_dir, cls)
    images = os.listdir(cls_path)
    images = [img for img in images if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)

    n_total = len(images)
    n_train = int(n_total * split_ratio[0])
    n_val = int(n_total * split_ratio[1])

    split_data = {
        'train': images[:n_train],
        'val': images[n_train:n_train + n_val],
        'test': images[n_train + n_val:]
    }

    for split in splits:
        for img_name in tqdm(split_data[split], desc=f"{cls} -> {split}"):
            src = os.path.join(cls_path, img_name)
            dst = os.path.join(dest_base, split, cls, img_name)
            shutil.copy2(src, dst)
