# Author: Daniele Faggi
# Extracted from kan-image-iot scripts/prepare_dataset.py at
# 330395f7a9406e73d8501a68c9b2daae2747b6af.

import os

from PIL import Image


def copy_resize_images(coco_data, selected_ids, input_dir, output_dir, size=(224, 224)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    id_to_filename = {img['id']: img['file_name'] for img in coco_data['images']}
    for img_id in selected_ids:
        filename = id_to_filename[img_id]
        parts = filename.split("_")
        folder = parts[1]
        src_path = os.path.join(input_dir, folder, filename)
        dst_path = os.path.join(output_dir, filename)
        if os.path.exists(src_path):
            if not os.path.exists(dst_path):
                try:
                    img = Image.open(src_path).convert('RGB')
                    # Resize image according to resize type used in MobileNetV2 training
                    img = img.resize(size, Image.Resampling.LANCZOS)
                    img.save(dst_path)
                except Exception as e:
                    print(f"Errore con {src_path}: {e}")        
        else:
            print(f"Warning: Source image does not exist: {src_path}")
