import os
import cv2
from tqdm import tqdm

from src.hair_removal import remove_hair
from src.color_constancy import gray_world
from src.normalize import normalize_image

def process_dataset(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for class_name in os.listdir(input_dir):
        class_path = os.path.join(input_dir, class_name)

        if not os.path.isdir(class_path):
            continue

        output_class_path = os.path.join(output_dir, class_name)
        os.makedirs(output_class_path, exist_ok=True)

        for img_name in tqdm(os.listdir(class_path), desc=class_name):
            img_path = os.path.join(class_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            # Step 1: Hair Removal
            img = remove_hair(img)

            # Step 2: Color Constancy
            img = gray_world(img)

            # Step 3: Normalization
            img = normalize_image(img)

            # Save Image
            save_path = os.path.join(output_class_path, img_name)
            cv2.imwrite(save_path, (img * 255).astype('uint8'))


def run_preprocessing():
    print("Processing TRAIN data...")
    process_dataset("data/raw/train", "data/processed/train")

    print("Processing TEST data...")
    process_dataset("data/raw/test", "data/processed/test")

    print("✅ Preprocessing Completed Successfully!")


if __name__ == "__main__":
    run_preprocessing()