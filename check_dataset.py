
from PIL import Image

from prepare_hand_dataset import LANDMARK_SOURCE_ROOT


DATASET_PATH = LANDMARK_SOURCE_ROOT

print("Checking ASL Dataset...\n")

if not DATASET_PATH.exists():
    print("ERROR: Dataset folder not found!")
    print("Expected path:", DATASET_PATH.resolve())
    raise SystemExit(1)

classes = sorted([
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

print("Number of classes:", len(classes))
print("\nClasses:", classes)

total_images = 0

for class_name in classes:
    class_path = DATASET_PATH / class_name

    images = [
        file for file in class_path.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    total_images += len(images)

    print(f"{class_name}: {len(images)} images")

    if images:
        image_path = images[0]
        try:
            with Image.open(image_path) as img:
                img.verify()
                print(f"  Sample image size: {img.size}")
        except (OSError, ValueError) as error:
            print(f"  Warning: could not read sample image {image_path.name}: {error}")

print("\nTotal images:", total_images)
print("\nDataset inspection completed!")
