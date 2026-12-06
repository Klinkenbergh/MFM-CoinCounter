import os
import random
import shutil
import kagglehub

path = kagglehub.dataset_download("janstaffa/euro-coins-dataset", output_dir='dataset')

print("Path to dataset files:", path)

images_path = os.path.join(path, "images")
labels_path = os.path.join(path, "labels")

image_train_folder = os.path.join(images_path, "train")
image_val_folder = os.path.join(images_path, "val")
label_train_folder = os.path.join(labels_path, "train")
label_val_folder = os.path.join(labels_path, "val")

image_names = os.listdir(images_path)

random.seed(42)
random.shuffle(image_names)

n_train = int(len(image_names) * 0.75)
train_image_names = image_names[:n_train]
val_image_names = image_names[n_train:]
train_label_names = [name.removesuffix(".jpg")+".txt" for name in train_image_names]
val_label_names = [name.removesuffix(".jpg")+".txt" for name in val_image_names]
print(f"Number of training images: {len(train_image_names)}")
print(f"Number of validation images: {len(val_image_names)}")

def move_files(source_dir: str, files: list, dest_subfolder: str):
    if not os.path.exists(dest_subfolder):
        os.makedirs(dest_subfolder)

    for filename in files:
        source_path = os.path.join(source_dir, filename)
        dest_path = os.path.join(dest_subfolder, filename)

        if os.path.isfile(source_path):
            shutil.move(source_path, dest_path)

# move train images
move_files(images_path, train_image_names, image_train_folder)
move_files(labels_path, train_label_names, label_train_folder)

move_files(images_path, val_image_names, image_val_folder)
move_files(labels_path, val_label_names, label_val_folder)
