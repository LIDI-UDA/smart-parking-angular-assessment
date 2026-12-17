import argparse
from pathlib import Path # used to work with file paths
import shutil # used to copy and move files
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir

# This script removes the images listed in the blacklist file
# of the original dataset in order to eliminate outliers (images
# that contain cars outside the parking slots)
# and moves them from the original dataset to a "deleted_images" folder

# PATH CONFIGURATION
#-----------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Move outlier images according to the blacklist")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)

DATA_DIR = PATHS.dataset_dir
DELETED_DIR = PATHS.deleted_images_dir
BLACKLIST_FILE = PATHS.blacklist_file

#print("DIRECTORY: ", DATA_DIR)

DELETED_DIR.mkdir(parents=True, exist_ok=True) # create the folder if it does not exist; do nothing if it already exists

# LOAD THE BLACKLIST
#---------------------
with open(BLACKLIST_FILE, "r", encoding="utf-8") as f:
    blacklist = [line.strip() for line in f if line.strip()]

print(f"Images in blacklist: {len(blacklist)}")

moved = 0
missing = 0

# MOVE FILES
for name in blacklist:
    src = DATA_DIR/name
    dst = DELETED_DIR/name
    if src.exists():
        shutil.move(src, dst)
        moved+=1
    else:
        missing+=1
        print(f"Image not found -> {name}")

print("\n =======ELIMIACION COMPRETADA=======")
print(f"Number of images removed: {moved}")
print(f"Number of images not found: {missing}")
print(f"Folder of removed images: {DELETED_DIR}")
