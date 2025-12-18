import zipfile
import os
import sys

# Path to the directory where the .whl files are stored
wheel_dir = os.path.join(os.path.dirname(__file__), "vendor")

# Scan for all .whl files in the directory
wheel_files = [f for f in os.listdir(wheel_dir) if f.endswith(".whl")]

# Extract each wheel file and add its path to sys.path
for wheel in wheel_files:
    wheel_path = os.path.join(wheel_dir, wheel)
    extract_dir = os.path.join(wheel_dir, wheel.replace(".whl", ""))

    # Extract the .whl file
    with zipfile.ZipFile(wheel_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    # Add the extracted directory to sys.path so that Python can find the modules
    sys.path.append(extract_dir)

    # Debug: Print the extracted files
    print(f"Extracted files from {wheel}:")
    for root, dirs, files in os.walk(extract_dir):
        for file in files:
            print(f"  {file}")

# =============================

from tensordict import TensorDict
import random
# =============================
# NormalisedBoard
import copy
# =============================
# CNNBot
from tensordict.nn import TensorDictModule, InteractionType
from torchrl.modules import ActorValueOperator, ValueOperator, ProbabilisticActor, MaskedCategorical

if __name__ == "__main__":
    print(f"test_import.py runs successfully ...")
