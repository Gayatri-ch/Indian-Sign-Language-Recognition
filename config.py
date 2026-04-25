import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "own-data", "own-data")
MODEL_PATH = os.path.join(BASE_DIR, "model.h5")

# Model configurations
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 26  # A-Z

# Threshold for confidence
CONFIDENCE_THRESHOLD = 0.6
