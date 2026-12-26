IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS_CNN = 25
EPOCHS_SEQUENCE = 10
SEQUENCE_LENGTH = 5

DATASET_DIR = "dataset"

TRAIN_DIR = "dataset/Training"
VALIDATION_DIR = "dataset/Validation"
TEST_DIR = "dataset/Testing"

CLASS_NAMES = ["Empty", "Low", "Medium", "High", "Traffic Jam"]

GREEN_TIME_RULES = {
    "Empty": 10,
    "Low": 20,
    "Medium": 35,
    "High": 50,
    "Traffic Jam": 70
}