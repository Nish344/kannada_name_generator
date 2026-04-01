import os

# Base directory mapping
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
MODEL_PATH = os.path.join(BASE_DIR, "models", "kannada_gru_v1.pth")

# Hyperparameters
BLOCK_SIZE = 8      # Context window length
EMB_DIM = 64        # Embedding dimension size
HIDDEN_SIZE = 256   # GRU hidden state size
BATCH_SIZE = 256
EPOCHS = 10000
LEARNING_RATE = 0.001