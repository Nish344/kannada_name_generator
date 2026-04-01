import torch
import torch.nn.functional as F
import os
from . import config
from .dataset import load_data, build_vocab, create_dataset
from .model import KannadaNameGenerator

def train():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Prepare Data
    words = load_data()
    stoi, itos, vocab_size = build_vocab(words)
    X, Y = create_dataset(words, stoi)
    X, Y = X.to(device), Y.to(device)

    # Initialize Model
    model = KannadaNameGenerator(vocab_size, config.EMB_DIM, config.HIDDEN_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Train
    print("Starting training...")
    for i in range(config.EPOCHS):
        ix = torch.randint(0, X.shape[0], (config.BATCH_SIZE,))
        xb, yb = X[ix], Y[ix]
        
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        
        if (i+1) % 500 == 0:
            print(f"Epoch {i+1}/{config.EPOCHS} | Loss: {loss.item():.4f}")

    # Save Checkpoint
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'stoi': stoi,
        'itos': itos,
        'vocab_size': vocab_size
    }
    torch.save(checkpoint, config.MODEL_PATH)
    print(f"Model and vocabulary saved to {config.MODEL_PATH}")

if __name__ == "__main__":
    train()