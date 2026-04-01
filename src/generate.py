import torch
import torch.nn.functional as F
import re
from . import config
from .model import KannadaNameGenerator

def is_valid_kannada_name(name):
    if name.endswith('\u0CCD'):
        return False
    consecutive_modifiers = re.compile(r'[\u0CBE-\u0CCC\u0CD5\u0CD6\u0CCD]{2,}')
    if consecutive_modifiers.search(name):
        return False
    if len(name) < 2:
        return False
    return True

def generate_names(model, itos, num_names=10, device='cpu'):
    model.eval()
    clean_names = []
    
    while len(clean_names) < num_names:
        out = []
        context = [0] * config.BLOCK_SIZE
        
        while True:
            x = torch.tensor([context]).to(device)
            with torch.no_grad():
                logits = model(x)
            
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1).item()
            context = context[1:] + [ix]
            
            if ix == 0:
                break
            out.append(itos[ix])
            
        name = ''.join(out)
        if is_valid_kannada_name(name) and name not in clean_names:
            clean_names.append(name)
            
    return clean_names

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        checkpoint = torch.load(config.MODEL_PATH, map_location=device, weights_only=False)
    except FileNotFoundError:
        print("Model not found! Please run 'python -m src.train' first.")
        exit()

    vocab_size = checkpoint['vocab_size']
    itos = checkpoint['itos']
    
    model = KannadaNameGenerator(vocab_size, config.EMB_DIM, config.HIDDEN_SIZE).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\n--- Generated Kannada Names ---")
    names = generate_names(model, itos, num_names=15, device=device)
    for n in names:
        print(n)