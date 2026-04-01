import os
import torch
from . import config

def load_data():
    boy_names_path = os.path.join(config.DATA_DIR, "boynamesKN2")
    girl_names_path = os.path.join(config.DATA_DIR, "girlnamesKN2")
    
    with open(boy_names_path, 'r', encoding='utf-8') as f:
        boy_names = f.read().splitlines()
    with open(girl_names_path, 'r', encoding='utf-8') as f:
        girl_names = f.read().splitlines()
        
    all_names = boy_names + girl_names
    # Filter out empty strings and strip whitespaces
    words = [w.strip() for w in all_names if len(w.strip()) > 0]
    return words

def build_vocab(words):
    chars = sorted(list(set(''.join(words))))
    stoi = {s: i+1 for i, s in enumerate(chars)}
    stoi['.'] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos, len(itos)

def create_dataset(words, stoi):
    X, Y = [], []
    for w in words:
        context = [0] * config.BLOCK_SIZE
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)