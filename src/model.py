import torch.nn as nn

class KannadaNameGenerator(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.emb(x)             
        out, hidden = self.gru(x)   
        logits = self.fc(out[:, -1, :]) 
        return logits