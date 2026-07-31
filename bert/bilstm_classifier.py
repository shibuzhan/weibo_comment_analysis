import torch
import torch.nn as nn

from path_setup import PROJECT_ROOT
from config import Config


class BilstmClassifier(nn.Module):
    """BiLSTM student model used for BERT knowledge distillation."""

    def __init__(self):
        super().__init__()
        conf = Config()
        self.embedding = nn.Embedding(conf.vocab_size, conf.embedding_dim)
        self.lstm = nn.LSTM(
            input_size=conf.embedding_dim,
            hidden_size=conf.hidden_size,
            num_layers=conf.num_layers,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(conf.dropout)
        self.fc = nn.Linear(conf.hidden_size * 2, conf.class_num)

    def forward(self, input_ids, attention_mask):
        embeddings = self.embedding(input_ids)
        embeddings = embeddings * attention_mask.unsqueeze(-1).to(embeddings.dtype)
        lstm_output, _ = self.lstm(embeddings)
        # Each sequence has a different number of real tokens.  Using the
        # fixed final position would select padding for short texts.
        last_indices = attention_mask.sum(dim=1).clamp_min(1).long() - 1
        batch_indices = torch.arange(lstm_output.size(0), device=lstm_output.device)
        last_hidden = lstm_output[batch_indices, last_indices]
        return self.fc(self.dropout(last_hidden))
