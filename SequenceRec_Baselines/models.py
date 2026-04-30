import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos = nn.Embedding(max_len, d_model)

    def forward(self, x):
        b, s, _ = x.shape
        idx = torch.arange(s, device=x.device).unsqueeze(0).expand(b, s)
        return x + self.pos(idx)


class SASRec(nn.Module):
    def __init__(self, num_items: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, max_len: int = 50, dropout: float = 0.2):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)
        self.pe = PositionalEncoding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids):
        x = self.item_emb(input_ids)
        x = self.pe(x)
        s = input_ids.size(1)
        mask = torch.triu(torch.ones(s, s, device=input_ids.device), diagonal=1).bool()
        pad_mask = input_ids.eq(0)
        x = self.encoder(x, mask=mask, src_key_padding_mask=pad_mask)
        x = self.norm(x)
        return x

    def logits_last(self, input_ids):
        h = self.forward(input_ids)
        last_idx = input_ids.ne(0).sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        last = h[batch_idx, last_idx, :]
        logits = torch.matmul(last, self.item_emb.weight.t())
        return logits


class BERT4Rec(nn.Module):
    def __init__(self, num_items: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, max_len: int = 50, dropout: float = 0.2):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)
        self.pe = PositionalEncoding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids):
        x = self.item_emb(input_ids)
        x = self.pe(x)
        pad_mask = input_ids.eq(0)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)
        return x

    def logits_all(self, input_ids):
        h = self.forward(input_ids)
        logits = torch.matmul(h, self.item_emb.weight.t())
        return logits

    def logits_last(self, input_ids):
        h = self.forward(input_ids)
        last = h[:, -1, :]
        logits = torch.matmul(last, self.item_emb.weight.t())
        return logits

