import math
import torch.nn as nn


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        # Paper sets illegal connections to -inf; -1e9 does the same without NaNs.
        scores = scores.masked_fill(~mask, -1e9)
    attn = scores.softmax(dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return attn @ v, attn


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model=512, h=8, dropout=0.1):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"
        self.h, self.d_k = h, d_model // h  # base model: d_k = d_v = 64
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # last attention weights, kept for visualisation

    def forward(self, query, key, value, mask=None):
        B = query.size(0)

        def split(x, proj):  # (B, L, d_model) -> (B, h, L, d_k)
            return proj(x).view(B, -1, self.h, self.d_k).transpose(1, 2)

        q, k, v = split(query, self.w_q), split(key, self.w_k), split(value, self.w_v)
        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)  # concat heads
        return self.w_o(out)
