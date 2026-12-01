"""Quick checks that every component produces the right shapes and behaviour.

    python -m pytest tests -q
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformer import (  # noqa: E402
    MultiHeadAttention,
    PositionalEncoding,
    Transformer,
    make_optimizer_and_scheduler,
    make_subsequent_mask,
    scaled_dot_product_attention,
)


def test_attention_weights_sum_to_one():
    q = k = v = torch.randn(2, 4, 5, 16)
    out, attn = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 4, 5, 16)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 4, 5), atol=1e-5)


def test_causal_mask_blocks_future():
    q = k = v = torch.randn(1, 1, 4, 8)
    _, attn = scaled_dot_product_attention(q, k, v, mask=make_subsequent_mask(4))
    assert torch.all(attn[0, 0].triu(diagonal=1) < 1e-6)


def test_multi_head_shape():
    mha = MultiHeadAttention(d_model=64, h=8)
    x = torch.randn(3, 7, 64)
    assert mha(x, x, x).shape == (3, 7, 64)


def test_positional_encoding_values():
    pe = PositionalEncoding(d_model=8, dropout=0.0)
    out = pe(torch.zeros(1, 3, 8))
    assert torch.allclose(out[0, 0, 0::2], torch.zeros(4))  # sin(0) = 0
    assert torch.allclose(out[0, 0, 1::2], torch.ones(4))   # cos(0) = 1


def test_base_model_forward_and_weight_sharing():
    model = Transformer(src_vocab=100, tgt_vocab=100)  # paper's base config
    src, tgt = torch.randint(3, 100, (2, 9)), torch.randint(3, 100, (2, 6))
    assert model(src, tgt).shape == (2, 6, 100)
    assert model.generator.weight is model.src_embed[0].lut.weight
    assert model.tgt_embed[0].lut.weight is model.src_embed[0].lut.weight


def test_lr_schedule_peaks_at_warmup():
    model = torch.nn.Linear(2, 2)
    opt, sched = make_optimizer_and_scheduler(model, d_model=512, warmup=4000)
    lrs = []
    for _ in range(8000):
        opt.step()
        sched.step()
        lrs.append(sched.get_last_lr()[0])
    peak = max(range(len(lrs)), key=lrs.__getitem__)
    assert abs((peak + 1) - 4000) <= 1
