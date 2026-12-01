# Attention Is All You Need — from scratch in PyTorch

A readable, from-scratch implementation of the original Transformer from
[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762). Every class is
labelled with the paper section it implements, so you can read the code next
to the PDF.

No `nn.Transformer` and no `nn.MultiheadAttention`: everything is built from
`nn.Linear`, `nn.Embedding` and `nn.LayerNorm`.

## Project layout

```
attention-is-all-you-need/
├── transformer/
│   ├── attention.py    # 3.2  scaled dot-product + multi-head attention
│   ├── layers.py       # 3.1, 3.3–3.5  FFN, embeddings, positional encoding,
│   │                   #       residual + LayerNorm, encoder/decoder layers
│   ├── masks.py        # 3.2.3 padding mask + causal (subsequent) mask
│   ├── model.py        # Figure 1: the full encoder–decoder Transformer
│   ├── training.py     # 5.3–5.4 Adam, warmup LR schedule, label smoothing
│   └── decoding.py     # greedy decoding
├── examples/
│   └── reverse_task.py # small task: learn to reverse a sequence
├── tests/
│   └── test_shapes.py  # shape and behaviour checks
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt

python -m pytest tests -q          # 6 checks, ~15 s
python examples/reverse_task.py    # trains in ~1.5 min on CPU
```

Expected output from the example:

```
step  1500  loss 0.637  lr 2.28e-03
exact-match accuracy on 200 unseen sequences: 99.0%
src : [9, 8, 5, 17, 7, 12, 12, 8, 17, 7, 2]
pred: [7, 17, 8, 12, 12, 7, 17, 5, 8, 9, 2]
```

Options: `--steps`, `--vocab`, `--seq-len`, `--batch-size`, `--device cuda`,
`--pre-norm`.

## Using the model

```python
import torch
from transformer import Transformer, make_optimizer_and_scheduler, make_criterion, greedy_decode

model = Transformer(src_vocab=37000, tgt_vocab=37000)   # paper's base config
opt, sched = make_optimizer_and_scheduler(model, d_model=512, warmup=4000)
criterion = make_criterion(pad_idx=0, smoothing=0.1)

# src: (B, Ls)   tgt: (B, Lt) starting with BOS and ending with EOS
logits = model(src, tgt[:, :-1])                        # decoder input = target shifted right
loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
loss.backward(); opt.step(); sched.step(); opt.zero_grad()

out = greedy_decode(model, src, max_len=100, bos_idx=1, eos_idx=2)
```

## Paper → code map

| Paper    | What it is                                              | Code                                     |
| -------- | ------------------------------------------------------- | ---------------------------------------- |
| 3.2.1    | `softmax(QKᵀ/√d_k)·V`                                   | `attention.scaled_dot_product_attention` |
| 3.2.2    | h = 8 heads, d_k = d_v = 64, concat → W^O               | `attention.MultiHeadAttention`           |
| 3.3      | `max(0, xW₁+b₁)W₂+b₂`, d_ff = 2048                      | `layers.PositionwiseFeedForward`         |
| 3.4      | Learned embeddings × √d_model; shared with output layer | `layers.Embeddings`, `model.Transformer` |
| 3.5      | Sinusoidal positional encoding                          | `layers.PositionalEncoding`              |
| 3.1, 5.4 | `LayerNorm(x + Dropout(Sublayer(x)))`                   | `layers.SublayerConnection`              |
| 3.1      | Encoder layer: self-attn → FFN                          | `layers.EncoderLayer`                    |
| 3.1      | Decoder layer: masked self-attn → cross-attn → FFN      | `layers.DecoderLayer`                    |
| 3.2.3    | Causal mask (no looking ahead)                          | `masks.make_subsequent_mask`             |
| 5.3      | Adam(0.9, 0.98, 1e-9), warmup = 4000                    | `training.make_optimizer_and_scheduler`  |
| 5.4      | Label smoothing ε = 0.1                                 | `training.make_criterion`                |

### Base model hyperparameters (Table 3)

| N   | d_model | d_ff | h   | d_k = d_v | dropout | ε_ls |
| --- | ------- | ---- | --- | --------- | ------- | ---- |
| 6   | 512     | 2048 | 8   | 64        | 0.1     | 0.1  |

Learning rate: `lrate = d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)`

## Things to watch out for

- **The decoder input is the target shifted right.** It starts with BOS, and
  the labels are the same sequence shifted left by one position.
- **Cross-attention:** Q comes from the decoder; K and V come from the encoder output.
- **Weight sharing needs one shared vocabulary** for source and target (the
  paper uses joint BPE). For separate vocabularies, pass `share_embeddings=False`.
- **The loss stops falling at around 0.6 because of label smoothing.** Judge
  the model by accuracy or BLEU, not by the loss.
- **Post-norm vs pre-norm:** the paper uses post-norm. Pre-norm
  (`use_pre_norm=True`) is what most modern models use, because it trains more stably.
- Attention weights are stored on each `MultiHeadAttention` as `.attn`, so you
  can plot them after a forward pass.

## Differences from the paper

- Greedy decoding instead of beam search (the paper uses beam size 4 and
  length penalty α = 0.6).
- No checkpoint averaging. No batching by token count (the paper uses
  batches of ~25k source and ~25k target tokens).
- Xavier weight initialisation; the paper doesn't specify one.

## Next steps

1. Train a tokenizer (SentencePiece/BPE) on a real parallel corpus.
2. Group sentences of similar length into each batch, and pad within the batch.
3. Implement beam search with a length penalty.
4. Evaluate with BLEU (`sacrebleu`).

## Reference

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N.,
Kaiser, Ł., & Polosukhin, I. (2017). _Attention Is All You Need_. NeurIPS.
[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
