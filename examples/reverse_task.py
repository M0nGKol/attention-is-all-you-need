"""Sanity check: teach a small Transformer to REVERSE a sequence of random tokens.

Reversal forces real use of attention (output token i depends on input token
L-1-i), so it is a good test before moving to real translation data.

    python examples/reverse_task.py              # ~1.5 min on CPU
    python examples/reverse_task.py --steps 3000 --device cuda
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformer import Transformer, greedy_decode, make_criterion, make_optimizer_and_scheduler  # noqa: E402

PAD, BOS, EOS = 0, 1, 2


def make_batch(batch_size, seq_len, vocab, device):
    body = torch.randint(3, vocab, (batch_size, seq_len), device=device)
    eos = torch.full((batch_size, 1), EOS, device=device)
    bos = torch.full((batch_size, 1), BOS, device=device)
    src = torch.cat([body, eos], 1)
    tgt = torch.cat([bos, body.flip(1), eos], 1)
    return src, tgt[:, :-1], tgt[:, 1:]  # source, decoder input (shifted right), labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--vocab", type=int, default=20)
    p.add_argument("--seq-len", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pre-norm", action="store_true", help="use pre-norm instead of the paper's post-norm")
    args = p.parse_args()

    torch.manual_seed(0)
    d_model = 128
    model = Transformer(args.vocab, args.vocab, N=2, d_model=d_model, d_ff=512, h=4,
                        dropout=0.1, pad_idx=PAD, use_pre_norm=args.pre_norm).to(args.device)
    opt, sched = make_optimizer_and_scheduler(model, d_model=d_model, warmup=400)
    criterion = make_criterion(PAD, smoothing=0.1)
    print(f"device: {args.device}   params: {sum(p.numel() for p in model.parameters()):,}")

    for step in range(1, args.steps + 1):
        model.train()
        src, tgt_in, tgt_out = make_batch(args.batch_size, args.seq_len, args.vocab, args.device)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}  lr {sched.get_last_lr()[0]:.2e}")

    src, _, tgt_out = make_batch(200, args.seq_len, args.vocab, args.device)
    pred = greedy_decode(model, src, max_len=args.seq_len + 2, bos_idx=BOS, eos_idx=EOS)[:, 1:]
    exact = (pred[:, : tgt_out.size(1)] == tgt_out).all(1).float().mean().item()
    print(f"\nexact-match accuracy on 200 unseen sequences: {exact:.1%}")
    print("src :", src[0].tolist())
    print("pred:", pred[0].tolist())


if __name__ == "__main__":
    main()
