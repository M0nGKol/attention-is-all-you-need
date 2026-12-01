import torch

from .masks import make_pad_mask, make_subsequent_mask


@torch.no_grad()
def greedy_decode(model, src, max_len, bos_idx, eos_idx):
    model.eval()
    src_mask = make_pad_mask(src, model.pad_idx)
    memory = model.encode(src, src_mask)  # encoder runs once
    ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
    for _ in range(max_len - 1):
        tgt_mask = make_subsequent_mask(ys.size(1), src.device)
        out = model.decode(memory, src_mask, ys, tgt_mask)
        next_tok = model.generator(out[:, -1]).argmax(-1, keepdim=True)
        ys = torch.cat([ys, next_tok], dim=1)
        if (next_tok == eos_idx).all():
            break
    return ys
