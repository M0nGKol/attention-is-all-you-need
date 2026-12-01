import torch
import torch.nn as nn


def make_optimizer_and_scheduler(model, d_model=512, warmup=4000, factor=1.0):

    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

    def noam(step):
        step = max(step, 1)
        return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=noam)
    return opt, sched


def make_criterion(pad_idx, smoothing=0.1):

    return nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=smoothing)
