import torch
import torch.nn.functional as F

from typing import Optional


def _logits_of(outputs):
    """The logits, whether `outputs` is a model output or a bare tensor.

    `Trainer.compute_loss` hands `compute_loss_func` the model's full output
    object, not the logits -- these losses accept either so they can also be
    called directly from a test.
    """
    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "logits"):
        return outputs.logits
    return outputs["logits"]


def _shift(outputs, labels):
    logits = _logits_of(outputs)
    return logits[..., :-1, :], labels[..., 1:]


def perplexity_loss(outputs, labels, num_items_in_batch=None):
    shift_logits, shift_labels = _shift(outputs, labels)

    vocab_size = shift_logits.size(-1)
    flat_logits = shift_logits.reshape(-1, vocab_size)
    flat_labels = shift_labels.reshape(-1)

    ce_per_token = F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=-100,
        reduction="mean"
    )

    ppl = torch.exp(ce_per_token)
    return ppl
