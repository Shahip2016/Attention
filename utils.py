import torch

def subsequent_mask(size: int) -> torch.Tensor:
    """
    Mask out subsequent positions.
    Returns a (1, size, size) boolean tensor where True means 'keep' and False means 'mask'.
    """
    mask = torch.tril(torch.ones((1, size, size), dtype=torch.uint8))
    return mask == 1

def make_std_mask(tgt: torch.Tensor, pad: int) -> torch.Tensor:
    """
    Create a mask to hide padding and future words.
    """
    tgt_mask = (tgt != pad).unsqueeze(-2)
    tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)
    return tgt_mask
