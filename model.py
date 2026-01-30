import torch
import torch.nn as nn
import copy
from typing import Optional, NamedTuple
from components import PositionalEncoding, MultiHeadAttention, PositionwiseFeedForward, EncoderLayer, DecoderLayer, LayerNorm

class TransformerConfig(NamedTuple):
    src_vocab: int
    tgt_vocab: int
    N: int = 6
    d_model: int = 512
    d_ff: int = 2048
    h: int = 8
    dropout: float = 0.1

def clones(module, N):
    """Produce N identical layers."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class Encoder(nn.Module):
    def __init__(self, layer: EncoderLayer, N: int):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class Decoder(nn.Module):
    def __init__(self, layer: DecoderLayer, N: int):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: Optional[torch.Tensor], 
                tgt_mask: Optional[torch.Tensor]) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
    """
    A standard Encoder-Decoder Transformer architecture.
    """
    def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: nn.Module, tgt_embed: nn.Module, generator: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        """Take in and process masked src and target sequences."""
        return self.generator(self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask))

class Generator(nn.Module):
    """Define standard linear + softmax generation step."""
    def __init__(self, d_model: int, vocab: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.proj(x), dim=-1)

def make_model(config: TransformerConfig):
    """Helper: Construct a model from a configuration object."""
    c = copy.deepcopy
    attn = MultiHeadAttention(config.d_model, config.h)
    ff = PositionwiseFeedForward(config.d_model, config.d_ff, config.dropout)
    position = PositionalEncoding(config.d_model, config.dropout)
    
    model = Transformer(
        Encoder(EncoderLayer(config.d_model, c(attn), c(ff), config.dropout), config.N),
        Decoder(DecoderLayer(config.d_model, c(attn), c(attn), c(ff), config.dropout), config.N),
        nn.Sequential(nn.Embedding(config.src_vocab, config.d_model), c(position)),
        nn.Sequential(nn.Embedding(config.tgt_vocab, config.d_model), c(position)),
        Generator(config.d_model, config.tgt_vocab)
    )

    # Initialize parameters with Glorot / fan_avg.
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
