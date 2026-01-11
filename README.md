# Attention Is All You Need: Transformer Implementation

A clean, modular PyTorch implementation of the Transformer architecture as described in the seminal paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

![Transformer Architecture](https://upload.wikimedia.org/wikipedia/commons/thumb/8/8f/The_Transformer_model_architecture.png/600px-The_Transformer_model_architecture.png)

## Table of Contents
- [Project Structure](#project-structure)
- [Architecture Highlights](#architecture-highlights)
- [Requirements](#requirements)
- [Usage](#usage)
- [Verification](#verification)
- [Citation](#citation)

## Project Structure

- `components.py`: Contains the fundamental building blocks of the Transformer:
  - `MultiHeadAttention`: Scaled dot-product attention with multiple heads.
  - `PositionalEncoding`: Implementation of sinusoidal positional embeddings.
  - `PositionwiseFeedForward`: Two-layer linear network with ReLU.
  - `LayerNorm` & `SublayerConnection`: Residual connections and normalization logic.
- `model.py`: High-level architecture components:
  - `Encoder` & `EncoderLayer`: The stacked encoder units.
  - `Decoder` & `DecoderLayer`: The stacked decoder units.
  - `Transformer`: The full encoder-decoder model.
  - `make_model`: Convenient helper to instantiate a model with base hyperparameters (d_model=512, N=6, etc.).
- `utils.py`: Masking utilities (padding and look-ahead masks).
- `verify.py`: A verification script to ensure shape parity and masking logic.

## Architecture Highlights

- **Multi-Head Attention**: Allows the model to jointly attend to information from different representation subspaces.
- **Sinusoidal Positional Encoding**: Injects sequence order information without using recurrence or convolution.
- **Modular Design**: Layers are constructed as standalone modules, making it easy to experiment with different depths and dimensions.

## Requirements

- Python 3.8+
- PyTorch
- NumPy

To install dependencies:
```bash
pip install torch numpy
```

## Usage

You can instantiate the base model with:

```python
from model import make_model

# Vocab sizes for source and target
src_vocab = 1000
tgt_vocab = 1000

# Create model (defaults: N=6, d_model=512, d_ff=2048, h=8)
model = make_model(src_vocab, tgt_vocab)
```

## Verification

Run the automated verification script to check shapes and masking:

```bash
python verify.py
```

## Citation

```bibtex
@inproceedings{vaswani2017attention,
  title={Attention is all you need},
  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle={Advances in neural information processing systems},
  pages={5998--6008},
  year={2017}
}
```
