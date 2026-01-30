import torch
import time
from model import make_model, TransformerConfig
from utils import make_std_mask, subsequent_mask

def test_shape():
    print("Testing shape consistency...")
    V = 11
    config = TransformerConfig(src_vocab=V, tgt_vocab=V, N=2)
    model = make_model(config)
    model.eval()
    
    src = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    src_mask = torch.ones(1, 1, 10)
    tgt = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    tgt_mask = make_std_mask(tgt, 0)
    
    with torch.no_grad():
        out = model.forward(src, tgt, src_mask, tgt_mask)
        
    print(f"Input src shape: {src.shape}")
    print(f"Input tgt shape: {tgt.shape}")
    print(f"Output shape: {out.shape}")
    
    expected_shape = (1, 8, V)
    assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
    print("Shape test passed!\n")

def test_masking():
    print("Testing masking...")
    mask = subsequent_mask(5)
    print(f"Subsequent mask (5x5):\n{mask[0]}")
    
    # Ensure it's lower triangular
    expected = torch.tril(torch.ones(5, 5))
    assert torch.equal(mask[0].float(), expected), "Masking failed logic test"
    print("Masking test passed!\n")

def benchmark_inference():
    print("Benchmarking inference...")
    V = 1000
    config = TransformerConfig(src_vocab=V, tgt_vocab=V, N=6)
    model = make_model(config)
    model.eval()
    
    src = torch.randint(0, V, (16, 50))
    src_mask = torch.ones(16, 1, 50)
    tgt = torch.randint(0, V, (16, 49))
    tgt_mask = make_std_mask(tgt, 0)
    
    start = time.time()
    with torch.no_grad():
        for _ in range(10):
            _ = model(src, tgt, src_mask, tgt_mask)
    end = time.time()
    print(f"Average inference time (batch=16, seq=50): {(end - start) / 10:.4f}s")
    print("Benchmark passed!\n")

if __name__ == "__main__":
    try:
        test_shape()
        test_masking()
        benchmark_inference()
        print("All tests and benchmarks passed successfully!")
    except Exception as e:
        print(f"Tests failed: {e}")
        import traceback
        traceback.print_exc()
