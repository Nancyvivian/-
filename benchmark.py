import torch
import time
import numpy as np


# =========================
# CUDA TIMER（工业标准）
# =========================
def cuda_time(fn, *args, repeat=10):
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    starter.record()

    for _ in range(repeat):
        out = fn(*args)

    ender.record()
    torch.cuda.synchronize()

    return starter.elapsed_time(ender), out


# =========================
# 1. 基础 GEMM 性能
# =========================
def test_matmul(device):
    print("\n=== 1. GEMM 矩阵性能 ===")

    sizes = [1024, 2048, 4096]

    for size in sizes:
        a = torch.randn(size, size, device=device)
        b = torch.randn(size, size, device=device)

        def op(x, y):
            return torch.mm(x, y)

        elapsed_ms, _ = cuda_time(op, a, b, repeat=10)

        flops = 2 * size**3 * 10
        tflops = flops / (elapsed_ms / 1000) / 1e12

        print(f"{size}x{size} -> {elapsed_ms/10:.3f} ms/op | {tflops:.2f} TFLOPS")


# =========================
# 2. FP32 vs FP16 vs AMP
# =========================
def test_precision(device):
    print("\n=== 2. 精度测试（FP32 / FP16 / AMP）===")

    size = 4096
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # FP32
    t32, _ = cuda_time(torch.mm, a, b, repeat=5)

    # FP16
    a16, b16 = a.half(), b.half()
    t16, _ = cuda_time(torch.mm, a16, b16, repeat=5)

    # AMP（Tensor Core推荐）
    def amp_op(x, y):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return torch.mm(x, y)

    tamp, _ = cuda_time(amp_op, a, b, repeat=5)

    print(f"FP32: {t32/5:.3f} ms")
    print(f"FP16: {t16/5:.3f} ms")
    print(f"AMP : {tamp/5:.3f} ms")
    print(f"FP16 speedup: {t32/t16:.2f}x")


# =========================
# 3. CNN 推理性能（cuDNN）
# =========================
def test_cnn(device):
    print("\n=== 3. CNN 推理性能 ===")

    conv = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(64, 128, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(128, 256, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d((1, 1))
    ).to(device).eval()

    input_sizes = [(1, 224), (8, 224), (16, 224), (32, 224)]

    for bs, size in input_sizes:
        x = torch.randn(bs, 3, size, size, device=device)

        with torch.no_grad():
            elapsed_ms, _ = cuda_time(conv, x, repeat=20)

        fps = bs / (elapsed_ms / 1000)
        print(f"Batch {bs}: {elapsed_ms/20:.2f} ms | {fps:.1f} FPS")


# =========================
# 4. Transformer Attention
# =========================
def test_attention(device):
    print("\n=== 4. Transformer Attention ===")

    batch = 8
    heads = 12
    d_model = 768

    for seq in [512, 1024, 2048]:
        q = torch.randn(batch, heads, seq, d_model // heads, device=device)
        k = torch.randn(batch, heads, seq, d_model // heads, device=device)
        v = torch.randn(batch, heads, seq, d_model // heads, device=device)

        def attention(q, k, v):
            scale = (d_model // heads) ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn = torch.softmax(scores, dim=-1)
            return torch.matmul(attn, v)

        elapsed_ms, _ = cuda_time(attention, q, k, v, repeat=5)

        print(f"Seq {seq}: {elapsed_ms/5:.2f} ms")


# =========================
# 5. 显存测试（真实 allocator）
# =========================
def test_memory(device):
    print("\n=== 5. 显存分析 ===")

    print(f"Total: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

    tensors = []

    try:
        for i in range(1, 50):
            t = torch.randn(50 * 1024 * 1024 // 4, device=device)
            tensors.append(t)

            alloc = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9

            print(f"\rAlloc: {alloc:.2f} GB | Reserved: {reserved:.2f} GB", end="")

    except RuntimeError:
        print("\nOOM reached")

    del tensors
    torch.cuda.empty_cache()


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA not available")
        exit()

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)
    print("Torch:", torch.__version__)

    test_matmul(device)
    test_precision(device)
    test_cnn(device)
    test_attention(device)
    test_memory(device)

    print("\n🎉 GPU Benchmark 完成")