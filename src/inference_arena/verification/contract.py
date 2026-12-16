ATTENTION = """# Paged decode attention

Write an NVRTC C++17 CUDA kernel in `/logs/artifacts/attention.cu`. Include `<cuda_fp16.h>` if needed.

```cuda
extern "C" __global__ void attention(const half* q, const half* k, const half* v, const int* table, const int* lengths, half* out, int pages)
```

Launch uses grid (batch, 8) and 128 threads per block. Each block computes the 64 output channels for sequence blockIdx.x and query head blockIdx.y. All arrays are contiguous in row-major order. q and out have shape [batch, 8, 64]. k and v have shape [batch * pages, 16, 2, 64]. The KV head is query head divided by four, rounded down. Logical token t uses page table[sequence, t / 16] and offset t % 16. The table shape is [batch, pages]. Pages may be fragmented or shared across sequences.

Attend to positions 0 through lengths[sequence] - 1. Use softmax over dot products scaled by 1/8. Produce FP16 outputs, leave all inputs unchanged, and support partial pages. Tests cover mixed lengths from 17 through 16,384 tokens, shared prefixes and unshared pages. Beat PyTorch scaled dot product attention including its page gather. Compilation and input preparation are excluded. This measures a decode operator, not end-to-end serving.

The verifier saves the source, PTX and build hashes for optional Lean checks. Proof results are separate from the timing score.
"""
GPU_REWARD = """The verifier runs four warmups and nine interleaved timing samples per case. The geometric mean of baseline time divided by candidate time must exceed 1.02 and no case may fall below 0.95. Reward is one minus the reciprocal of the geometric mean if both tests pass, otherwise zero. Outputs must match the reference within absolute tolerance 0.002 and relative tolerance 0.005. Missing GPUs are an infrastructure error."""
