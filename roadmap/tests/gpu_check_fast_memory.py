"""Kiểm tra trên GPU: FastNeuralMemory khi compile từng chunk (dùng khi train trên GPU) cho cùng kết quả với bản chạy eager,
cả đầu ra lẫn gradient. Chạy: python -m roadmap.tests.gpu_check_fast_memory (cần CUDA)."""
import torch

from roadmap.common.fast_memory import FastNeuralMemory


def main():
    assert torch.cuda.is_available(), "cần GPU"
    torch.manual_seed(0)
    for momentum, decay in [(True, True), (False, True), (True, False)]:
        m = FastNeuralMemory(64, 4, depth=2, chunk=16, momentum=momentum, decay=decay, use_checkpoint=True).cuda()
        with torch.no_grad():
            m.to_gates.weight.normal_(0, 0.1)
        x = torch.randn(3, 200, 64, device="cuda", requires_grad=True)
        outs, grads = [], []
        for compiled in (False, True):
            m.compile_step = compiled
            m.zero_grad()
            x.grad = None
            y = m(x)
            (y.square().mean()).backward()
            outs.append(y.detach())
            grads.append([x.grad.clone()] + [p.grad.clone() for p in m.parameters() if p.grad is not None])
        torch.testing.assert_close(outs[1], outs[0], rtol=1e-4, atol=1e-5)
        for a, b in zip(grads[1], grads[0]):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)
        print(f"OK momentum={momentum} decay={decay}: compile khớp eager (đầu ra + gradient)", flush=True)


if __name__ == "__main__":
    main()
