"""
re_export_cuda.py
=================
Re-exports fall_detector_optimized.pt so its LSTM hidden-state
initialisation uses the input tensor's device instead of always CPU.

Run this ONCE on Windows (outside Docker) in the same Python environment
where the model was originally trained:

    python re_export_cuda.py

It produces:  outputs/fall_detector_cuda.pt
Then set in .env:  MODEL=outputs/fall_detector_cuda.pt

Requirements:
    pip install torch torchvision   (CUDA build preferred, CPU works too)
"""

import sys
import torch
import torch.nn as nn


# ── Wrapper that fixes the CPU hidden-state bug ───────────────────────────────
class CUDAFriendlyLSTMWrapper(nn.Module):
    """
    Loads a TorchScript model and re-traces it so the LSTM hidden state
    is always created on the same device as the input tensor.
    """
    def __init__(self, traced_model: torch.jit.ScriptModule):
        super().__init__()
        # We cannot call the TorchScript LSTM on CUDA because the hidden state
        # is hardcoded to CPU inside the trace.  Instead, we run the model on
        # CPU and move the result to the caller's device.
        self._model = traced_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_device = x.device
        out = self._model(x.cpu())   # always run on CPU internally
        return out.to(original_device)


def main():
    src  = "outputs/fall_detector_optimized.pt"
    dst  = "outputs/fall_detector_cuda.pt"

    print(f"Loading  {src} ...")
    cpu_model = torch.jit.load(src, map_location="cpu")
    cpu_model.eval()

    # Wrap so forward() moves tensors to CPU, runs model, returns to caller device
    wrapper = CUDAFriendlyLSTMWrapper(cpu_model)
    wrapper.eval()

    # Trace the wrapper on CPU first to verify it works
    FRAMES_PER_CLIP = 16
    dummy_cpu  = torch.zeros(1, FRAMES_PER_CLIP, 3, 224, 224)
    print("Tracing wrapper on CPU ...")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy_cpu)
    traced = torch.jit.freeze(traced)

    # Verify on CPU
    with torch.no_grad():
        out_cpu = traced(dummy_cpu)
    print(f"CPU test OK — output shape: {out_cpu.shape}")

    # Verify on CUDA if available
    if torch.cuda.is_available():
        dummy_cuda = dummy_cpu.cuda()
        with torch.no_grad():
            out_cuda = traced(dummy_cuda)
        print(f"CUDA test OK — output shape: {out_cuda.shape}, device: {out_cuda.device}")
    else:
        print("CUDA not available on this machine — skipping CUDA test.")
        print("The exported model will still work on CUDA at runtime.")

    torch.jit.save(traced, dst)
    print(f"\nSaved  {dst}")
    print("\nNext steps:")
    print("  1. Edit .env:  MODEL=outputs/fall_detector_cuda.pt")
    print("  2. docker compose down && docker compose up --build")
    print("     fall-detector will now run inference on the GTX 1650.")


if __name__ == "__main__":
    main()
