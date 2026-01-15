#!/usr/bin/env python3
"""
Step 1: Export IndicF5 Vocoder to ONNX
This script exports the Vocos vocoder to ONNX format for TensorRT conversion.
"""

import torch
import torch.nn as nn
import sys
import os

# Add F5-TTS to path
sys.path.insert(0, "/workspace/F5-TTS/src")

from conv_stft import STFT
from f5_tts.infer.utils_infer import load_vocoder


class ISTFTHead(nn.Module):
    """ONNX-compatible ISTFT head using custom STFT implementation"""
    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        self.out = None
        self.stft = STFT(fft_len=n_fft, win_hop=hop_length, win_len=n_fft)

    def forward(self, x: torch.Tensor):
        x = self.out(x).transpose(1, 2)
        mag, p = x.chunk(2, dim=1)
        mag = torch.exp(mag)
        mag = torch.clip(mag, max=1e2)
        real = mag * torch.cos(p)
        imag = mag * torch.sin(p)
        audio = self.stft.inverse(input1=real, input2=imag, input_type="realimag")
        return audio


class VocosVocoder(nn.Module):
    """Wrapper for Vocos vocoder with ONNX-compatible ISTFT"""
    def __init__(self, vocos_vocoder):
        super(VocosVocoder, self).__init__()
        self.vocos_vocoder = vocos_vocoder
        
        # Replace ISTFT head with ONNX-compatible version
        istft_head_out = self.vocos_vocoder.head.out
        n_fft = self.vocos_vocoder.head.istft.n_fft
        hop_length = self.vocos_vocoder.head.istft.hop_length
        istft_head_for_export = ISTFTHead(n_fft, hop_length)
        istft_head_for_export.out = istft_head_out
        self.vocos_vocoder.head = istft_head_for_export

    def forward(self, mel):
        waveform = self.vocos_vocoder.decode(mel)
        return waveform


def export_vocoder_to_onnx(output_path="vocoder_indicf5.onnx"):
    """Export vocoder to ONNX format"""
    print("=" * 70)
    print("IndicF5 Vocoder ONNX Export")
    print("=" * 70)
    
    # Load vocoder
    print("\nStep 1: Loading Vocoder...")
    vocos = load_vocoder(vocoder_name="vocos", is_local=False, device="cpu")
    print("✓ Vocoder loaded")
    
    # Wrap with custom ISTFT head
    print("\nStep 2: Wrapping with ONNX-compatible ISTFT head...")
    vocos_wrapped = VocosVocoder(vocos).cuda()
    vocos_wrapped.eval()
    print("✓ Wrapper created")
    
    # Create dummy input
    print("\nStep 3: Testing forward pass...")
    dummy_batch_size = 8
    dummy_input_length = 500
    dummy_mel = torch.randn(dummy_batch_size, 100, dummy_input_length).cuda()
    
    with torch.no_grad():
        dummy_waveform = vocos_wrapped(mel=dummy_mel)
        print(f"✓ Test passed: {dummy_mel.shape} -> {dummy_waveform.shape}")
    
    # Export to ONNX
    print(f"\nStep 4: Exporting to ONNX: {output_path}")
    print("This may take a few minutes...")
    
    torch.onnx.export(
        vocos_wrapped,
        dummy_mel,
        output_path,
        opset_version=17,
        do_constant_folding=True,
        input_names=["mel"],
        output_names=["waveform"],
        dynamic_axes={
            "mel": {0: "batch_size", 2: "input_length"},
            "waveform": {0: "batch_size", 1: "output_length"},
        },
        verbose=False,
        dynamo=False,  # Use legacy TorchScript exporter for compatibility
    )
    
    size_mb = os.path.getsize(output_path) / (1024**2)
    print(f"✓ ONNX export complete! File size: {size_mb:.1f} MB")
    print("=" * 70)
    
    return output_path


if __name__ == "__main__":
    # Copy conv_stft.py if not present
    if not os.path.exists("conv_stft.py"):
        import shutil
        src = "/workspace/F5-TTS/src/f5_tts/runtime/triton_trtllm/scripts/conv_stft.py"
        if os.path.exists(src):
            shutil.copy(src, "conv_stft.py")
            print("✓ Copied conv_stft.py")
    
    export_vocoder_to_onnx("vocoder_indicf5.onnx")
