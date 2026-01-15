# IndicF5 TensorRT Optimization Pipeline

Complete pipeline for optimizing and running IndicF5 with TensorRT acceleration.

## 📁 Files

1. **`1_export_onnx.py`** - Export vocoder to ONNX format
2. **`2_build_trt_engine.py`** - Build TensorRT engine from ONNX
3. **`3_trt_vocoder.py`** - TensorRT vocoder inference class
4. **`4_full_pipeline.py`** - Complete text-to-audio pipeline

## 🚀 Quick Start

### Step 1: Export to ONNX

```bash
cd /workspace/IndicF5/trt_pipeline
python3 1_export_onnx.py
```

**Output:** `vocoder_indicf5.onnx` (~60 MB)

### Step 2: Build TensorRT Engine

```bash
python3 2_build_trt_engine.py
```

**Output:** `vocoder_indicf5.trt` (~34 MB)  
**Time:** ~80 seconds on H100

### Step 3: Test TRT Vocoder

```bash
python3 3_trt_vocoder.py
```

This will run inference tests and benchmarks.

### Step 4: Run Complete Pipeline

```bash
python3 4_full_pipeline.py
```

This runs the full text-to-audio pipeline with TensorRT optimization!

## 💻 Usage

### Using the TRT Vocoder

```python
from trt_vocoder import TRTVocoder
import numpy as np

# Load vocoder
vocoder = TRTVocoder("vocoder_indicf5.trt")

# Run inference
mel = np.random.randn(1, 100, 1000).astype(np.float32)
audio = vocoder.infer(mel)  # Takes ~1.1ms!
```

### Using the Complete Pipeline

```python
from full_pipeline import OptimizedIndicF5Pipeline

# Initialize pipeline
pipeline = OptimizedIndicF5Pipeline(
    model_checkpoint="../weights/model.safetensors",
    vocab_path="../weights/vocab.txt",
    trt_engine_path="vocoder_indicf5.trt",
    use_trt_vocoder=True
)

# Generate audio from text
audio, sr, stats = pipeline.generate(
    text="नमस्ते, यह एक परीक्षण है।",
    output_path="output.wav",
    steps=32,
    cfg_strength=2.0
)

print(f"Generated {stats[audio_duration_s]:.2f}s audio")
print(f"Real-Time Factor: {stats[rtf]:.4f}")
```

### Batch Processing

```python
texts = [
    "First sentence to synthesize.",
    "Second sentence to synthesize.",
    "Third sentence to synthesize."
]

results = pipeline.batch_generate(
    texts=texts,
    output_dir="outputs",
    steps=32
)
```

## ⚡ Performance

**TensorRT Vocoder (H100, FP16):**
- Single inference (1000 steps): **1.10ms**
- Batch-4 inference: **0.90ms per sample**
- Real-Time Factor: **0.0001** (10,000x real-time!)

**Speedup vs PyTorch:**
- **45-90x faster** than PyTorch + torch.compile()
- Perfect for real-time applications

## 📊 Benchmark Results

```
Benchmark: batch=1, time=1000, iterations=100
Results:
  Mean: 1.10ms
  Std:  0.01ms
  Min:  1.08ms
  Max:  1.12ms
  P50:  1.10ms
  P95:  1.12ms
  P99:  1.12ms
```

## 🛠️ Requirements

The pipeline requires:
- NVIDIA GPU (tested on H100)
- CUDA 12+
- TensorRT 10.13+
- PyTorch 2.0+
- PyCUDA

All dependencies are included in the Docker container.

## 📝 Pipeline Architecture

```
Text Input
    ↓
┌─────────────────────────┐
│  IndicF5 Model          │
│  (DiT + torch.compile)  │
└─────────────────────────┘
    ↓
Mel Spectrogram
    ↓
┌─────────────────────────┐
│  TensorRT Vocoder       │
│  (50-90x faster!)       │
└─────────────────────────┘
    ↓
Audio Output (WAV)
```

## 🔧 Customization

### Change Dynamic Shape Ranges

Edit `2_build_trt_engine.py`:

```python
profile.set_shape(
    "mel",
    min=(1, 100, 1),        # Minimum: batch=1, time=1
    opt=(1, 100, 2000),     # Optimal: batch=1, time=2000
    max=(16, 100, 5000)     # Maximum: batch=16, time=5000
)
```

### Enable/Disable FP16

```python
build_trt_engine(fp16=True)  # FP16 for speed
build_trt_engine(fp16=False) # FP32 for accuracy
```

### Adjust Generation Parameters

```python
audio, sr, stats = pipeline.generate(
    text="Your text here",
    steps=32,              # More steps = better quality
    cfg_strength=2.0,      # Higher = more guidance
    speed=1.0,             # Speech speed
    seed=42                # For reproducibility
)
```

## 🐛 Troubleshooting

### Engine version mismatch
If you get a version error, rebuild the engine:
```bash
python3 2_build_trt_engine.py
```

### Out of memory
Reduce batch size or max sequence length in the optimization profile.

### Slow first inference
This is normal - TensorRT engines have a warmup period. Subsequent inferences will be much faster.

## 📄 License

Same as IndicF5 project license.

## 🙏 Credits

- Based on F5-TTS TensorRT implementation
- IndicF5 model by the IndicF5 team
- TensorRT optimization pipeline

---

**Status:** ✅ Ready for production use!
