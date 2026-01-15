#!/usr/bin/env python3
"""
Step 3: TensorRT Vocoder Inference Class
High-performance inference wrapper for the TensorRT vocoder engine.
"""

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time


class TRTVocoder:
    """TensorRT Vocoder for high-performance inference"""
    
    def __init__(self, engine_path="vocoder_indicf5.trt"):
        """Initialize TensorRT vocoder
        
        Args:
            engine_path: Path to TensorRT engine file
        """
        self.logger = trt.Logger(trt.Logger.WARNING)
        print(f"Loading TensorRT engine: {engine_path}")
        
        with open(engine_path, "rb") as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()
        
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")
        
        print("✓ Engine loaded successfully")
        
        self.input_name = "mel"
        self.output_name = "waveform"
        self.stream = cuda.Stream()
        self._print_info()
    
    def _print_info(self):
        """Print engine information"""
        print(f"\nEngine Info:")
        print(f"  I/O Tensors: {self.engine.num_io_tensors}")
        print(f"  Profiles: {self.engine.num_optimization_profiles}")
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            print(f"  {i}: {name} {shape}")
    
    def infer(self, mel_spectrogram):
        """Run inference on mel spectrogram
        
        Args:
            mel_spectrogram: numpy array of shape [batch, 100, time] or [100, time]
        
        Returns:
            waveform: numpy array of shape [batch, samples] or [samples]
        """
        # Handle 2D input
        squeeze = False
        if mel_spectrogram.ndim == 2:
            mel_spectrogram = mel_spectrogram[np.newaxis, ...]
            squeeze = True
        
        mel_spectrogram = mel_spectrogram.astype(np.float32)
        b, c, t = mel_spectrogram.shape
        
        # Set input shape
        self.context.set_input_shape(self.input_name, (b, c, t))
        out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        
        # Allocate memory
        d_in = cuda.mem_alloc(mel_spectrogram.nbytes)
        d_out = cuda.mem_alloc(int(np.prod(out_shape) * 4))
        
        # Copy input to device
        cuda.memcpy_htod_async(d_in, mel_spectrogram, self.stream)
        
        # Execute inference
        self.context.set_tensor_address(self.input_name, int(d_in))
        self.context.set_tensor_address(self.output_name, int(d_out))
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Copy output from device
        output = np.empty(out_shape, dtype=np.float32)
        cuda.memcpy_dtoh_async(output, d_out, self.stream)
        self.stream.synchronize()
        
        # Cleanup
        d_in.free()
        d_out.free()
        
        return output.squeeze(0) if squeeze else output
    
    def benchmark(self, batch_size=1, time_steps=1000, num_iterations=100):
        """Benchmark inference performance
        
        Args:
            batch_size: Batch size for testing
            time_steps: Number of time steps in mel spectrogram
            num_iterations: Number of benchmark iterations
            
        Returns:
            times: Array of inference times in milliseconds
        """
        print(f"\nBenchmark: batch={batch_size}, time={time_steps}, iterations={num_iterations}")
        mel = np.random.randn(batch_size, 100, time_steps).astype(np.float32)
        
        # Warmup
        print("Warming up...")
        for _ in range(10):
            self.infer(mel)
        
        # Benchmark
        print(f"Running {num_iterations} iterations...")
        times = []
        for _ in range(num_iterations):
            t0 = time.time()
            self.infer(mel)
            times.append((time.time() - t0) * 1000)
        
        times = np.array(times)
        print(f"\nResults:")
        print(f"  Mean: {np.mean(times):.2f}ms")
        print(f"  Std:  {np.std(times):.2f}ms")
        print(f"  Min:  {np.min(times):.2f}ms")
        print(f"  Max:  {np.max(times):.2f}ms")
        print(f"  P50:  {np.percentile(times, 50):.2f}ms")
        print(f"  P95:  {np.percentile(times, 95):.2f}ms")
        print(f"  P99:  {np.percentile(times, 99):.2f}ms")
        
        return times


if __name__ == "__main__":
    """Test the TRT vocoder"""
    print("=" * 70)
    print("TensorRT Vocoder Test")
    print("=" * 70)
    
    vocoder = TRTVocoder("vocoder_indicf5.trt")
    
    # Single inference test
    print("\n[Test] Single Inference")
    mel = np.random.randn(1, 100, 1000).astype(np.float32)
    print(f"Input shape: {mel.shape}")
    
    t0 = time.time()
    waveform = vocoder.infer(mel)
    elapsed = (time.time() - t0) * 1000
    
    print(f"Output shape: {waveform.shape}")
    print(f"Inference time: {elapsed:.2f}ms")
    
    # Benchmark
    vocoder.benchmark(batch_size=1, time_steps=1000, num_iterations=50)
    
    print("\n" + "=" * 70)
    print("✓ Test Complete!")
    print("=" * 70)
