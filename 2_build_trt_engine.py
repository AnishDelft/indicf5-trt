#!/usr/bin/env python3
"""
Step 2: Build TensorRT Engine from ONNX
This script converts the ONNX model to an optimized TensorRT engine.
"""

import tensorrt as trt
import os


def build_trt_engine(
    onnx_path="vocoder_indicf5.onnx",
    engine_path="vocoder_indicf5.trt",
    fp16=True,
    workspace_gb=8
):
    """Build TensorRT engine from ONNX model"""
    print("=" * 70)
    print("Building TensorRT Engine")
    print("=" * 70)
    
    if not os.path.exists(onnx_path):
        print(f"ERROR: ONNX file not found: {onnx_path}")
        print("Please run 1_export_onnx.py first!")
        return None
    
    # Create logger, builder, and network
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    print(f"\nStep 1: Parsing ONNX model: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("ERROR: Failed to parse ONNX file")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    print("✓ ONNX parsed successfully")
    
    # Create builder config
    print("\nStep 2: Configuring TensorRT builder...")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, 
        workspace_gb * (1024 ** 3)
    )
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✓ FP16 precision enabled")
    
    # Set optimization profile for dynamic shapes
    print("\nStep 3: Setting up dynamic shape profiles...")
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "mel",
        min=(1, 100, 1),        # min shape
        opt=(1, 100, 1000),     # optimal shape
        max=(8, 100, 3000)      # max shape
    )
    config.add_optimization_profile(profile)
    print("✓ Dynamic shapes configured:")
    print("  Min: batch=1, time=1")
    print("  Opt: batch=1, time=1000") 
    print("  Max: batch=8, time=3000")
    
    print("\nStep 4: Building TensorRT engine...")
    print("This will take several minutes...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine
    print(f"\nStep 5: Saving engine to {engine_path}")
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    
    size_mb = os.path.getsize(engine_path) / (1024**2)
    print(f"✓ Engine built and saved successfully!")
    print(f"  Size: {size_mb:.1f} MB")
    print("=" * 70)
    
    return engine_path


if __name__ == "__main__":
    build_trt_engine(
        onnx_path="vocoder_indicf5.onnx",
        engine_path="vocoder_indicf5.trt",
        fp16=True,
        workspace_gb=8
    )
