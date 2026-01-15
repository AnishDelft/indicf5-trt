#!/bin/bash
# Complete setup script - runs all steps

set -e

echo "======================================================================"
echo "IndicF5 TensorRT Optimization - Complete Setup"
echo "======================================================================"

cd /workspace/IndicF5/trt_pipeline

# Step 1: Export ONNX
echo ""
echo "Step 1/4: Exporting to ONNX..."
echo "----------------------------------------------------------------------"
python3 1_export_onnx.py

# Step 2: Build TRT engine
echo ""
echo "Step 2/4: Building TensorRT engine..."
echo "----------------------------------------------------------------------"
python3 2_build_trt_engine.py

# Step 3: Test TRT vocoder
echo ""
echo "Step 3/4: Testing TRT vocoder..."
echo "----------------------------------------------------------------------"
python3 3_trt_vocoder.py

# Step 4: Run full pipeline demo
echo ""
echo "Step 4/4: Running full pipeline demo..."
echo "----------------------------------------------------------------------"
python3 4_full_pipeline.py

echo ""
echo "======================================================================"
echo "✓ Setup Complete! All components are ready."
echo "======================================================================"
echo ""
echo "Generated files:"
ls -lh vocoder_indicf5.onnx vocoder_indicf5.trt 2>/dev/null || true
echo ""
echo "Next steps:"
echo "  - Use 3_trt_vocoder.py to test the TRT vocoder"
echo "  - Use 4_full_pipeline.py for text-to-audio generation"
echo ""
