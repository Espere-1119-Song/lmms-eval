#!/bin/bash

# Qwen2.5-VL Attention Analysis - All Heads, All Layers + Token Analysis
# Modify the paths below to match your video file

# Configuration - MODIFY THESE PATHS
VIDEO_PATH="visualize/6H6nCpGW1nU.mp4"  # Change this to your video path
QUESTION="What formulas and mathematical concepts are shown in this video?"
MAX_FRAMES=10
OUTPUT_DIR="visualize/attention_pattern/attention_map/long"  # Change this to your desired output path
MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"  # Change this to your model path
MAX_PIXELS=50176  # Change this to your desired max pixels per image

echo "=== Qwen2.5-VL Complete Analysis ==="
echo "Video: $VIDEO_PATH"
echo "Question: $QUESTION" 
echo "Max frames: $MAX_FRAMES"
echo "Max pixels per image: $MAX_PIXELS"
echo "Output directory: $OUTPUT_DIR"
echo "Model: $MODEL_PATH"
echo ""

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Step 1: Token Analysis
echo "Step 1: Analyzing token distribution per image..."
python visualize/attention_pattern/attention_pattern.py --analyze-tokens "$VIDEO_PATH" "$QUESTION" "$MAX_FRAMES" --output-dir "$OUTPUT_DIR" --model-path "$MODEL_PATH" --max-pixels "$MAX_PIXELS"

echo ""
echo "Step 2: Extracting ALL attention heads from ALL layers..."

# Step 2: Full Attention Analysis (All heads, all layers)
python visualize/attention_pattern/attention_pattern.py --video "$VIDEO_PATH" "$QUESTION" "$MAX_FRAMES" --all-layers --output-dir "$OUTPUT_DIR" --model-path "$MODEL_PATH" --max-pixels "$MAX_PIXELS"

echo ""
echo "=== Analysis Complete ==="
echo "Token analysis: Shows how tokens are distributed across video frames"
echo "Attention maps: 28 layer files saved to $OUTPUT_DIR/"
echo "Each layer file shows all 28 attention heads for that layer"
echo "Model used: $MODEL_PATH"
echo "Output directory: $OUTPUT_DIR"