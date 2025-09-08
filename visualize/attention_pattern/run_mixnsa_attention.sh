#!/bin/bash

# Doneright NSA Attention Components Analysis
# Visualizes NSA attention components: o_cmp, o_slc, o_swd

# Configuration - MODIFY THESE PATHS
VIDEO_PATH="visualize/6H6nCpGW1nU.mp4"  # Change this to your video path
QUESTION="What formulas and mathematical concepts are shown in this video?"
TARGET_LAYER=14  # Which layer to analyze (0-27)
MAX_FRAMES=10
OUTPUT_DIR="visualize/attention_pattern/attention_map/nsa"  # Output directory
MODEL_PATH="ckpt/mixnsa/checkpoint-17800"  # Change this to your model path
MAX_PIXELS=50176  # Maximum pixels per image

echo "=== Doneright NSA Components Attention Analysis ==="
echo "Video: $VIDEO_PATH"
echo "Question: $QUESTION" 
echo "Target layer: $TARGET_LAYER"
echo "Max frames: $MAX_FRAMES"
echo "Max pixels per image: $MAX_PIXELS"
echo "Output directory: $OUTPUT_DIR"
echo "Model: $MODEL_PATH"
echo ""

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

echo "Analyzing NSA attention components..."
python visualize/attention_pattern/doneright_attention_pattern.py "$VIDEO_PATH" "$QUESTION" "$MAX_FRAMES" --all-layers --model-path "$MODEL_PATH" --max-pixels "$MAX_PIXELS"

echo ""
echo "=== NSA Components Analysis Complete ==="
echo "Separate visualizations saved to $OUTPUT_DIR/"
echo "Shows attention patterns from NSA components:"
echo "  - Compression (o_cmp): Navy->Blue->Yellow->Gold"
echo "  - Selection (o_slc): Navy->Turquoise->Citron->Orange" 
echo "  - Sliding Window (o_swd): Navy->Magenta->Yellow->Gold"
echo "  - Final Output: Navy->Green->Orange->Gold"
echo "Each component has its own file with all 28 attention heads in 4x7 grid"
echo "Model used: $MODEL_PATH"