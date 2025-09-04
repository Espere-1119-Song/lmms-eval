#!/bin/bash

# Qwen2.5-VL Attention Sink Analysis for Long Sequences
# This script analyzes attention sink patterns when processing long sequences

# Configuration - MODIFY THESE PATHS
VIDEO_PATH="6H6nCpGW1nU.mp4"  # Change this to your video path
QUESTION="What formulas and mathematical concepts are shown in this video?"
MAX_FRAMES=10  # Use more frames for long sequence analysis
OUTPUT_DIR="visualize/attention_sink/attention_sink"

echo "=== Qwen2.5-VL Attention Sink Analysis ==="
echo "Video: $VIDEO_PATH"
echo "Question: $QUESTION" 
echo "Max frames: $MAX_FRAMES"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "Error: Video file not found: $VIDEO_PATH"
    echo "Please modify VIDEO_PATH in this script to point to your video file"
    echo ""
    echo "Running with generated long text instead..."
    echo ""
    
    # Fallback: Run with long text
    echo "=== Running Attention Sink Analysis with Long Text ==="
    python visualize/attention_sink/qwen_attention_sink.py \
        --output "$OUTPUT_DIR" \
        --text "This is a placeholder for long text analysis"
    
    echo ""
    echo "=== Long Text Analysis Complete ==="
    echo "Attention sink patterns saved to: $OUTPUT_DIR"
    exit 0
fi

echo "=== Running Video Attention Sink Analysis ==="
echo ""

# Run attention sink analysis
python visualize/attention_sink/qwen_attention_sink.py \
    --video "$VIDEO_PATH" \
    --question "$QUESTION" \
    --max-frames $MAX_FRAMES \
    --output "$OUTPUT_DIR"

echo ""
echo "=== Analysis Complete ==="
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "Generated files:"
echo "  - Layer-specific scatter plots showing Value Norm vs Key Attention"
echo "  - Position-based color coding (yellow=early, blue=late tokens)"
echo "  - Red highlighting for attention sink regions"
echo "  - Comprehensive statistics in attention_sink_stats.txt"
echo ""
echo "Visualization features:"
echo "  ✓ Attention sink detection and highlighting"
echo "  ✓ Value norm thresholds (Q25-1.5×IQR)"
echo "  ✓ Key attention thresholds (>0.1)"
echo "  ✓ Position-based token coloring"
echo "  ✓ Multi-layer analysis (layers 5, 11, 17, 23)"
echo ""
echo "To analyze different inputs:"
echo "  Video: $0 (modify VIDEO_PATH above)"
echo "  Images: python visualize/attention_sink/qwen_attention_sink.py --images /path/to/images/"
echo "  Long text: python visualize/attention_sink/qwen_attention_sink.py --text 'Your long text here'"
echo ""
echo "For more options: python visualize/attention_sink/qwen_attention_sink.py --help"