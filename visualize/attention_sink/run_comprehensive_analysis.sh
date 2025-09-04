#!/bin/bash

# Comprehensive Attention Sink Analysis for Qwen2.5-VL
# Based on the multi-panel analysis approach

# Configuration
VIDEO_PATH="6H6nCpGW1nU.mp4"
QUESTION="What formulas and mathematical concepts are shown in this video?"
MAX_FRAMES=16
OUTPUT_DIR="visualize/attention_sink/attention_sink"

echo "=== Qwen2.5-VL Comprehensive Attention Sink Analysis ==="
echo "Video: $VIDEO_PATH"
echo "Question: $QUESTION"
echo "Max frames: $MAX_FRAMES"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "Warning: Video file not found: $VIDEO_PATH"
    echo "Running with generated long text instead..."
    echo ""
    
    # Run with text input
    python visualize/attention_sink/qwen_attention_sink_analysis.py \
        --output "$OUTPUT_DIR"
else
    # Run with video input
    python visualize/attention_sink/qwen_attention_sink_analysis.py \
        --video "$VIDEO_PATH" \
        --question "$QUESTION" \
        --max-frames $MAX_FRAMES \
        --output "$OUTPUT_DIR"
fi

echo ""
echo "=== Comprehensive Analysis Complete ==="
echo "Generated files:"
echo "  📊 comprehensive_attention_sink_analysis.png - 4-panel analysis plot"
echo "  📄 comprehensive_analysis_report.txt - detailed findings report"
echo ""
echo "Analysis includes:"
echo "  📍 Panel A: Sink density across sequence positions"
echo "  ⚖️  Panel B: Early vs late sink ratio comparison"
echo "  📈 Panel C: Sink evolution across transformer layers"
echo "  🔄 Panel D: Periodicity and clustering analysis"
echo ""
echo "Results saved in: $OUTPUT_DIR"