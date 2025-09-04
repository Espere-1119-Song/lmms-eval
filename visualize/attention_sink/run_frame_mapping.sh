#!/bin/bash

# Video Frame Attention Sink Mapping
# Maps attention sinks to specific video frames to identify which frames receive disproportionate attention

# Configuration
VIDEO_PATH="6H6nCpGW1nU.mp4"
QUESTION="What formulas and mathematical concepts are shown in this video?"
MAX_FRAMES=16
OUTPUT_DIR="visualize/attention_sink/attention_sink"

echo "=== Video Frame Attention Sink Mapping ==="
echo "Video: $VIDEO_PATH"
echo "Question: $QUESTION"
echo "Max frames: $MAX_FRAMES"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "Error: Video file not found: $VIDEO_PATH"
    echo "Please modify VIDEO_PATH in this script to point to your video file"
    exit 1
fi

echo "=== Starting Frame Mapping Analysis ==="
echo ""

# Run frame mapping analysis
python visualize/attention_sink/video_frame_mapping.py \
    --video "$VIDEO_PATH" \
    --question "$QUESTION" \
    --max-frames $MAX_FRAMES \
    --output "$OUTPUT_DIR"

echo ""
echo "=== Frame Mapping Analysis Complete ==="
echo "Generated files:"
echo "  📹 video_frame_attention_mapping.png - Visual mapping of sinks to frames"
echo "  📄 frame_analysis_report.txt - Detailed per-frame analysis"
echo ""
echo "Analysis provides:"
echo "  🎯 Exact frame locations where attention sinks occur"
echo "  📊 Quantitative sink distribution across video frames"  
echo "  🔍 Token-to-frame boundary mapping"
echo "  ⚠️  Frame-level attention bias detection"
echo ""
echo "Results saved in: $OUTPUT_DIR"