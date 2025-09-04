# Qwen2.5-VL Attention Sink Analysis

This module provides comprehensive analysis and visualization of attention sink patterns in Qwen2.5-VL when processing long sequences.

## What are Attention Sinks?

Attention sinks are tokens (typically early in the sequence) that receive disproportionately high attention weights across layers and heads, even when they may not be semantically relevant to the current prediction. This phenomenon helps models manage attention mass when processing long sequences.

## Features

- **Value Norm vs Key Attention Analysis**: Scatter plots showing the relationship between value vector norms and key attention scores
- **Position-based Coloring**: Tokens colored by their position (yellow=early, blue=late)
- **Attention Sink Detection**: Automatic identification and highlighting of attention sink tokens
- **Multi-layer Analysis**: Examines patterns across different transformer layers
- **Long Sequence Support**: Optimized for analyzing extended video, image, or text sequences

## Files

- `qwen_attention_sink.py` - Main analysis script with comprehensive sink detection
- `run_attention_sink_analysis.sh` - Easy-to-use shell script for video analysis
- `attention_pattern.py` - Base attention extraction infrastructure

## Usage

### Quick Start (Video)

```bash
# Edit the script to set your video path
vim visualize/attention_pattern/run_attention_sink_analysis.sh

# Run analysis
./visualize/attention_pattern/run_attention_sink_analysis.sh
```

### Manual Usage

```bash
# Video analysis
python visualize/attention_pattern/qwen_attention_sink.py \
    --video "path/to/video.mp4" \
    --question "What is happening in this video?" \
    --max-frames 30

# Image directory analysis  
python visualize/attention_pattern/qwen_attention_sink.py \
    --images "/path/to/images/" \
    --question "Describe these images"

# Long text analysis
python visualize/attention_pattern/qwen_attention_sink.py \
    --text "Your very long text content here..."

# Generated long text (for testing)
python visualize/attention_pattern/qwen_attention_sink.py
```

## Output Files

The analysis generates several files in the output directory:

### Visualizations
- `layer_XX_video_attention_sink.png` - Scatter plots for each analyzed layer
- Shows 2×2 grid of attention heads with:
  - **X-axis**: Key Attention (average attention received by each token)
  - **Y-axis**: Value Vector Norm (magnitude of value representations)
  - **Colors**: Token positions (yellow → blue from start to end)
  - **Red highlights**: Attention sink regions and individual sink tokens

### Statistics
- `attention_sink_stats.txt` - Comprehensive numerical analysis including:
  - Global sink statistics across all layers
  - Layer-wise attention patterns
  - First token attention trends
  - Sink position distributions

## Key Visualizations

### Scatter Plot Elements

1. **Attention Threshold Line** (gray dashed): Shows attention > 0.1 cutoff
2. **Value Norm Threshold Line** (red dashed): Q25-1.5×IQR boundary  
3. **Attention Sink Quadrant** (red shaded): High attention region
4. **Sink Token Highlights** (red circles): Individual tokens identified as sinks
5. **Position Colormap**: Progression from yellow (early) to blue (late) tokens

### What to Look For

- **Clustering patterns**: How tokens group by attention/value characteristics
- **Sink positions**: Which token positions consistently act as attention sinks
- **Layer evolution**: How attention patterns change across transformer layers
- **Sequence length effects**: How longer sequences affect sink formation

## Configuration Options

### Thresholds
- `attention_threshold`: Minimum attention for threshold line (default: 0.1)
- `sink_threshold`: Percentile for identifying attention sinks (default: 0.8)  
- `value_threshold_percentile`: Percentile for value norm threshold (default: 25)

### Analysis Parameters
- `max_frames`: Number of video frames to process (higher = longer sequences)
- `target_layer`: Specific layer to analyze (default: analyzes layers 5, 11, 17, 23)

## Dependencies

Requires the existing attention analysis infrastructure:
- `attention_pattern.py` - Base Qwen2.5-VL attention extraction
- Qwen2.5-VL model and dependencies
- Standard visualization libraries (matplotlib, numpy, torch)

## Long Sequence Analysis

This tool is specifically designed for analyzing attention sink patterns in long sequences:

- **Video**: Process 20-50+ frames to create long multimodal sequences
- **Text**: Generate or provide long text inputs (2000+ tokens)  
- **Images**: Analyze multiple images as a sequence

The longer the sequence, the more pronounced attention sink patterns become.

## Understanding Results

### Healthy Attention Patterns
- Distributed attention across relevant tokens
- Value norms correlated with semantic importance
- Limited but stable attention sinks

### Attention Sink Issues  
- Excessive attention on irrelevant early tokens
- High value norms for low-importance positions
- Sink patterns that don't match content relevance

This analysis helps understand how Qwen2.5-VL manages attention in long contexts and whether sink patterns are helping or hindering performance.