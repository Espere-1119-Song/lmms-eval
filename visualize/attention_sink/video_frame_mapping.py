#!/usr/bin/env python3
"""
Video Frame Attention Sink Mapping for Qwen2.5-VL

This script maps attention sink positions back to specific video frames,
allowing us to identify which frames are receiving disproportionate attention.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
import sys
from typing import List, Tuple, Optional, Dict
import cv2
from PIL import Image

# Import existing analyzers
try:
    from qwen_attention_sink import QwenAttentionSinkAnalyzer
    from attention_pattern import QwenAttentionExtractor
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    parent_dir = os.path.dirname(current_dir)
    attention_pattern_dir = os.path.join(parent_dir, 'attention_pattern')
    sys.path.append(attention_pattern_dir)
    from qwen_attention_sink import QwenAttentionSinkAnalyzer
    from attention_pattern import QwenAttentionExtractor


class VideoFrameAttentionMapper:
    """Maps attention sink positions to video frames"""
    
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct"):
        self.analyzer = QwenAttentionSinkAnalyzer(model_name)
        self.extractor = self.analyzer.extractor
    
    def analyze_token_frame_mapping(self, video_path: str, question: str, max_frames: int = 16):
        """Analyze how tokens are distributed across video frames"""
        
        print("=== TOKEN-FRAME MAPPING ANALYSIS ===")
        
        # First, get detailed token distribution analysis
        token_analysis = self.extractor.analyze_token_distribution(
            video_path=video_path,
            question=question,
            max_frames=max_frames
        )
        
        if not token_analysis:
            print("Failed to analyze token distribution")
            return None
        
        # Extract key information
        total_tokens = token_analysis['total_tokens']
        num_frames = token_analysis['num_frames'] 
        question_tokens = token_analysis['question_tokens']
        estimated_vision_tokens = token_analysis['estimated_vision_tokens']
        tokens_per_frame = token_analysis['estimated_tokens_per_frame']
        
        print(f"Total tokens: {total_tokens}")
        print(f"Question tokens: ~{question_tokens}")
        print(f"Vision tokens: ~{estimated_vision_tokens}")
        print(f"Frames: {num_frames}")
        print(f"Tokens per frame: ~{tokens_per_frame:.1f}")
        
        # Create frame boundaries (approximate)
        frame_boundaries = []
        current_pos = question_tokens  # Question comes first in the sequence
        
        frame_boundaries.append(0)  # Start of question
        frame_boundaries.append(question_tokens)  # Start of vision tokens
        
        # Add frame boundaries
        for frame_idx in range(num_frames):
            if frame_idx > 0:  # Skip first frame boundary (already added)
                current_pos += int(tokens_per_frame)
                frame_boundaries.append(min(current_pos, total_tokens))
        
        frame_boundaries.append(total_tokens)  # End of sequence
        
        return {
            'frame_boundaries': frame_boundaries,
            'total_tokens': total_tokens,
            'num_frames': num_frames,
            'question_tokens': question_tokens,
            'vision_tokens': estimated_vision_tokens,
            'tokens_per_frame': tokens_per_frame,
            'video_path': video_path,
            'question': question
        }
    
    def map_sinks_to_frames(self, attention_data: Dict, frame_mapping: Dict, 
                           sink_threshold: float = 0.8):
        """Map attention sink positions to specific video frames"""
        
        frame_boundaries = frame_mapping['frame_boundaries']
        num_frames = frame_mapping['num_frames']
        question_tokens = frame_mapping['question_tokens']
        
        # Initialize frame sink counts
        frame_sink_counts = np.zeros(num_frames + 1)  # +1 for question "frame"
        frame_sink_details = {i: [] for i in range(num_frames + 1)}
        
        print("\n=== MAPPING SINKS TO FRAMES ===")
        
        total_sinks_found = 0
        
        # Process each layer and head
        for layer_idx in range(attention_data['num_layers']):
            if layer_idx not in attention_data['key_attention']:
                continue
                
            key_attention = attention_data['key_attention'][layer_idx]
            num_heads = key_attention.shape[0]
            
            for head_idx in range(num_heads):
                head_attention = key_attention[head_idx].float().numpy()
                sink_threshold_val = sink_threshold * head_attention.max()
                is_sink = head_attention > sink_threshold_val
                
                sink_positions = np.where(is_sink)[0]
                total_sinks_found += len(sink_positions)
                
                # Map each sink to its frame
                for pos in sink_positions:
                    # Determine which frame this position belongs to
                    frame_idx = self._position_to_frame(pos, frame_boundaries, question_tokens)
                    
                    frame_sink_counts[frame_idx] += 1
                    frame_sink_details[frame_idx].append({
                        'layer': layer_idx,
                        'head': head_idx, 
                        'position': pos,
                        'attention_value': head_attention[pos]
                    })
        
        print(f"Total sinks found: {total_sinks_found}")
        print(f"Question region sinks: {frame_sink_counts[0]}")
        for i in range(1, num_frames + 1):
            print(f"Frame {i-1} sinks: {frame_sink_counts[i]}")
        
        return {
            'frame_sink_counts': frame_sink_counts,
            'frame_sink_details': frame_sink_details,
            'total_sinks': total_sinks_found
        }
    
    def _position_to_frame(self, position: int, frame_boundaries: List[int], question_tokens: int):
        """Convert token position to frame index"""
        
        if position < question_tokens:
            return 0  # Question region
        
        # Find which frame this position belongs to
        for i in range(1, len(frame_boundaries)):
            if position < frame_boundaries[i]:
                return i
        
        return len(frame_boundaries) - 2  # Last frame
    
    def visualize_frame_attention_mapping(self, video_path: str, frame_mapping: Dict, 
                                        sink_mapping: Dict, max_frames: int = 16,
                                        output_path: str = None):
        """Create visualization showing attention sinks mapped to video frames"""
        
        # Load video frames for visualization
        frames = self.extractor.load_video_frames(video_path, max_frames=max_frames)
        
        # Create figure with frame thumbnails and attention data
        fig = plt.figure(figsize=(20, 12))
        
        # Calculate grid layout
        frame_cols = min(4, len(frames))
        frame_rows = (len(frames) + frame_cols - 1) // frame_cols
        
        # Top section: Frame thumbnails with sink counts
        for i, frame in enumerate(frames):
            ax = plt.subplot(frame_rows + 2, frame_cols, i + 1)
            
            # Display frame
            ax.imshow(frame)
            ax.set_xticks([])
            ax.set_yticks([])
            
            # Get sink count for this frame (+1 because frame_sink_counts[0] is question)
            sink_count = int(sink_mapping['frame_sink_counts'][i + 1])
            
            # Add sink count overlay
            if sink_count > 0:
                # Red background for frames with sinks
                ax.add_patch(Rectangle((0, 0), frame.width, 30, 
                                     facecolor='red', alpha=0.7, transform=ax.transData))
                text_color = 'white'
                ax.set_title(f'Frame {i}\n{sink_count} Sinks', 
                           fontsize=12, fontweight='bold', color='red')
            else:
                ax.set_title(f'Frame {i}\n{sink_count} Sinks', 
                           fontsize=12, color='gray')
        
        # Middle section: Token mapping visualization
        ax_tokens = plt.subplot(frame_rows + 2, 1, frame_rows + 1)
        
        # Create token position visualization
        total_tokens = frame_mapping['total_tokens']
        question_tokens = frame_mapping['question_tokens']
        
        # Draw token regions
        positions = np.arange(total_tokens)
        
        # Question region
        ax_tokens.barh(0, question_tokens, left=0, height=0.5, 
                      color='lightblue', alpha=0.7, label='Question Tokens')
        
        # Frame regions  
        frame_boundaries = frame_mapping['frame_boundaries']
        colors = plt.cm.Set3(np.linspace(0, 1, len(frames)))
        
        for i in range(len(frames)):
            start_pos = frame_boundaries[i + 1]
            if i < len(frames) - 1:
                width = frame_boundaries[i + 2] - start_pos
            else:
                width = total_tokens - start_pos
            
            sink_count = int(sink_mapping['frame_sink_counts'][i + 1])
            alpha = 0.3 + (sink_count / max(sink_mapping['frame_sink_counts'])) * 0.7
            
            ax_tokens.barh(0, width, left=start_pos, height=0.5,
                          color=colors[i], alpha=alpha, 
                          label=f'Frame {i} ({sink_count} sinks)')
        
        ax_tokens.set_xlabel('Token Position')
        ax_tokens.set_ylabel('')
        ax_tokens.set_title('Token-to-Frame Mapping (Darkness = More Attention Sinks)')
        ax_tokens.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax_tokens.set_ylim(-0.3, 0.8)
        
        # Bottom section: Sink statistics
        ax_stats = plt.subplot(frame_rows + 2, 1, frame_rows + 2)
        
        # Bar chart of sink counts per frame
        frame_indices = list(range(-1, len(frames)))  # -1 for question
        frame_labels = ['Question'] + [f'Frame {i}' for i in range(len(frames))]
        sink_counts = [sink_mapping['frame_sink_counts'][i] for i in range(len(frames) + 1)]
        
        bars = ax_stats.bar(frame_indices, sink_counts, 
                           color=['lightblue'] + [colors[i] for i in range(len(frames))],
                           alpha=0.7)
        
        # Add value labels on bars
        for bar, count in zip(bars, sink_counts):
            if count > 0:
                ax_stats.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                             f'{int(count)}', ha='center', va='bottom', fontweight='bold')
        
        ax_stats.set_xlabel('Video Frames')
        ax_stats.set_ylabel('Attention Sink Count')
        ax_stats.set_title('Attention Sink Distribution Across Video Frames')
        ax_stats.set_xticks(frame_indices)
        ax_stats.set_xticklabels(frame_labels, rotation=45)
        ax_stats.grid(True, alpha=0.3)
        
        # Overall title
        question_sink_ratio = sink_mapping['frame_sink_counts'][0] / sink_mapping['total_sinks']
        vision_sink_ratio = 1 - question_sink_ratio
        
        fig.suptitle(f'Video Frame Attention Sink Mapping\n'
                    f'Question Sinks: {question_sink_ratio:.1%} | Vision Sinks: {vision_sink_ratio:.1%} | '
                    f'Total: {sink_mapping["total_sinks"]} sinks',
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.9)
        
        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"Frame mapping visualization saved to: {output_path}")
        
        return fig
    
    def generate_frame_analysis_report(self, frame_mapping: Dict, sink_mapping: Dict, 
                                     output_path: str = None):
        """Generate detailed report of frame-level attention sink analysis"""
        
        report = []
        report.append("=== VIDEO FRAME ATTENTION SINK ANALYSIS ===\n")
        
        # Basic statistics
        total_sinks = sink_mapping['total_sinks']
        question_sinks = sink_mapping['frame_sink_counts'][0]
        vision_sinks = total_sinks - question_sinks
        
        report.append(f"Video: {frame_mapping['video_path']}")
        report.append(f"Question: {frame_mapping['question']}")
        report.append(f"Total frames: {frame_mapping['num_frames']}")
        report.append(f"Total tokens: {frame_mapping['total_tokens']}")
        report.append(f"Tokens per frame: ~{frame_mapping['tokens_per_frame']:.1f}\n")
        
        # Sink distribution
        report.append("=== ATTENTION SINK DISTRIBUTION ===")
        report.append(f"Total sinks detected: {total_sinks}")
        report.append(f"Question region sinks: {question_sinks} ({question_sinks/total_sinks:.1%})")
        report.append(f"Vision region sinks: {vision_sinks} ({vision_sinks/total_sinks:.1%})\n")
        
        # Per-frame analysis
        report.append("=== PER-FRAME ANALYSIS ===")
        frame_counts = sink_mapping['frame_sink_counts'][1:]  # Skip question
        
        for i, count in enumerate(frame_counts):
            percentage = count / total_sinks if total_sinks > 0 else 0
            report.append(f"Frame {i}: {int(count)} sinks ({percentage:.1%})")
            
            # Show top sink details for this frame
            frame_sinks = sink_mapping['frame_sink_details'][i + 1]
            if frame_sinks:
                frame_sinks.sort(key=lambda x: x['attention_value'], reverse=True)
                top_sink = frame_sinks[0]
                report.append(f"  └─ Top sink: Layer {top_sink['layer']}, Head {top_sink['head']}, "
                            f"Pos {top_sink['position']}, Attn {top_sink['attention_value']:.4f}")
        
        report.append("")
        
        # Key findings
        report.append("=== KEY FINDINGS ===")
        
        if question_sinks / total_sinks > 0.8:
            report.append("🚨 CRITICAL: >80% of attention sinks in question region")
            report.append("   → Model heavily biased toward question tokens")
        
        # Find most attended frame
        max_frame_idx = np.argmax(frame_counts)
        max_frame_sinks = frame_counts[max_frame_idx]
        
        if max_frame_sinks > 0:
            report.append(f"📍 Most attended frame: Frame {max_frame_idx} ({int(max_frame_sinks)} sinks)")
            
            if max_frame_idx == 0:
                report.append("   → First frame bias detected")
            elif max_frame_idx == len(frame_counts) - 1:
                report.append("   → Last frame bias detected")
        
        # Check for frame attention imbalance
        if len(frame_counts) > 0:
            frame_std = np.std(frame_counts)
            frame_mean = np.mean(frame_counts)
            if frame_std / frame_mean > 1.0:  # High relative variation
                report.append("⚠️  High frame attention imbalance detected")
                report.append(f"   → Standard deviation: {frame_std:.1f}, Mean: {frame_mean:.1f}")
        
        report_text = "\n".join(report)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            print(f"Frame analysis report saved to: {output_path}")
        
        return report_text


def main():
    """Main function for video frame attention mapping"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Video Frame Attention Sink Mapping')
    parser.add_argument('--video', type=str, required=True, help='Video file path')
    parser.add_argument('--question', type=str, default="What is happening in this video?")
    parser.add_argument('--max-frames', type=int, default=16)
    parser.add_argument('--output', type=str, 
                       default='visualize/attention_sink/attention_sink',
                       help='Output directory')
    
    args = parser.parse_args()
    
    try:
        mapper = VideoFrameAttentionMapper()
        
        # Step 1: Analyze token-frame mapping
        print("Step 1: Analyzing token-frame mapping...")
        frame_mapping = mapper.analyze_token_frame_mapping(
            args.video, args.question, args.max_frames
        )
        
        if not frame_mapping:
            print("Failed to analyze frame mapping")
            return
        
        # Step 2: Extract attention data
        print("Step 2: Extracting attention data...")
        attention_data = mapper.analyzer.extract_attention_and_values(
            video_path=args.video,
            question=args.question,
            max_frames=args.max_frames
        )
        
        # Step 3: Map sinks to frames
        print("Step 3: Mapping attention sinks to video frames...")
        sink_mapping = mapper.map_sinks_to_frames(attention_data, frame_mapping)
        
        # Step 4: Create visualizations
        print("Step 4: Creating frame mapping visualization...")
        os.makedirs(args.output, exist_ok=True)
        
        viz_path = os.path.join(args.output, "video_frame_attention_mapping.png")
        report_path = os.path.join(args.output, "frame_analysis_report.txt")
        
        mapper.visualize_frame_attention_mapping(
            args.video, frame_mapping, sink_mapping, 
            args.max_frames, viz_path
        )
        
        # Step 5: Generate report
        print("Step 5: Generating analysis report...")
        mapper.generate_frame_analysis_report(
            frame_mapping, sink_mapping, report_path
        )
        
        plt.show()
        
        print(f"\n=== FRAME MAPPING ANALYSIS COMPLETE ===")
        print(f"Results saved to: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()