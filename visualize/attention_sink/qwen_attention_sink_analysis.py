#!/usr/bin/env python3
"""
Comprehensive Attention Sink Analysis for Qwen2.5-VL
Based on the reference multi-panel analysis approach

This script provides detailed analysis including:
- Panel A: Attention sink distribution across sequence positions
- Panel B: Early vs Late sink ratio analysis  
- Panel C: Sinks per head by layer progression
- Panel D: Attention sink periodicity/clustering analysis
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
import sys
from typing import List, Tuple, Optional, Dict
from scipy import signal
from scipy.stats import pearsonr
import seaborn as sns

# Import the existing attention sink analyzer
try:
    from qwen_attention_sink import QwenAttentionSinkAnalyzer
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    from qwen_attention_sink import QwenAttentionSinkAnalyzer


class ComprehensiveAttentionSinkAnalyzer:
    """Advanced analysis of attention sink patterns following the reference approach"""
    
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct"):
        self.base_analyzer = QwenAttentionSinkAnalyzer(model_name)
    
    def analyze_sink_positions(self, attention_data: Dict, sink_threshold: float = 0.8) -> Dict:
        """Panel A: Analyze sink density across sequence positions"""
        
        seq_length = attention_data['seq_length']
        num_layers = attention_data['num_layers']
        
        # Aggregate sink positions across all layers and heads
        position_sink_counts = np.zeros(seq_length)
        
        for layer_idx in range(num_layers):
            if layer_idx not in attention_data['key_attention']:
                continue
                
            key_attention = attention_data['key_attention'][layer_idx]
            num_heads = key_attention.shape[0]
            
            for head_idx in range(num_heads):
                head_attention = key_attention[head_idx].float().numpy()
                sink_threshold_val = sink_threshold * head_attention.max()
                is_sink = head_attention > sink_threshold_val
                
                # Add to position counts
                position_sink_counts += is_sink.astype(int)
        
        return {
            'position_counts': position_sink_counts,
            'sequence_length': seq_length,
            'total_measurements': num_layers * attention_data['num_heads']
        }
    
    def analyze_early_vs_late_sinks(self, attention_data: Dict, sink_threshold: float = 0.8, 
                                   early_ratio: float = 0.3) -> Dict:
        """Panel B: Compare early vs late sink ratios"""
        
        seq_length = attention_data['seq_length']
        early_boundary = int(seq_length * early_ratio)
        
        early_sinks = 0
        late_sinks = 0
        total_sinks = 0
        
        for layer_idx in range(attention_data['num_layers']):
            if layer_idx not in attention_data['key_attention']:
                continue
                
            key_attention = attention_data['key_attention'][layer_idx]
            num_heads = key_attention.shape[0]
            
            for head_idx in range(num_heads):
                head_attention = key_attention[head_idx].float().numpy()
                sink_threshold_val = sink_threshold * head_attention.max()
                is_sink = head_attention > sink_threshold_val
                
                # Count early vs late sinks
                early_sinks += is_sink[:early_boundary].sum()
                late_sinks += is_sink[early_boundary:].sum()
                total_sinks += is_sink.sum()
        
        early_ratio_result = early_sinks / total_sinks if total_sinks > 0 else 0
        late_ratio_result = late_sinks / total_sinks if total_sinks > 0 else 0
        
        return {
            'early_sink_ratio': early_ratio_result,
            'late_sink_ratio': late_ratio_result, 
            'early_count': early_sinks,
            'late_count': late_sinks,
            'total_sinks': total_sinks,
            'early_boundary_position': early_boundary
        }
    
    def analyze_sinks_per_layer(self, attention_data: Dict, sink_threshold: float = 0.8) -> Dict:
        """Panel C: Analyze sink count progression across layers"""
        
        layer_sink_counts = []
        layer_indices = []
        
        for layer_idx in range(attention_data['num_layers']):
            if layer_idx not in attention_data['key_attention']:
                continue
                
            key_attention = attention_data['key_attention'][layer_idx]
            num_heads = key_attention.shape[0]
            
            layer_total_sinks = 0
            
            for head_idx in range(num_heads):
                head_attention = key_attention[head_idx].float().numpy()
                sink_threshold_val = sink_threshold * head_attention.max()
                is_sink = head_attention > sink_threshold_val
                layer_total_sinks += is_sink.sum()
            
            # Average sinks per head in this layer
            avg_sinks_per_head = layer_total_sinks / num_heads
            layer_sink_counts.append(avg_sinks_per_head)
            layer_indices.append(layer_idx)
        
        return {
            'layer_indices': layer_indices,
            'sinks_per_head': layer_sink_counts,
            'max_sinks': max(layer_sink_counts) if layer_sink_counts else 0,
            'min_sinks': min(layer_sink_counts) if layer_sink_counts else 0
        }
    
    def analyze_sink_periodicity(self, attention_data: Dict, sink_threshold: float = 0.8) -> Dict:
        """Panel D: Analyze periodicity and clustering of attention sinks"""
        
        # Aggregate all sink positions across layers/heads
        all_sink_positions = []
        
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
                all_sink_positions.extend(sink_positions)
        
        if len(all_sink_positions) == 0:
            return {'periodicity_score': 0, 'clustering_score': 0, 'dominant_period': 0}
        
        # Calculate periodicity using FFT
        seq_length = attention_data['seq_length']
        position_hist = np.histogram(all_sink_positions, bins=seq_length, range=(0, seq_length))[0]
        
        # FFT analysis for periodicity
        fft = np.fft.fft(position_hist)
        power_spectrum = np.abs(fft[1:seq_length//2])  # Remove DC component
        
        # Find dominant frequency
        dominant_freq_idx = np.argmax(power_spectrum)
        dominant_period = seq_length / (dominant_freq_idx + 1) if dominant_freq_idx > 0 else 0
        
        # Periodicity score - normalized power at dominant frequency
        periodicity_score = power_spectrum[dominant_freq_idx] / np.sum(power_spectrum) * 10
        
        # Clustering score - measure of position variance
        if len(all_sink_positions) > 1:
            position_std = np.std(all_sink_positions)
            # Normalize by sequence length - lower std = higher clustering
            clustering_score = (1 - position_std / seq_length) * 10
        else:
            clustering_score = 0
        
        return {
            'periodicity_score': periodicity_score,
            'clustering_score': clustering_score,
            'dominant_period': dominant_period,
            'sink_positions': all_sink_positions,
            'position_histogram': position_hist
        }
    
    def create_comprehensive_analysis_plot(self, attention_data: Dict, 
                                         output_path: str = None,
                                         figsize: Tuple[int, int] = (16, 12)):
        """Create 4-panel comprehensive analysis plot like the reference"""
        
        # Perform all analyses
        print("Analyzing sink positions...")
        position_analysis = self.analyze_sink_positions(attention_data)
        
        print("Analyzing early vs late sinks...")  
        early_late_analysis = self.analyze_early_vs_late_sinks(attention_data)
        
        print("Analyzing sinks per layer...")
        layer_analysis = self.analyze_sinks_per_layer(attention_data)
        
        print("Analyzing sink periodicity...")
        periodicity_analysis = self.analyze_sink_periodicity(attention_data)
        
        # Create 2x2 subplot layout
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        
        # Panel A: Sink Density by Position
        positions = np.arange(len(position_analysis['position_counts']))
        ax1.bar(positions, position_analysis['position_counts'], 
                color='steelblue', alpha=0.7, width=1.0)
        ax1.set_title('Panel A: Qwen2.5-VL Attention Sink Patterns', 
                     fontsize=12, color='blue', fontweight='bold')
        ax1.set_xlabel('Sequence Position')
        ax1.set_ylabel('Sink Density')
        ax1.grid(True, alpha=0.3)
        
        # Add model info in legend
        model_info = f"qwen2.5vl_{attention_data['num_layers']}L_{attention_data['num_heads']}H_{attention_data['seq_length']}T"
        ax1.legend([model_info], loc='upper right', fontsize=8)
        
        # Panel B: Early vs Late Sink Ratio
        categories = ['Early\n(First 30%)', 'Late\n(Last 70%)']
        ratios = [early_late_analysis['early_sink_ratio'], 
                 early_late_analysis['late_sink_ratio']]
        
        colors = ['#d62728', '#1f77b4']  # Red for early, blue for late
        bars = ax2.bar(categories, ratios, color=colors, alpha=0.8)
        ax2.set_title('Panel B: Early vs Late Sinks', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Sink Ratio')
        ax2.set_ylim(0, 1.0)
        
        # Add ratio labels on bars
        for i, (bar, ratio) in enumerate(zip(bars, ratios)):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{ratio:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Panel C: Sinks per Head by Layer
        ax3.plot(layer_analysis['layer_indices'], layer_analysis['sinks_per_head'],
                'o-', color='steelblue', linewidth=2, markersize=6, label='Qwen2.5-VL')
        ax3.set_title('Panel C: Sinks per Head by Layer', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Layer')
        ax3.set_ylabel('Sinks per Head')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Panel D: Attention Sink Clustering Analysis
        categories_d = ['Clustering\nScore', 'Periodicity\nScore']
        scores = [periodicity_analysis['clustering_score'], 
                 periodicity_analysis['periodicity_score']]
        
        colors_d = ['#d62728', '#1f77b4']
        bars_d = ax4.bar(categories_d, scores, color=colors_d, alpha=0.8)
        ax4.set_title('Panel D: Attention Sink Structure Analysis', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Score')
        ax4.set_ylim(0, 10)
        
        # Add score labels on bars
        for i, (bar, score) in enumerate(zip(bars_d, scores)):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{score:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Overall title and summary
        main_title = f'Attention Sink Analysis: Qwen2.5-VL Architecture'
        summary = f"Attention sink patterns for {attention_data['input_description']} ({attention_data['seq_length']} tokens)"
        
        fig.suptitle(f'{main_title}\n{summary}', fontsize=14, fontweight='bold', y=0.95)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.88)
        
        # Save if path provided
        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"Comprehensive analysis saved to: {output_path}")
        
        return fig, {
            'position_analysis': position_analysis,
            'early_late_analysis': early_late_analysis, 
            'layer_analysis': layer_analysis,
            'periodicity_analysis': periodicity_analysis
        }
    
    def generate_analysis_report(self, attention_data: Dict, analysis_results: Dict, 
                               output_path: str = None):
        """Generate detailed text report of findings"""
        
        report = []
        report.append("=== QWEN2.5-VL ATTENTION SINK COMPREHENSIVE ANALYSIS ===\n")
        report.append(f"Input: {attention_data['input_description']}")
        report.append(f"Sequence Length: {attention_data['seq_length']} tokens")  
        report.append(f"Model: {attention_data['num_layers']} layers, {attention_data['num_heads']} heads\n")
        
        # Position Analysis
        pos_analysis = analysis_results['position_analysis']
        peak_position = np.argmax(pos_analysis['position_counts'])
        max_density = pos_analysis['position_counts'][peak_position]
        
        report.append("=== PANEL A: POSITION ANALYSIS ===")
        report.append(f"Peak sink density at position: {peak_position}")
        report.append(f"Maximum density value: {max_density}")
        report.append(f"Early positions (0-100) sink density: {pos_analysis['position_counts'][:100].sum()}")
        report.append("")
        
        # Early vs Late Analysis  
        early_late = analysis_results['early_late_analysis']
        report.append("=== PANEL B: EARLY VS LATE ANALYSIS ===")
        report.append(f"Early sink ratio: {early_late['early_sink_ratio']:.3f}")
        report.append(f"Late sink ratio: {early_late['late_sink_ratio']:.3f}")
        report.append(f"Early sinks: {early_late['early_count']}")
        report.append(f"Late sinks: {early_late['late_count']}")
        report.append(f"Total sinks: {early_late['total_sinks']}")
        
        if early_late['early_sink_ratio'] > 0.7:
            report.append(">> FINDING: Strong early-position attention sink bias detected")
        elif early_late['late_sink_ratio'] > 0.7:
            report.append(">> FINDING: Strong late-position attention sink bias detected")
        else:
            report.append(">> FINDING: Balanced distribution between early and late sinks")
        report.append("")
        
        # Layer Analysis
        layer_analysis = analysis_results['layer_analysis']
        peak_layer = layer_analysis['layer_indices'][np.argmax(layer_analysis['sinks_per_head'])]
        max_sinks = max(layer_analysis['sinks_per_head'])
        min_sinks = min(layer_analysis['sinks_per_head'])
        
        report.append("=== PANEL C: LAYER PROGRESSION ANALYSIS ===")
        report.append(f"Peak sink activity at layer: {peak_layer}")
        report.append(f"Maximum sinks per head: {max_sinks:.2f}")
        report.append(f"Minimum sinks per head: {min_sinks:.2f}")
        report.append(f"Sink variation across layers: {max_sinks - min_sinks:.2f}")
        report.append("")
        
        # Periodicity Analysis
        periodicity = analysis_results['periodicity_analysis']
        report.append("=== PANEL D: STRUCTURE ANALYSIS ===")
        report.append(f"Clustering score: {periodicity['clustering_score']:.2f}")
        report.append(f"Periodicity score: {periodicity['periodicity_score']:.2f}")
        report.append(f"Dominant period: {periodicity['dominant_period']:.1f} tokens")
        
        if periodicity['clustering_score'] > 7:
            report.append(">> FINDING: High clustering - sinks concentrated in specific positions")
        elif periodicity['periodicity_score'] > 5:
            report.append(">> FINDING: Periodic pattern detected in sink distribution")
        else:
            report.append(">> FINDING: Distributed sink pattern across sequence")
        
        report_text = "\n".join(report)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            print(f"Analysis report saved to: {output_path}")
        
        return report_text


def main():
    """Main function for comprehensive attention sink analysis"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Comprehensive Qwen2.5-VL Attention Sink Analysis')
    parser.add_argument('--video', type=str, help='Video file path')
    parser.add_argument('--question', type=str, default="What is happening in this video?",
                       help='Question for analysis')
    parser.add_argument('--max-frames', type=int, default=16, help='Maximum frames')
    parser.add_argument('--output', type=str, 
                       default='visualize/attention_sink/attention_sink',
                       help='Output directory')
    
    args = parser.parse_args()
    
    try:
        # Initialize analyzer
        print("Initializing comprehensive attention sink analyzer...")
        analyzer = ComprehensiveAttentionSinkAnalyzer()
        
        # Extract attention data
        print("Extracting attention data...")
        if args.video:
            attention_data = analyzer.base_analyzer.extract_attention_and_values(
                video_path=args.video,
                question=args.question,
                max_frames=args.max_frames
            )
        else:
            # Use generated text for testing
            long_text = analyzer.base_analyzer.extractor.create_long_text_input(target_length=2000)
            attention_data = analyzer.base_analyzer.extract_attention_and_values(
                text=long_text
            )
        
        # Create comprehensive analysis
        output_plot = os.path.join(args.output, "comprehensive_attention_sink_analysis.png")
        output_report = os.path.join(args.output, "comprehensive_analysis_report.txt")
        
        os.makedirs(args.output, exist_ok=True)
        
        fig, analysis_results = analyzer.create_comprehensive_analysis_plot(
            attention_data, output_path=output_plot
        )
        
        # Generate text report
        analyzer.generate_analysis_report(attention_data, analysis_results, output_report)
        
        plt.show()
        
        print(f"\n=== COMPREHENSIVE ANALYSIS COMPLETE ===")
        print(f"Results saved to: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()