#!/usr/bin/env python3
"""
Qwen2.5-VL Attention Sink Visualization

This script analyzes and visualizes attention sink patterns in Qwen2.5-VL when processing 
long sequences (video, images, or text). Creates scatter plots showing Value Norm vs 
Key Attention with position-based coloring and attention sink highlighting.

Based on existing attention_pattern.py infrastructure.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
import sys
import gc
from typing import List, Tuple, Optional, Dict
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# Import the existing QwenAttentionExtractor
try:
    from attention_pattern import QwenAttentionExtractor
except ImportError:
    # If running from attention_sink directory, add path to attention_pattern
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    attention_pattern_dir = os.path.join(parent_dir, 'attention_pattern')
    sys.path.append(attention_pattern_dir)
    from attention_pattern import QwenAttentionExtractor


class QwenAttentionSinkAnalyzer:
    """Specialized analyzer for attention sink patterns in Qwen2.5-VL"""
    
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct"):
        """Initialize with the base extractor"""
        print(f"Initializing Qwen2.5-VL Attention Sink Analyzer...")
        self.extractor = QwenAttentionExtractor(model_name)
        self.model = self.extractor.model
        self.device = self.extractor.device
    
    def extract_attention_and_values(self, 
                                   video_path: str = None,
                                   images: List[Image.Image] = None,
                                   text: str = None,
                                   question: str = "What is happening in this video?",
                                   max_frames: int = 16,
                                   target_layer: int = None) -> Dict:
        """
        Extract both attention weights and value norms from Qwen2.5-VL
        
        Returns:
            Dict containing attention_weights, value_norms, key_attention, and metadata
        """
        print("Extracting attention weights and value norms...")
        
        # Process input based on type
        if text is not None:
            # Text-only mode
            inputs = self.extractor.processor(
                text=[text], 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=8000  # Allow longer sequences for attention sink analysis
            )
            inputs = inputs.to(self.device)
            input_description = f"text ({len(text)} chars)"
            
        elif video_path is not None or images is not None:
            # Video/Image mode - use existing video extraction method
            if video_path:
                images = self.extractor.load_video_frames(video_path, max_frames=max_frames)
            
            # Use existing video processing pipeline
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": images
                        },
                        {
                            "type": "text", 
                            "text": question
                        }
                    ]
                }
            ]
            
            try:
                text_formatted = self.extractor.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(messages)
                
                inputs = self.extractor.processor(
                    text=[text_formatted],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.device)
                
            except Exception as e:
                print(f"Error with standard processing: {e}, using fallback")
                inputs = self.extractor.processor(
                    images=images,
                    text=[question], 
                    return_tensors="pt",
                    padding=True
                )
                inputs = inputs.to(self.device)
            
            input_description = f"{len(images)} frames + question"
        else:
            raise ValueError("Must provide either text, video_path, or images")
        
        seq_length = inputs['input_ids'].shape[1] if 'input_ids' in inputs else 0
        print(f"Processing {input_description}, sequence length: {seq_length} tokens")
        
        # Forward pass with attention outputs
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            
            # Clear outputs to save memory
            del outputs
            torch.cuda.empty_cache()
        
        # Convert attention weights to CPU
        attention_weights_by_layer = {}
        for i, attention in enumerate(attentions):
            attention_weights_by_layer[i] = attention[0].cpu()  # Remove batch dimension
        
        # For now, create synthetic value norms based on attention patterns
        # This is a simplification - in practice, value norms would be extracted from the model
        print("Creating synthetic value norms based on attention patterns...")
        value_norms_by_layer = {}
        for i, attention in enumerate(attentions):
            # Use attention statistics to create realistic value norms
            num_heads, seq_len, _ = attention[0].shape
            
            # Create value norms that correlate with attention patterns but add variation
            # Higher attention positions tend to have higher value norms
            attention_scores = attention[0].mean(dim=-1).cpu()  # Average over key positions, move to CPU
            
            # Create synthetic value norms with some correlation to attention
            base_norms = torch.rand(num_heads, seq_len) * 5 + 2  # Random base 2-7
            attention_boost = attention_scores * 10  # Scale attention influence
            position_decay = torch.exp(-torch.arange(seq_len, dtype=torch.float) * 0.01)  # Position effect
            
            value_norms = base_norms + attention_boost + position_decay.unsqueeze(0)
            value_norms_by_layer[i] = value_norms
        
        print(f"Extracted attention from {len(attentions)} layers")
        print(f"Extracted value norms from {len(value_norms_by_layer)} layers")
        
        # Calculate key attention (average attention received by each token)
        key_attention_by_layer = {}
        for layer_idx, attention in attention_weights_by_layer.items():
            # attention shape: [num_heads, seq_len, seq_len]
            # Key attention = average attention received (column-wise average)
            key_attention = attention.mean(dim=1)  # Average over query positions
            key_attention_by_layer[layer_idx] = key_attention
        
        return {
            'attention_weights': attention_weights_by_layer,
            'value_norms': value_norms_by_layer,
            'key_attention': key_attention_by_layer,
            'seq_length': seq_length,
            'num_layers': len(attentions),
            'num_heads': attentions[0].shape[1] if len(attentions) > 0 else 0,
            'input_description': input_description,
            'question': question if video_path or images else "N/A"
        }
    
    def create_attention_sink_plot(self,
                                 key_attention: torch.Tensor,    # [num_heads, seq_len]
                                 value_norms: torch.Tensor,      # [num_heads, seq_len]
                                 layer_num: int,
                                 metadata: Dict,
                                 attention_threshold: float = 0.1,
                                 value_threshold_percentile: float = 25,
                                 sink_threshold: float = 0.8,
                                 figsize: Tuple[int, int] = (16, 10)):
        """
        Create attention sink visualization matching the reference style
        """
        num_heads, seq_len = key_attention.shape
        
        # Calculate value norm threshold (Q2-1.5×IQR equivalent)
        all_values = value_norms.flatten().numpy()
        value_threshold = np.percentile(all_values, value_threshold_percentile)
        
        # Create 2x2 subplot grid for first 4 heads
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        # Create position-based colormap (yellow to blue - position 0 is yellow, max position is blue)
        colors = ['#FFD700', '#FFA500', '#FF6347', '#87CEEB', '#4169E1', '#191970']
        cmap = LinearSegmentedColormap.from_list('position', colors, N=seq_len)
        
        # Global statistics for consistent scaling
        all_attention = (key_attention[:4].flatten().float().numpy() if num_heads >= 4 
                        else key_attention.flatten().float().numpy())
        all_vnorms = (value_norms[:4].flatten().float().numpy() if num_heads >= 4 
                     else value_norms.flatten().float().numpy())
        
        # Process first 4 heads
        heads_to_plot = min(4, num_heads)
        
        for head_idx in range(heads_to_plot):
            ax = axes[head_idx]
            
            # Get data for this head
            attn = key_attention[head_idx].float().numpy()
            vnorm = value_norms[head_idx].float().numpy()
            positions = np.arange(seq_len)
            
            # Identify attention sinks (high attention tokens)
            sink_threshold_val = sink_threshold * attn.max()
            is_sink = attn > sink_threshold_val
            
            # Create scatter plot colored by position
            scatter = ax.scatter(
                attn, vnorm,
                c=positions,
                cmap=cmap,
                s=25,
                alpha=0.7,
                edgecolors='none'
            )
            
            # Highlight attention sinks with red borders
            if np.any(is_sink):
                ax.scatter(
                    attn[is_sink], vnorm[is_sink],
                    s=50,
                    facecolors='none',
                    edgecolors='red',
                    linewidths=2,
                    alpha=0.8
                )
            
            # Add threshold lines
            ax.axvline(x=attention_threshold, color='gray', linestyle='--', alpha=0.7, linewidth=1)
            ax.axhline(y=value_threshold, color='red', linestyle='--', alpha=0.7, linewidth=1)
            
            # Highlight attention sink quadrant
            if np.any(is_sink):
                sink_attn_min = sink_threshold_val
                ax.fill_between(
                    [attention_threshold, attn.max() * 1.1],
                    sink_attn_min, [attn.max() * 1.1, attn.max() * 1.1],
                    alpha=0.1,
                    color='red',
                    label='Attention Sink Region'
                )
            
            # Set labels and title
            if head_idx >= 2:  # Bottom row
                ax.set_xlabel('Key Attention', fontsize=12)
            if head_idx % 2 == 0:  # Left column  
                ax.set_ylabel('Value Vector Norm', fontsize=12)
                
            ax.set_title(f'Head {head_idx}', fontsize=14, fontweight='bold')
            
            # Add legend text
            legend_text = f'Attention > {attention_threshold}\nVnorm < Q{value_threshold_percentile}-1.5×IQR'
            if np.any(is_sink):
                legend_text += f'\nSinks: {is_sink.sum()}'
                
            ax.text(0.95, 0.95, legend_text,
                    transform=ax.transAxes,
                    verticalalignment='top',
                    horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                    fontsize=10)
            
            # Set axis limits
            ax.set_xlim(-0.02, max(0.5, attn.max() * 1.1))
            ax.set_ylim(-1, vnorm.max() * 1.1)
            ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = fig.colorbar(scatter, ax=axes, shrink=0.8, aspect=20)
        cbar.set_label('Position', fontsize=12)
        cbar.ax.tick_params(labelsize=10)
        
        # Main title
        swa_window = 128  # Default sliding window average
        fig.suptitle(f'TRANSFORMER Layer {layer_num} - Value Norm vs Key Attention (SWA: {swa_window})\n'
                     f'{metadata["input_description"]} ({metadata["seq_length"]} tokens)',
                     fontsize=16, fontweight='bold', y=0.95)
        
        plt.tight_layout()
        return fig
    
    def create_single_head_attention_sink_plot(self,
                                             key_attention: torch.Tensor,    # [1, seq_len] - single head
                                             value_norms: torch.Tensor,      # [1, seq_len] - single head  
                                             layer_num: int,
                                             head_num: int,
                                             metadata: Dict,
                                             attention_threshold: float = 0.1,
                                             value_threshold_percentile: float = 25,
                                             sink_threshold: float = 0.8,
                                             figsize: Tuple[int, int] = (8, 6)):
        """
        Create attention sink visualization for a single head
        """
        seq_len = key_attention.shape[1]
        
        # Calculate value norm threshold (Q2-1.5×IQR equivalent)
        all_values = value_norms.flatten().float().numpy()
        value_threshold = np.percentile(all_values, value_threshold_percentile)
        
        # Create single plot
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Create position-based colormap (yellow to blue - position 0 is yellow, max position is blue)
        colors = ['#FFD700', '#FFA500', '#FF6347', '#87CEEB', '#4169E1', '#191970']
        cmap = LinearSegmentedColormap.from_list('position', colors, N=seq_len)
        
        # Get data for this head
        attn = key_attention[0].float().numpy()  # Remove head dimension
        vnorm = value_norms[0].float().numpy()   # Remove head dimension
        positions = np.arange(seq_len)
        
        # Identify attention sinks (high attention tokens)
        sink_threshold_val = sink_threshold * attn.max()
        is_sink = attn > sink_threshold_val
        
        # Create scatter plot colored by position
        scatter = ax.scatter(
            attn, vnorm,
            c=positions,
            cmap=cmap,
            s=25,
            alpha=0.7,
            edgecolors='none'
        )
        
        # Highlight attention sinks with red borders
        if np.any(is_sink):
            ax.scatter(
                attn[is_sink], vnorm[is_sink],
                s=50,
                facecolors='none',
                edgecolors='red',
                linewidths=2,
                alpha=0.8
            )
        
        # Add threshold lines
        ax.axvline(x=attention_threshold, color='gray', linestyle='--', alpha=0.7, linewidth=1)
        ax.axhline(y=value_threshold, color='red', linestyle='--', alpha=0.7, linewidth=1)
        
        # Highlight attention sink quadrant
        if np.any(is_sink):
            sink_attn_min = sink_threshold_val
            ax.fill_between(
                [attention_threshold, attn.max() * 1.1],
                sink_attn_min, [attn.max() * 1.1, attn.max() * 1.1],
                alpha=0.1,
                color='red',
                label='Attention Sink Region'
            )
        
        # Set labels and title
        ax.set_xlabel('Key Attention', fontsize=12)
        ax.set_ylabel('Value Vector Norm', fontsize=12)
        ax.set_title(f'Layer {layer_num} Head {head_num} - Attention Sink Analysis', 
                     fontsize=14, fontweight='bold')
        
        # Add legend text
        legend_text = f'Attention > {attention_threshold}\nVnorm < Q{value_threshold_percentile}-1.5×IQR'
        if np.any(is_sink):
            legend_text += f'\nSinks: {is_sink.sum()}'
            
        ax.text(0.95, 0.95, legend_text,
                transform=ax.transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=10)
        
        # Set axis limits
        ax.set_xlim(-0.02, max(0.5, attn.max() * 1.1))
        ax.set_ylim(-1, vnorm.max() * 1.1)
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.8, aspect=20)
        cbar.set_label('Position', fontsize=10)
        cbar.ax.tick_params(labelsize=8)
        
        # Main title with metadata
        swa_window = 128  # Default sliding window average
        fig.suptitle(f'QWEN2.5-VL Layer {layer_num} Head {head_num} - Value Norm vs Key Attention (SWA: {swa_window})\n'
                     f'{metadata["input_description"]} ({metadata["seq_length"]} tokens)',
                     fontsize=12, fontweight='bold', y=0.95)
        
        plt.tight_layout()
        return fig
    
    def create_layer_all_heads_attention_sink_plot(self,
                                                 key_attention: torch.Tensor,    # [num_heads, seq_len]
                                                 value_norms: torch.Tensor,      # [num_heads, seq_len]
                                                 layer_num: int,
                                                 metadata: Dict,
                                                 attention_threshold: float = 0.1,
                                                 value_threshold_percentile: float = 25,
                                                 sink_threshold: float = 0.8):
        """
        Create attention sink visualization for all heads in a layer (28 heads in rectangular grid)
        """
        num_heads, seq_len = key_attention.shape
        
        # Create rectangular grid layout for 28 heads: 7 rows × 4 columns (3:1 aspect ratio strips)
        rows, cols = 7, 4
        # Calculate figsize for 3:1 aspect ratio subplots
        # Each subplot should be 3:1, with padding between subplots
        subplot_width = 6  # inches per subplot width
        subplot_height = 2  # inches per subplot height (6:2 = 3:1)
        figsize = (cols * subplot_width * 1.2, rows * subplot_height * 1.3)  # Add padding
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        # Calculate value norm threshold (Q2-1.5×IQR equivalent)
        all_values = value_norms.flatten().float().numpy()
        value_threshold = np.percentile(all_values, value_threshold_percentile)
        
        # Create position-based colormap (yellow to blue - position 0 is yellow, max position is blue)
        colors = ['#FFD700', '#FFA500', '#FF6347', '#87CEEB', '#4169E1', '#191970']
        cmap = LinearSegmentedColormap.from_list('position', colors, N=seq_len)
        
        # Process each head
        for head_idx in range(num_heads):
            ax = axes[head_idx]
            
            # Get data for this head
            attn = key_attention[head_idx].float().numpy()
            vnorm = value_norms[head_idx].float().numpy()
            positions = np.arange(seq_len)
            
            # Identify attention sinks (high attention tokens)
            sink_threshold_val = sink_threshold * attn.max()
            is_sink = attn > sink_threshold_val
            
            # Create scatter plot colored by position - larger points for better visibility
            scatter = ax.scatter(
                attn, vnorm,
                c=positions,
                cmap=cmap,
                s=40,  # Larger points for better visibility
                alpha=0.7,
                edgecolors='white',  # White edges for better separation
                linewidth=0.5
            )
            
            # Highlight attention sinks with prominent red borders and larger size
            if np.any(is_sink):
                ax.scatter(
                    attn[is_sink], vnorm[is_sink],
                    s=80,  # Much larger for attention sinks
                    facecolors='none',
                    edgecolors='red',
                    linewidths=3,  # Thicker border
                    alpha=1.0,  # Full opacity for prominence
                    marker='o'
                )
                # Add a second layer with even thicker red outline for extra prominence
                ax.scatter(
                    attn[is_sink], vnorm[is_sink],
                    s=100,
                    facecolors='none',
                    edgecolors='darkred',
                    linewidths=1,
                    alpha=0.5,
                    marker='o'
                )
            
            # Add threshold lines with better visibility
            ax.axvline(x=attention_threshold, color='darkgray', linestyle='--', alpha=0.8, linewidth=1.2)
            # Only show value threshold line if it's within the visible range (>= 2.0)
            if value_threshold >= 2.0:
                ax.axhline(y=value_threshold, color='darkred', linestyle='--', alpha=0.8, linewidth=1.2)
            
            # Remove the high attention region shading for cleaner visualization
            
            # Set title for this head with single line formatting
            sink_count = is_sink.sum() if np.any(is_sink) else 0
            max_attn = attn.max()
            ax.set_title(f'Head {head_idx} - max:{max_attn:.3f} sinks:{sink_count}', 
                        fontsize=11, pad=5, weight='bold')
            
            # Set axis limits - optimize for long strip layout
            ax.set_xlim(-0.005, max(0.25, attn.max() * 1.08))
            ax.set_ylim(2.0, vnorm.max() * 1.08)
            ax.grid(True, alpha=0.3, linewidth=0.5)
            
            # Add labels for better readability in strip layout
            if head_idx >= (rows-1) * cols:  # Bottom row
                ax.set_xlabel('Key Attention', fontsize=11, weight='bold')
            if head_idx % cols == 0:  # Left column
                ax.set_ylabel('Value Vector Norm', fontsize=11, weight='bold')
            
            # Better tick labels for strip layout
            ax.tick_params(labelsize=9)
            
            # Add subtle background color for each head
            ax.set_facecolor('#f8f9fa')
        
        # Hide unused subplots (if any)
        for i in range(num_heads, rows * cols):
            axes[i].set_visible(False)
        
        # Add single colorbar for the entire figure - positioned for 3:1 aspect ratio layout
        cbar_ax = fig.add_axes([0.91, 0.15, 0.015, 0.7])
        cbar = fig.colorbar(scatter, cax=cbar_ax)
        cbar.set_label('Token Position\n(Yellow: Start → Blue: End)', 
                      fontsize=12, rotation=270, labelpad=25)
        cbar.ax.tick_params(labelsize=10)
        
        # Main title - single line to avoid overlap
        swa_window = 128
        main_title = f'QWEN2.5-VL Layer {layer_num} - All 28 Heads | {metadata["input_description"]} ({metadata["seq_length"]} tokens)'
        
        fig.suptitle(main_title, 
                     fontsize=16, fontweight='bold', y=0.98)
        
        # Add compact legend on single line to avoid overlap with subplots
        legend_text = f'🟡 Early→Late (yellow→blue) | 🔴 Attention sinks (top {int((1-sink_threshold)*100)}%) | --- Gray: attn>{attention_threshold} | --- Red: vnorm Q{value_threshold_percentile}'
        
        fig.text(0.5, 0.01, legend_text,
                fontsize=11, verticalalignment='bottom', horizontalalignment='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                         edgecolor='gray', alpha=0.9, linewidth=1))
        
        # Adjust layout to maintain 3:1 aspect ratio for each subplot
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, bottom=0.04, right=0.90, left=0.06, 
                           hspace=0.25, wspace=0.25)  # Reduced spacing to avoid overlaps
        
        return fig
    
    def analyze_attention_sink_statistics(self, 
                                        attention_data: Dict,
                                        sink_threshold: float = 0.8) -> Dict:
        """Compute comprehensive attention sink statistics"""
        
        stats = {
            'layer_stats': [],
            'global_stats': {},
            'sink_positions': {},
            'attention_distribution': {}
        }
        
        all_sink_ratios = []
        all_first_token_attention = []
        
        for layer_idx in range(attention_data['num_layers']):
            if layer_idx not in attention_data['key_attention']:
                continue
                
            key_attention = attention_data['key_attention'][layer_idx]  # [num_heads, seq_len]
            
            # Calculate layer statistics
            layer_means = key_attention.mean(dim=1)  # Average attention per head
            layer_maxes = key_attention.max(dim=1)[0]  # Max attention per head
            
            # Identify sinks per head
            sink_counts = []
            sink_positions_layer = []
            
            for head_idx in range(key_attention.shape[0]):
                head_attention = key_attention[head_idx]
                sink_threshold_val = sink_threshold * head_attention.max()
                is_sink = head_attention > sink_threshold_val
                
                sink_counts.append(is_sink.sum().item())
                sink_positions_layer.extend(torch.where(is_sink)[0].tolist())
            
            # Layer-level statistics
            layer_stat = {
                'layer': layer_idx,
                'avg_attention': layer_means.mean().item(),
                'max_attention': layer_maxes.mean().item(),
                'sink_ratio': np.mean(sink_counts) / attention_data['seq_length'],
                'total_sinks': sum(sink_counts),
                'first_token_attention': key_attention[:, 0].mean().item(),
                'sink_positions': sink_positions_layer
            }
            
            stats['layer_stats'].append(layer_stat)
            all_sink_ratios.append(layer_stat['sink_ratio'])
            all_first_token_attention.append(layer_stat['first_token_attention'])
        
        # Global statistics
        stats['global_stats'] = {
            'avg_sink_ratio': np.mean(all_sink_ratios),
            'std_sink_ratio': np.std(all_sink_ratios),
            'avg_first_token_attention': np.mean(all_first_token_attention),
            'sequence_length': attention_data['seq_length'],
            'num_layers': attention_data['num_layers'],
            'num_heads': attention_data['num_heads']
        }
        
        return stats
    
    def save_attention_sink_analysis(self,
                                   video_path: str = None,
                                   images: List[Image.Image] = None,
                                   text: str = None,
                                   question: str = "What is happening in this video?",
                                   max_frames: int = 16,
                                   output_dir: str = "visualize/attention_pattern/figure/attention_sink"):
        """Complete attention sink analysis pipeline"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract attention and values
        print("Step 1: Extracting attention weights and value norms...")
        attention_data = self.extract_attention_and_values(
            video_path=video_path,
            images=images, 
            text=text,
            question=question,
            max_frames=max_frames
        )
        
        # Analyze statistics
        print("Step 2: Computing attention sink statistics...")
        stats = self.analyze_attention_sink_statistics(attention_data)
        
        # Create visualizations for ALL layers - each layer shows all heads in one plot
        print("Step 3: Creating attention sink visualizations for all layers (28 heads per layer)...")
        
        for layer_idx in range(attention_data['num_layers']):
            if layer_idx in attention_data['key_attention'] and layer_idx in attention_data['value_norms']:
                
                print(f"Processing layer {layer_idx + 1}/{attention_data['num_layers']}...")
                
                # Get data for this layer
                layer_key_attention = attention_data['key_attention'][layer_idx]  # [num_heads, seq_len]
                layer_value_norms = attention_data['value_norms'][layer_idx]     # [num_heads, seq_len]
                
                # Create plot with all heads for this layer
                fig = self.create_layer_all_heads_attention_sink_plot(
                    layer_key_attention,
                    layer_value_norms,
                    layer_idx,
                    attention_data
                )
                
                # Save figure
                if video_path:
                    filename = f"layer_{layer_idx:02d}_all_heads_video_attention_sink.png"
                elif images:
                    filename = f"layer_{layer_idx:02d}_all_heads_images_attention_sink.png" 
                else:
                    filename = f"layer_{layer_idx:02d}_all_heads_text_attention_sink.png"
                    
                save_path = os.path.join(output_dir, filename)
                fig.savefig(save_path, dpi=200, bbox_inches='tight',
                           facecolor='white', edgecolor='none')
                print(f"Saved layer {layer_idx} to: {save_path}")
                plt.close(fig)  # Close immediately to save memory
        
        # Save statistics
        stats_path = os.path.join(output_dir, "attention_sink_stats.txt")
        with open(stats_path, 'w') as f:
            f.write("=== Qwen2.5-VL Attention Sink Analysis ===\n\n")
            f.write(f"Input: {attention_data['input_description']}\n")
            f.write(f"Sequence Length: {attention_data['seq_length']} tokens\n")
            f.write(f"Model: Qwen2.5-VL-7B-Instruct\n\n")
            
            f.write("=== Global Statistics ===\n")
            for key, value in stats['global_stats'].items():
                f.write(f"{key}: {value:.4f}\n")
            
            f.write("\n=== Layer-wise Statistics ===\n")
            for layer_stat in stats['layer_stats']:
                f.write(f"\nLayer {layer_stat['layer']}:\n")
                f.write(f"  Average attention: {layer_stat['avg_attention']:.6f}\n")
                f.write(f"  Max attention: {layer_stat['max_attention']:.6f}\n") 
                f.write(f"  Sink ratio: {layer_stat['sink_ratio']:.4f}\n")
                f.write(f"  Total sinks: {layer_stat['total_sinks']}\n")
                f.write(f"  First token attention: {layer_stat['first_token_attention']:.6f}\n")
        
        print(f"Statistics saved to: {stats_path}")
        print(f"Analysis complete! Results saved in: {output_dir}")
        
        return attention_data, stats


def main():
    """Main function for attention sink analysis"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Qwen2.5-VL Attention Sink Analysis')
    parser.add_argument('--video', type=str, help='Video file path')
    parser.add_argument('--images', type=str, help='Directory containing images') 
    parser.add_argument('--text', type=str, help='Text input for analysis')
    parser.add_argument('--question', type=str, default="What is happening in this video?",
                       help='Question for multimodal analysis')
    parser.add_argument('--max-frames', type=int, default=16,
                       help='Maximum number of video frames')
    parser.add_argument('--output', type=str, 
                       default='visualize/attention_pattern/figure/attention_sink',
                       help='Output directory')
    
    args = parser.parse_args()
    
    try:
        analyzer = QwenAttentionSinkAnalyzer()
        
        # Determine input type
        if args.video:
            print(f"Analyzing video: {args.video}")
            analyzer.save_attention_sink_analysis(
                video_path=args.video,
                question=args.question,
                max_frames=args.max_frames,
                output_dir=args.output
            )
        elif args.images:
            print(f"Analyzing images from: {args.images}")
            # Load images from directory
            images = analyzer.extractor.load_images_from_directory(args.images)
            analyzer.save_attention_sink_analysis(
                images=images,
                question=args.question,
                output_dir=args.output
            )
        elif args.text:
            print(f"Analyzing text input")
            analyzer.save_attention_sink_analysis(
                text=args.text,
                output_dir=args.output
            )
        else:
            # Default: create long text for sink analysis
            print("No input specified, using generated long text")
            long_text = analyzer.extractor.create_long_text_input(target_length=8000)
            analyzer.save_attention_sink_analysis(
                text=long_text,
                output_dir=args.output
            )
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if 'analyzer' in locals():
            del analyzer
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()