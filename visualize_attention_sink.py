import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import List, Tuple, Optional
import torch
from matplotlib.colors import LinearSegmentedColormap


def visualize_attention_sink_analysis(
    attention_scores: torch.Tensor,  # [num_layers, num_heads, seq_len, seq_len]
    value_norms: torch.Tensor,       # [num_layers, num_heads, seq_len, hidden_dim]
    layer_indices: Optional[List[int]] = None,
    head_indices: Optional[List[int]] = None,
    sink_threshold: float = 0.8,
    figsize: Tuple[int, int] = (15, 10)
):
    """
    Visualize layer-by-layer analysis of value norm vs attention scores with attention sink highlighting.
    
    Args:
        attention_scores: Attention weights tensor
        value_norms: Value vector norms tensor
        layer_indices: Which layers to analyze (default: all)
        head_indices: Which heads to analyze (default: first head of each layer)
        sink_threshold: Threshold for identifying attention sinks
        figsize: Figure size
    """
    num_layers, num_heads, seq_len, _ = attention_scores.shape
    
    # Default to all layers if not specified
    if layer_indices is None:
        layer_indices = list(range(num_layers))
    
    # Default to first head if not specified
    if head_indices is None:
        head_indices = [0] * len(layer_indices)
    
    # Calculate value norms (L2 norm across hidden dimension)
    if value_norms.dim() == 4:
        value_norms = torch.norm(value_norms, dim=-1)  # [num_layers, num_heads, seq_len]
    
    # Setup subplot grid
    n_plots = len(layer_indices)
    n_cols = min(4, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_plots == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes
    else:
        axes = axes.flatten()
    
    for i, (layer_idx, head_idx) in enumerate(zip(layer_indices, head_indices)):
        ax = axes[i] if n_plots > 1 else axes[0]
        
        # Extract attention scores for this layer/head (average across target positions)
        layer_attention = attention_scores[layer_idx, head_idx].mean(dim=0)  # [seq_len]
        layer_value_norms = value_norms[layer_idx, head_idx]  # [seq_len]
        
        # Convert to numpy for plotting
        attn_np = layer_attention.cpu().numpy()
        value_np = layer_value_norms.cpu().numpy()
        
        # Identify attention sinks (high attention, typically early tokens)
        is_sink = attn_np > sink_threshold * attn_np.max()
        
        # Create scatter plot
        scatter = ax.scatter(
            value_np[~is_sink], 
            attn_np[~is_sink], 
            alpha=0.6, 
            c='blue', 
            s=30,
            label='Regular tokens'
        )
        
        # Highlight attention sinks
        if np.any(is_sink):
            ax.scatter(
                value_np[is_sink], 
                attn_np[is_sink], 
                alpha=0.8, 
                c='red', 
                s=80,
                marker='^',
                label='Attention sinks',
                edgecolors='black',
                linewidth=1
            )
        
        # Add quadrant highlighting for attention sinks
        if np.any(is_sink):
            # Define attention sink quadrant (high attention, variable value norm)
            sink_attn_threshold = sink_threshold * attn_np.max()
            ax.axhline(y=sink_attn_threshold, color='red', linestyle='--', alpha=0.5)
            ax.fill_between(
                [value_np.min(), value_np.max()], 
                sink_attn_threshold, 
                attn_np.max() * 1.1,
                alpha=0.1, 
                color='red',
                label='Attention sink region'
            )
        
        # Formatting
        ax.set_xlabel('Value Norm')
        ax.set_ylabel('Attention Score')
        ax.set_title(f'Layer {layer_idx}, Head {head_idx}')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add token position annotations for sinks
        if np.any(is_sink):
            sink_positions = np.where(is_sink)[0]
            for pos in sink_positions[:3]:  # Annotate first 3 sinks
                ax.annotate(
                    f'Pos {pos}', 
                    (value_np[pos], attn_np[pos]),
                    xytext=(5, 5), 
                    textcoords='offset points',
                    fontsize=8,
                    alpha=0.8
                )
    
    # Hide unused subplots
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.suptitle('Value Norm vs Attention Score Analysis\n(Attention Sinks Highlighted)', 
                 fontsize=14, y=1.02)
    return fig


def plot_attention_sink_heatmap(
    attention_scores: torch.Tensor,
    layer_indices: Optional[List[int]] = None,
    sink_positions: int = 5,
    figsize: Tuple[int, int] = (12, 8)
):
    """
    Create heatmap showing attention sink patterns across layers.
    
    Args:
        attention_scores: Attention weights [num_layers, num_heads, seq_len, seq_len]
        layer_indices: Which layers to show (default: all)
        sink_positions: Number of initial positions to highlight as potential sinks
        figsize: Figure size
    """
    num_layers, num_heads, seq_len, _ = attention_scores.shape
    
    if layer_indices is None:
        layer_indices = list(range(num_layers))
    
    # Calculate average attention to first N positions across all target positions
    sink_attention = attention_scores[:, :, :, :sink_positions].mean(dim=2)  # [layers, heads, sink_pos]
    
    # Create heatmap for each head
    fig, axes = plt.subplots(1, min(4, num_heads), figsize=figsize, sharey=True)
    if num_heads == 1:
        axes = [axes]
    
    for head_idx in range(min(4, num_heads)):
        ax = axes[head_idx] if num_heads > 1 else axes[0]
        
        # Prepare data for heatmap
        heatmap_data = sink_attention[layer_indices, head_idx, :].cpu().numpy()
        
        # Create heatmap
        sns.heatmap(
            heatmap_data,
            ax=ax,
            cmap='Reds',
            yticklabels=[f'Layer {i}' for i in layer_indices],
            xticklabels=[f'Pos {i}' for i in range(sink_positions)],
            annot=True,
            fmt='.3f',
            cbar=head_idx == 0
        )
        
        ax.set_title(f'Head {head_idx}')
        ax.set_xlabel('Token Position')
        if head_idx == 0:
            ax.set_ylabel('Layer')
    
    plt.suptitle('Attention Sink Patterns Across Layers', fontsize=14)
    plt.tight_layout()
    return fig


def analyze_attention_statistics(
    attention_scores: torch.Tensor,
    value_norms: torch.Tensor,
    sink_threshold: float = 0.8
):
    """
    Compute statistics about attention sinks across layers.
    
    Args:
        attention_scores: Attention weights tensor
        value_norms: Value norms tensor
        sink_threshold: Threshold for identifying sinks
    
    Returns:
        Dictionary with statistics
    """
    num_layers, num_heads, seq_len, _ = attention_scores.shape
    
    # Calculate value norms if needed
    if value_norms.dim() == 4:
        value_norms = torch.norm(value_norms, dim=-1)
    
    stats = {
        'sink_ratio_per_layer': [],
        'avg_sink_attention': [],
        'avg_sink_value_norm': [],
        'first_token_attention': []
    }
    
    for layer in range(num_layers):
        layer_attention = attention_scores[layer].mean(dim=(0, 1))  # Average over heads and targets
        layer_values = value_norms[layer].mean(dim=0)  # Average over heads
        
        # Identify sinks
        sink_threshold_val = sink_threshold * layer_attention.max()
        is_sink = layer_attention > sink_threshold_val
        
        # Calculate statistics
        stats['sink_ratio_per_layer'].append(is_sink.float().mean().item())
        stats['avg_sink_attention'].append(layer_attention[is_sink].mean().item() if is_sink.any() else 0)
        stats['avg_sink_value_norm'].append(layer_values[is_sink].mean().item() if is_sink.any() else 0)
        stats['first_token_attention'].append(layer_attention[0].item())
    
    return stats


def create_transformer_attention_plot(
    key_attention: torch.Tensor,      # [num_heads, seq_len] - attention scores for each token
    value_norms: torch.Tensor,        # [num_heads, seq_len] - value vector norms
    layer_num: int,
    swa_window: int = 128,
    attention_threshold: float = 0.1,
    value_threshold_percentile: float = 25,
    figsize: Tuple[int, int] = (16, 10)
):
    """
    Create transformer attention visualization matching the reference style.
    
    Args:
        key_attention: Key attention scores [num_heads, seq_len]
        value_norms: Value vector norms [num_heads, seq_len] 
        layer_num: Layer number for title
        swa_window: Sliding window average parameter
        attention_threshold: Threshold for attention > 0.1 line
        value_threshold_percentile: Percentile for value norm threshold
        figsize: Figure size
    """
    num_heads, seq_len = key_attention.shape
    
    # Calculate value norm threshold (Q2-1.5×IQR equivalent)
    value_threshold = np.percentile(value_norms.cpu().numpy(), value_threshold_percentile)
    
    # Create 2x2 subplot grid for first 4 heads
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    # Create position-based colormap (yellow to blue)
    colors = ['#FFD700', '#FFA500', '#87CEEB', '#4169E1', '#000080']
    n_bins = seq_len
    cmap = LinearSegmentedColormap.from_list('position', colors, N=n_bins)
    
    for head_idx in range(min(4, num_heads)):
        ax = axes[head_idx]
        
        # Get data for this head
        attn = key_attention[head_idx].cpu().numpy()
        vnorm = value_norms[head_idx].cpu().numpy()
        positions = np.arange(seq_len)
        
        # Create scatter plot colored by position
        scatter = ax.scatter(
            attn, vnorm, 
            c=positions, 
            cmap=cmap,
            s=20,
            alpha=0.7,
            edgecolors='none'
        )
        
        # Add threshold lines
        # Attention > 0.1 (vertical dashed line)
        ax.axvline(x=attention_threshold, color='gray', linestyle='--', alpha=0.7, linewidth=1)
        
        # Value norm threshold (horizontal dashed line) 
        ax.axhline(y=value_threshold, color='red', linestyle='--', alpha=0.7, linewidth=1)
        
        # Set axis labels and title
        if head_idx >= 2:  # Bottom row
            ax.set_xlabel('Key Attention', fontsize=12)
        if head_idx % 2 == 0:  # Left column
            ax.set_ylabel('Value Vector Norm', fontsize=12)
            
        ax.set_title(f'Head {head_idx}', fontsize=14, fontweight='bold')
        
        # Add legend text
        legend_text = f'Attention > {attention_threshold}\nVnorm < Q2-1.5×IQR'
        ax.text(0.95, 0.95, legend_text, 
                transform=ax.transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=10)
        
        # Set axis limits with some padding
        ax.set_xlim(-0.02, max(0.5, attn.max() * 1.1))
        ax.set_ylim(-1, vnorm.max() * 1.1)
        
        # Add grid
        ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = fig.colorbar(scatter, ax=axes, shrink=0.8, aspect=20)
    cbar.set_label('Position', fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    
    # Main title
    fig.suptitle(f'TRANSFORMER Layer {layer_num} - Value Norm vs Key Attention (SWA: {swa_window})', 
                 fontsize=16, fontweight='bold', y=0.95)
    
    plt.tight_layout()
    return fig


def generate_realistic_attention_data(
    num_layers: int = 24,
    num_heads: int = 16, 
    seq_len: int = 8064,
    sink_strength: float = 0.3
):
    """
    Generate realistic attention data with attention sink patterns.
    
    Args:
        num_layers: Number of transformer layers
        num_heads: Number of attention heads per layer
        seq_len: Sequence length
        sink_strength: Strength of attention sink pattern
    
    Returns:
        Tuple of (key_attention, value_norms) tensors
    """
    # Initialize tensors
    key_attention = torch.zeros(num_layers, num_heads, seq_len)
    value_norms = torch.zeros(num_layers, num_heads, seq_len)
    
    for layer in range(num_layers):
        for head in range(num_heads):
            # Base attention distribution (mostly low values)
            base_attention = torch.exponential(torch.ones(seq_len)) * 0.01
            
            # Add attention sink pattern (high attention to early tokens)
            sink_positions = torch.arange(min(10, seq_len), dtype=torch.float)
            sink_decay = torch.exp(-sink_positions * 0.5)
            base_attention[:len(sink_decay)] += sink_decay * sink_strength
            
            # Some random high attention tokens
            random_high = torch.rand(seq_len) > 0.98
            base_attention[random_high] += torch.rand(random_high.sum()) * 0.2
            
            key_attention[layer, head] = base_attention
            
            # Value norms - correlated with position and attention
            position_effect = torch.exp(-torch.arange(seq_len, dtype=torch.float) * 0.001)
            noise = torch.randn(seq_len) * 2
            value_norms[layer, head] = position_effect * 10 + noise + base_attention * 5
            
            # Ensure positive value norms
            value_norms[layer, head] = torch.clamp(value_norms[layer, head], min=0.1)
    
    return key_attention, value_norms


# Example usage
if __name__ == "__main__":
    # Generate realistic data
    np.random.seed(42)
    torch.manual_seed(42)
    
    key_attention, value_norms = generate_realistic_attention_data(
        num_layers=24,
        num_heads=16,
        seq_len=8064
    )
    
    # Create visualization for layer 23 (matching the reference)
    fig = create_transformer_attention_plot(
        key_attention[23],  # Layer 23
        value_norms[23],    # Layer 23
        layer_num=23,
        swa_window=128
    )
    plt.show()
    
    # Save the plot
    fig.savefig('transformer_attention_analysis.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'transformer_attention_analysis.png'")