import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoTokenizer
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import from local lmms_eval
from lmms_eval.models.qwen25_vl.modeling_qwen2_5_vl import DonerightForConditionalGeneration
from lmms_eval.models.qwen25_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor

import cv2
import warnings
import gc
from typing import List, Union, Tuple, Dict, Any
from PIL import Image
warnings.filterwarnings("ignore")

# UCSD Color Scheme
UCSD_COLORS = {
    'navy': '#182B49',
    'blue': '#00629B', 
    'yellow': '#FFCD00',
    'gold': '#C69214',
    'turquoise': '#00C6D7',
    'magenta': '#D462AD',
    'sand': '#F5F0E6',
    'citron': '#F3E500',
    'orange': '#FC8900',
    'green': '#6E963B'
}

# Create different colormaps for NSA components
def create_nsa_colormaps():
    """Create different colormaps for NSA attention components"""
    colormaps = {
        'compression': LinearSegmentedColormap.from_list(
            'compression', [UCSD_COLORS['navy'], UCSD_COLORS['blue'], 
                           UCSD_COLORS['yellow'], UCSD_COLORS['gold']], N=256),
        'selection': LinearSegmentedColormap.from_list(
            'selection', [UCSD_COLORS['navy'], UCSD_COLORS['turquoise'], 
                         UCSD_COLORS['citron'], UCSD_COLORS['orange']], N=256),
        'sliding_window': LinearSegmentedColormap.from_list(
            'sliding_window', [UCSD_COLORS['navy'], UCSD_COLORS['magenta'], 
                              UCSD_COLORS['yellow'], UCSD_COLORS['gold']], N=256),
        'final': LinearSegmentedColormap.from_list(
            'final', [UCSD_COLORS['navy'], UCSD_COLORS['green'], 
                     UCSD_COLORS['orange'], UCSD_COLORS['gold']], N=256)
    }
    return colormaps

# Global colormaps
NSA_CMAPS = create_nsa_colormaps()

class DonerightAttentionExtractor:
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct", max_pixels=50176):
        """Initialize the Doneright model and processor"""
        print(f"Loading {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load model with attention output enabled
        self.model = DonerightForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if torch.cuda.device_count() > 1 else self.device,
            output_attentions=True,
            trust_remote_code=True
        )
        
        # Set max_pixels parameter
        self.processor = Qwen2_5_VLProcessor.from_pretrained(model_name, max_pixels=max_pixels)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        print(f"Model loaded successfully!")
        
        # Access layers through the language model component
        self.num_layers = len(self.model.model.language_model.layers)
        self.num_heads = self.model.model.language_model.layers[0].self_attn.num_heads
        print(f"Model has {self.num_layers} layers")
        print(f"Each layer has {self.num_heads} attention heads")
    
    def load_video_frames(self, video_path: str, max_frames: int = 16, sampling_method: str = "uniform") -> List[Image.Image]:
        """Load frames from video file using OpenCV with different sampling methods"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
            
        print(f"Loading video from: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s duration")
        
        frames = []
        
        if sampling_method == "uniform":
            print(f"Sampling {min(max_frames, total_frames)} frames using uniform method")
            # Uniform sampling across the video
            if max_frames >= total_frames:
                frame_indices = list(range(total_frames))
            else:
                frame_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
                
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Convert to PIL Image
                    pil_image = Image.fromarray(frame_rgb)
                    frames.append(pil_image)
        
        cap.release()
        
        if not frames:
            raise ValueError("No frames could be extracted from the video")
            
        print(f"Successfully loaded {len(frames)} frames")
        return frames
    
    def _apply_causal_mask(self, standard_attentions):
        """Apply causal mask to standard attention matrices"""
        causal_attentions = []
        for layer_attention in standard_attentions:
            causal_layer = layer_attention.clone()
            B, H, N, _ = causal_layer.shape
            
            # Create causal mask (lower triangular)
            causal_mask = torch.tril(torch.ones((N, N), device=causal_layer.device, dtype=torch.bool))
            
            # Apply causal mask to all heads
            for b in range(B):
                for h in range(H):
                    causal_layer[b, h] = torch.where(causal_mask, causal_layer[b, h], torch.zeros_like(causal_layer[b, h]))
                    
            causal_attentions.append(causal_layer)
        return causal_attentions
    
    def _simulate_sparse_attention(self, standard_attentions):
        """Simulate sparse attention pattern for selection branch"""
        sparse_attentions = []
        for layer_attention in standard_attentions:
            # Create sparse version by keeping only top-k values
            sparse_layer = layer_attention.clone()
            B, H, N, _ = sparse_layer.shape
            
            # Apply causal mask first (lower triangular)
            causal_mask = torch.tril(torch.ones((N, N), device=sparse_layer.device, dtype=torch.bool))
            
            # For each head, keep only top 10% of attention weights in lower triangle
            for b in range(B):
                for h in range(H):
                    attn = sparse_layer[b, h]
                    
                    # Apply causal mask
                    attn = torch.where(causal_mask, attn, torch.zeros_like(attn))
                    
                    # Get top-k threshold (10% of causal values only)
                    causal_values = attn[causal_mask]
                    if len(causal_values) > 0:
                        k = max(1, int(0.1 * len(causal_values)))
                        topk_vals, _ = torch.topk(causal_values, k)
                        threshold = topk_vals[-1]
                        
                        # Zero out values below threshold
                        sparse_layer[b, h] = torch.where(attn >= threshold, attn, torch.zeros_like(attn))
                    else:
                        sparse_layer[b, h] = torch.zeros_like(attn)
                    
            sparse_attentions.append(sparse_layer)
        return sparse_attentions
    
    def _simulate_local_attention(self, standard_attentions):
        """Simulate local attention pattern for sliding window branch"""
        local_attentions = []
        window_size = 64  # Simulate window size
        
        for layer_attention in standard_attentions:
            # Create local version by applying sliding window mask
            local_layer = layer_attention.clone()
            B, H, N, _ = local_layer.shape
            
            # Create causal sliding window mask (lower triangular + window constraint)
            mask = torch.zeros((N, N), device=local_layer.device, dtype=torch.bool)
            for i in range(N):
                start = max(0, i - window_size + 1)
                end = i + 1  # Causal: only look at current and previous tokens
                mask[i, start:end] = True
            
            # Apply mask to attention
            for b in range(B):
                for h in range(H):
                    local_layer[b, h] = torch.where(mask, local_layer[b, h], torch.zeros_like(local_layer[b, h]))
                    
            local_attentions.append(local_layer)
        return local_attentions
    
    def extract_nsa_attention_maps(self, video_path: str = None, images: List[Image.Image] = None, 
                                 question: str = "What is happening in this video?", max_frames: int = 16, 
                                 all_layers: bool = False) -> Tuple[Dict[str, List[dict]], int]:
        """Extract attention maps from NSA components: o_cmp, o_slc, o_swd"""
        if video_path is not None:
            images = self.load_video_frames(video_path, max_frames=max_frames)
        elif images is None:
            raise ValueError("Either video_path or images must be provided")
        
        # Prepare multi-modal input for Doneright
        print(f"Processing {len(images)} frames with question: '{question}'")
        
        # For transformers compatibility - process multiple images as individual images
        content = []
        if len(images) > 1:
            # Multiple images - add each separately
            for img in images:
                content.append({
                    "type": "image",
                    "image": img
                })
            content.append({
                "type": "text",
                "text": f"These are {len(images)} frames from a video. {question}"
            })
        else:
            # Single image
            content = [
                {
                    "type": "image",
                    "image": images[0]
                },
                {
                    "type": "text", 
                    "text": question
                }
            ]
        
        messages = [
            {
                "role": "user",
                "content": content
            }
        ]
        
        # Use the Doneright processing pipeline
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # Process the input
        inputs = self.processor(
            text=[text],
            images=images,
            padding=True,
            return_tensors="pt"
        )
        
        # Move to device
        for key in inputs:
            if isinstance(inputs[key], torch.Tensor):
                inputs[key] = inputs[key].to(self.device)
        
        actual_length = inputs['input_ids'].shape[1]
        print(f"Total sequence length: {actual_length} tokens")
        
        print("Running forward pass to extract NSA attention components...")
        
        # Store intermediate NSA components using hooks
        nsa_components = {'compression': [], 'selection': [], 'sliding_window': [], 'final': []}
        hooks = []
        
        def create_hook(component_name):
            def hook_fn(module, input, output):
                # Store the attention weights from each component
                if hasattr(output, 'attentions') and output.attentions is not None:
                    nsa_components[component_name].extend(output.attentions)
                elif isinstance(output, tuple) and len(output) > 1:
                    # Try to extract attention from tuple output
                    for item in output:
                        if hasattr(item, 'shape') and len(item.shape) == 4:  # [B, H, N, N]
                            nsa_components[component_name].append(item)
                            break
            return hook_fn
        
        # Register hooks on NSA components (this would need to match actual model architecture)
        # For now, we'll use the standard attention as a proxy
        with torch.no_grad():
            # Try to get real NSA components if model supports it
            try:
                # Forward pass with NSA components extraction
                outputs = self.model(**inputs, output_attentions=True, return_nsa_components=True)
                
                # Check if we got real NSA components
                nsa_components = getattr(outputs, 'nsa_components', None)
                if nsa_components is not None:
                    print("Successfully extracted real NSA components!")
                else:
                    raise AttributeError("NSA components not found")
                    
            except (AttributeError, TypeError) as e:
                print(f"Could not extract real NSA components: {e}")
                print("Falling back to simulated NSA components for demonstration.")
                
                # Fallback: Forward pass with standard attention
                outputs = self.model(**inputs, output_attentions=True)
                standard_attentions = outputs.attentions
                
                # Create simulated data with different patterns - all should be causal
                nsa_components = {
                    'compression': self._apply_causal_mask(standard_attentions),  # Global, compressed attention (causal)
                    'selection': self._simulate_sparse_attention(standard_attentions),  # Sparse, selected attention  
                    'sliding_window': self._simulate_local_attention(standard_attentions),  # Local, window attention
                    'final': self._apply_causal_mask(standard_attentions)  # Final combined attention (causal)
                }
            
            # Clear outputs to save memory
            del outputs
            torch.cuda.empty_cache()
        
        # Extract attention maps from NSA components
        component_attention_maps = {
            'compression': [],    # o_cmp
            'selection': [],      # o_slc
            'sliding_window': [], # o_swd
            'final': []          # final output
        }
        
        if all_layers:
            # Extract ALL layers - all components from all layers
            print("Extracting ALL layers mode for NSA components...")
            
            for component_name, component_data in nsa_components.items():
                if component_data is not None and component_name in component_attention_maps:
                    for layer_idx in range(len(component_data)):
                        layer_attention = component_data[layer_idx][0]  # First batch item
                        num_heads = layer_attention.shape[0]
                        
                        # Extract ALL heads from this layer for this component
                        for head_idx in range(num_heads):
                            head_attention = layer_attention[head_idx].float().cpu().numpy()
                            
                            component_attention_maps[component_name].append({
                                'attention': head_attention,
                                'layer': layer_idx + 1,
                                'head': head_idx + 1,
                                'component': component_name,
                                'original_layer_idx': layer_idx,
                                'original_head_idx': head_idx,
                                'num_frames': len(images),
                                'question': question,
                                'input_type': 'video' if len(images) > 1 else 'image'
                            })
            
        else:
            # Single layer mode (for compatibility) - extract middle layer
            layer_idx = len(nsa_components['compression']) // 2
            print(f"Extracting NSA components from layer {layer_idx}")
            
            # Extract attention patterns from each NSA component
            for component_name, component_data in nsa_components.items():
                if component_data is not None and len(component_data) > layer_idx:
                    if component_name in component_attention_maps:
                        layer_attention = component_data[layer_idx][0]  # First batch item
                        num_heads = layer_attention.shape[0]
                        print(f"Layer {layer_idx} {component_name} component has {num_heads} attention heads")
                        
                        for head_idx in range(num_heads):
                            head_attention = layer_attention[head_idx].float().cpu().numpy()
                            
                            component_attention_maps[component_name].append({
                                'attention': head_attention,
                                'layer': layer_idx + 1,
                                'head': head_idx + 1,
                                'component': component_name,
                                'original_layer_idx': layer_idx,
                                'original_head_idx': head_idx,
                                'num_frames': len(images),
                                'question': question,
                                'input_type': 'video' if len(images) > 1 else 'image'
                            })
        
        # Clean up
        del nsa_components
        torch.cuda.empty_cache()
        
        return component_attention_maps, actual_length
    
    def save_nsa_layers_separately(self, component_attention_maps: Dict[str, List[dict]], seq_length: int, 
                                 question: str, max_frames: int, output_dir: str = None) -> None:
        """Save each NSA component for each layer separately"""
        available_components = [comp for comp, maps in component_attention_maps.items() if maps]
        
        if not available_components:
            print("No attention data available for any NSA component")
            return
        
        print(f"Saving NSA components for all layers: {available_components}")
        
        # Create output directory
        if output_dir is None:
            output_dir = 'visualize/attention_pattern/attention_map/nsa'
        os.makedirs(output_dir, exist_ok=True)
        
        # Group attention maps by component and layer
        for component_name in available_components:
            attention_maps = component_attention_maps[component_name]
            
            if not attention_maps:
                continue
                
            # Group by layer
            layers_data = {}
            for att_map in attention_maps:
                layer_num = att_map['layer']
                if layer_num not in layers_data:
                    layers_data[layer_num] = []
                layers_data[layer_num].append(att_map)
            
            print(f"Saving {component_name} component for {len(layers_data)} layers...")
            
            # Component display names
            component_display_names = {
                'compression': 'Compression (o_cmp)',
                'selection': 'Selection (o_slc)', 
                'sliding_window': 'Sliding Window (o_swd)',
                'final': 'Final Output'
            }
            display_name = component_display_names.get(component_name, component_name.capitalize())
            
            # Create figure for each layer of this component
            for layer_num, layer_attention_maps in layers_data.items():
                num_heads = len(layer_attention_maps)
                
                # Create 4x7 grid for this layer
                rows = 4
                cols = 7
                fig, axes = plt.subplots(rows, cols, figsize=(3.5*cols, 2.5*rows))
                axes = axes.reshape(rows, cols)
                
                # Get colormap for this component
                cmap = NSA_CMAPS.get(component_name, NSA_CMAPS['compression'])
                
                colorbar_im = None
                for idx, att_map in enumerate(layer_attention_maps):
                    if idx >= rows * cols:
                        break
                        
                    row = idx // cols
                    col = idx % cols
                    ax = axes[row, col]
                    
                    attention_matrix = att_map['attention']
                    
                    # Use log scaling for better visualization
                    log_attention = np.log(attention_matrix + 1e-10)
                    
                    im = ax.imshow(log_attention, cmap=cmap, aspect='auto')
                    
                    ax.set_title(f"Head {att_map['head']}", fontsize=10)
                    ax.set_xlabel("Key Position")
                    ax.set_ylabel("Query Position")
                    
                    # Store the image for colorbar
                    if idx == 0:
                        colorbar_im = im
                
                # Hide unused subplots
                for idx in range(len(layer_attention_maps), rows * cols):
                    row = idx // cols
                    col = idx % cols
                    axes[row, col].set_visible(False)
                
                # Set layer title (centered over the image grid area)
                fig.suptitle(
                    f"Layer {layer_num} - {display_name}",
                    fontsize=16, y=0.98, x=0.425, ha='center'
                )
                
                # Adjust layout with space for title and colorbar
                plt.tight_layout()
                plt.subplots_adjust(top=0.92, right=0.85)
                
                # Add single global colorbar (thinner and closer to images)
                if colorbar_im is not None:
                    cbar = fig.colorbar(colorbar_im, ax=axes.ravel().tolist(), 
                                       shrink=0.6, aspect=30, pad=0.01)
                
                # Save this layer's figure for this component
                safe_component_name = component_name.replace('_', '')
                save_path = f'{output_dir}/layer_{layer_num:02d}_{safe_component_name}.png'
                fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                           facecolor='white', edgecolor='none')
                
                print(f"Layer {layer_num} {display_name} saved to: {save_path}")
                plt.close(fig)
        
        total_files = sum(len(maps) for maps in component_attention_maps.values()) // 28  # 28 heads per layer
        print(f"Total files saved: {total_files * len(available_components)} (all layers for all components)")
        
    def plot_nsa_components_separately(self, component_attention_maps: Dict[str, List[dict]], seq_length: int, 
                                     layer_num: int, output_dir: str = None) -> None:
        """Plot each NSA component separately with full 4x7 grid for each (single layer mode)"""
        # This is kept for single layer compatibility, redirects to the new function
        self.save_nsa_layers_separately(component_attention_maps, seq_length, "Unknown", 16, output_dir)

def main_nsa_analysis(video_path: str, question: str, all_layers: bool = False, 
                     max_frames: int = 16, model_path: str = None, max_pixels: int = 50176):
    """Main function for NSA attention components analysis"""
    try:
        print("Initializing Doneright attention extractor for NSA components analysis...")
        model_name = model_path if model_path else "Qwen/Qwen2.5-VL-7B-Instruct"
        print(f"Using model: {model_name}")
        print(f"All layers mode: {all_layers}")
        
        extractor = DonerightAttentionExtractor(model_name=model_name, max_pixels=max_pixels)
        
        print(f"Processing video: {video_path}")
        print(f"Question: {question}")
        
        print("Extracting NSA attention component maps...")
        component_attention_maps, seq_length = extractor.extract_nsa_attention_maps(
            video_path=video_path, 
            question=question, 
            max_frames=max_frames,
            all_layers=all_layers
        )
        
        print(f"Successfully extracted attention maps from components: {list(component_attention_maps.keys())}")
        
        if all_layers:
            print("Creating visualizations for ALL layers of each NSA component...")
            extractor.save_nsa_layers_separately(component_attention_maps, seq_length, question, max_frames)
        else:
            print("Creating visualization for single layer NSA components...")
            extractor.plot_nsa_components_separately(component_attention_maps, seq_length, len(component_attention_maps['compression']) // 2)
        
        # Print statistics for each component
        for component_name, maps in component_attention_maps.items():
            if maps:
                avg_max_attention = np.mean([att_data['attention'].max() for att_data in maps])
                avg_mean_attention = np.mean([att_data['attention'].mean() for att_data in maps])
                component_display_names = {
                    'compression': 'Compression (o_cmp)',
                    'selection': 'Selection (o_slc)', 
                    'sliding_window': 'Sliding Window (o_swd)',
                    'final': 'Final Output'
                }
                display_name = component_display_names.get(component_name, component_name.capitalize())
                num_layers = len(set(att_map['layer'] for att_map in maps))
                print(f"{display_name} - {num_layers} layers, Max attention: {avg_max_attention:.4f}, Mean attention: {avg_mean_attention:.6f}")
        
        # Clean up GPU memory
        del extractor
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function with command line argument parsing"""
    import sys
    
    print(f"Command line arguments: {sys.argv}")
    print(f"Number of arguments: {len(sys.argv)}")
    
    # Parse arguments
    if len(sys.argv) >= 3:
        video_path = sys.argv[1]
        question = sys.argv[2]
        max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        
        # Parse optional arguments
        model_path = None
        max_pixels = 50176
        all_layers = '--all-layers' in sys.argv
        
        if '--model-path' in sys.argv:
            model_path_index = sys.argv.index('--model-path')
            if model_path_index + 1 < len(sys.argv):
                model_path = sys.argv[model_path_index + 1]
        
        if '--max-pixels' in sys.argv:
            max_pixels_index = sys.argv.index('--max-pixels')
            if max_pixels_index + 1 < len(sys.argv):
                max_pixels = int(sys.argv[max_pixels_index + 1])
        
        main_nsa_analysis(video_path, question, all_layers, max_frames, model_path, max_pixels)
        
    else:
        print("Usage: python doneright_attention_pattern.py <video_path> <question> [max_frames] [--all-layers] [--model-path <path>] [--max-pixels <num>]")
        print("")
        print("Examples:")
        print("  python doneright_attention_pattern.py video.mp4 'What happens?' 16")
        print("  python doneright_attention_pattern.py video.mp4 'What happens?' 16 --all-layers")
        print("  python doneright_attention_pattern.py video.mp4 'Describe the video' 8 --all-layers --model-path custom/model")
        print("")
        print("Features:")
        print("  - Visualizes NSA attention components: o_cmp, o_slc, o_swd, final")
        print("  - Each component uses a different UCSD color scheme")
        print("  - --all-layers: Creates separate files for ALL layers of each component")
        print("  - 4x7 grid layout for each component showing all 28 attention heads")
        print("  - Default: single layer mode (middle layer only)")

if __name__ == "__main__":
    main()