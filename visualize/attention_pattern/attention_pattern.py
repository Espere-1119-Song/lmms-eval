import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoProcessor, AutoTokenizer
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Set up the module hierarchy for proper relative imports
import importlib
import importlib.util

# First ensure the parent packages exist in sys.modules
if 'lmms_eval' not in sys.modules:
    sys.modules['lmms_eval'] = importlib.import_module('lmms_eval')
if 'lmms_eval.models' not in sys.modules:
    sys.modules['lmms_eval.models'] = importlib.import_module('lmms_eval.models')
if 'lmms_eval.models.qwen25_vl' not in sys.modules:
    sys.modules['lmms_eval.models.qwen25_vl'] = importlib.import_module('lmms_eval.models.qwen25_vl')

# Now import the model
# from lmms_eval.models.qwen25_vl.modeling_qwen2_5_vl import DonerightForConditionalGeneration
from transformers import Qwen2_5_VLForConditionalGeneration
import cv2
import warnings
import gc
from typing import List, Union, Tuple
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

# Create UCSD colormap for attention visualization
def create_ucsd_colormap():
    """Create a custom UCSD colormap for attention visualization"""
    # Better color transition: Navy -> Blue -> Yellow -> Gold (no turquoise)
    colors = [UCSD_COLORS['navy'], UCSD_COLORS['blue'], UCSD_COLORS['yellow'], UCSD_COLORS['gold']]
    n_bins = 256
    ucsd_cmap = LinearSegmentedColormap.from_list('ucsd', colors, N=n_bins)
    return ucsd_cmap

# Global UCSD colormap
UCSD_CMAP = create_ucsd_colormap()

class QwenAttentionExtractor:
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct", max_pixels=50176):
        """Initialize the Qwen model and tokenizer"""
        print(f"Loading {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load model with attention output enabled
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if torch.cuda.device_count() > 1 else self.device,
            output_attentions=True,
            trust_remote_code=True
        )
        
        # Set max_pixels parameter
        self.processor = AutoProcessor.from_pretrained(model_name, max_pixels=max_pixels)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        print(f"Model loaded successfully!")
        
        # Access layers through the language model component - transformers Qwen2.5-VL structure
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
        
    def load_images_from_directory(self, image_dir: str, max_images: int = 16) -> List[Image.Image]:
        """Load images from a directory"""
        if not os.path.exists(image_dir):
            raise FileNotFoundError(f"Directory not found: {image_dir}")
            
        print(f"Loading images from directory: {image_dir}")
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
        image_files = []
        for file in os.listdir(image_dir):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(image_dir, file))
        
        # Sort files and limit to max_images
        image_files.sort()
        if len(image_files) > max_images:
            # Sample evenly
            indices = np.linspace(0, len(image_files) - 1, max_images, dtype=int)
            image_files = [image_files[i] for i in indices]
        
        # Load images
        images = []
        for image_file in image_files:
            try:
                image = Image.open(image_file).convert('RGB')
                images.append(image)
            except Exception as e:
                print(f"Failed to load {image_file}: {e}")
        
        print(f"Successfully loaded {len(images)} images")
        return images
        
    
    def extract_video_attention_maps(self, video_path: str = None, images: List[Image.Image] = None, 
                                   question: str = "What is happening in this video?", max_frames: int = 16, 
                                   all_layers: bool = False) -> Tuple[List[dict], int]:
        """Extract attention maps from the model for video+question input"""
        if video_path is not None:
            images = self.load_video_frames(video_path, max_frames=max_frames)
        elif images is None:
            raise ValueError("Either video_path or images must be provided")
        
        # Prepare multi-modal input using standard Qwen2.5-VL format
        print(f"Processing {len(images)} frames with question: '{question}'")
        
        # For transformers Qwen2.5-VL, process each image separately and combine
        # Create messages with individual images instead of video format
        content = []
        for i, img in enumerate(images):
            content.append({
                "type": "image",
                "image": img
            })
        content.append({
            "type": "text",
            "text": f"These are {len(images)} frames from a video. {question}"
        })
        
        messages = [
            {
                "role": "user", 
                "content": content
            }
        ]
        
        # Use the standard Qwen2.5-VL processing pipeline
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # Process the input - pass all images at once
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
        
        print("Running forward pass to extract attention...")
        
        with torch.no_grad():
            # Forward pass with attention outputs
            outputs = self.model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            
            # Clear outputs to save memory
            del outputs
            torch.cuda.empty_cache()
        
        print(f"Extracted attention from {len(attentions)} layers")
        
        # Convert to numpy for visualization
        attention_maps = []
        
        if all_layers:
            # Extract ALL layers, with 2 representative heads from each
            print("Extracting all layers mode...")
            for layer_idx in range(len(attentions)):
                layer_attention = attentions[layer_idx][0]  # First batch item
                num_heads = layer_attention.shape[0]
                
                # Extract ALL heads from each layer
                for head_idx in range(num_heads):
                    head_attention = layer_attention[head_idx].float().cpu().numpy()
                    
                    attention_maps.append({
                        'attention': head_attention,
                        'layer': layer_idx + 1,
                        'head': head_idx + 1,
                        'original_layer_idx': layer_idx,
                        'original_head_idx': head_idx,
                        'num_frames': len(images),
                        'question': question,
                        'input_type': 'video',
                        'tokens_per_frame': (actual_length - len(question.split())) // len(images)
                    })
        else:
            # Original mode: Select 4 layers and 4 heads from each
            layer_indices = np.linspace(0, len(attentions) - 1, 4, dtype=int)
            
            for layer_idx in layer_indices:
                layer_attention = attentions[layer_idx][0]  # First batch item
                num_heads = layer_attention.shape[0]
                
                # Select 4 heads (evenly spaced)
                head_indices = np.linspace(0, num_heads - 1, 4, dtype=int)
                
                for head_idx in head_indices:
                    head_attention = layer_attention[head_idx].float().cpu().numpy()
                    
                    attention_maps.append({
                        'attention': head_attention,
                        'layer': layer_idx + 1,
                        'head': head_idx + 1,
                        'original_layer_idx': layer_idx,
                        'original_head_idx': head_idx,
                        'num_frames': len(images),
                        'question': question,
                        'input_type': 'video',
                        'tokens_per_frame': (actual_length - len(question.split())) // len(images)
                    })
        
        # Clean up
        del attentions
        torch.cuda.empty_cache()
        
        return attention_maps, actual_length
    
    def save_all_layers_separately(self, attention_maps: List[dict], seq_length: int, question: str, max_frames: int, output_dir: str = None):
        """Save each layer as a separate image file with all heads"""
        # Group attention maps by layer
        layers_data = {}
        for att_map in attention_maps:
            layer_num = att_map['layer']
            if layer_num not in layers_data:
                layers_data[layer_num] = []
            layers_data[layer_num].append(att_map)
        
        # Create output directory
        if output_dir is None:
            output_dir = 'visualize/attention_pattern/attention_map/long'
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Saving {len(layers_data)} layers separately...")
        print(f"Available layers: {sorted(layers_data.keys())}")
        
        for layer_num, layer_attention_maps in layers_data.items():
            num_heads = len(layer_attention_maps)
            
            # Create figure for this layer with 4x7 grid
            rows = 4
            cols = 7
            fig, axes = plt.subplots(rows, cols, figsize=(3.5*cols, 2.5*rows))
            
            # Ensure axes is always a 2D array for 4x7 grid
            axes = axes.reshape(rows, cols)
            
            for idx, att_map in enumerate(layer_attention_maps):
                if idx >= rows * cols:
                    break
                    
                row = idx // cols
                col = idx % cols
                ax = axes[row, col]
                attention_matrix = att_map['attention']
                
                # Use log scaling for better visualization
                log_attention = np.log(attention_matrix + 1e-10)
                
                im = ax.imshow(log_attention, cmap=UCSD_CMAP, aspect='auto')
                ax.set_title(f"Head {att_map['head']}", fontsize=10)
                ax.set_xlabel("Key Position")
                ax.set_ylabel("Query Position")
                
                # Store the image for colorbar (will add one global colorbar later)
                if idx == 0:
                    colorbar_im = im
            
            # Hide unused subplots
            for idx in range(len(layer_attention_maps), rows * cols):
                row = idx // cols
                col = idx % cols
                axes[row, col].set_visible(False)
            
            # Set overall title (centered over the image grid area, not including colorbar)
            fig.suptitle(
                f"Layer {layer_num}",
                fontsize=16, y=0.98, x=0.425, ha='center'
            )
            
            # Adjust layout with space for title and colorbar
            plt.tight_layout()
            plt.subplots_adjust(top=0.92, right=0.85)
            
            # Add single global colorbar (thinner and closer to images)
            cbar = fig.colorbar(colorbar_im, ax=axes.ravel().tolist(), 
                               shrink=0.6, aspect=30, pad=0.01)
            
            # Save the figure for this layer
            save_path = f'{output_dir}/layer_{layer_num:02d}_all_heads.png'
            fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                        facecolor='white', edgecolor='none')
            
            print(f"Saved Layer {layer_num} to: {save_path}")
            plt.close(fig)  # Close to save memory
        
        print(f"All {len(layers_data)} layers saved to {output_dir}/")
        return len(layers_data)
    
    def extract_image_attention_maps(self, image_path: str = None, image: Image.Image = None, 
                                   question: str = "Describe this image.") -> Tuple[List[dict], int]:
        """Extract attention maps from the model for single image+question input"""
        if image_path is not None:
            image = Image.open(image_path).convert('RGB')
        elif image is None:
            raise ValueError("Either image_path or image must be provided")
        
        # Prepare multi-modal input using standard Qwen2.5-VL format
        print(f"Processing single image with question: '{question}'")
        
        # Create messages in the format expected by Qwen2.5-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {
                        "type": "text", 
                        "text": question
                    }
                ]
            }
        ]
        
        # Use the standard Qwen2.5-VL processing pipeline
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # Process the input
        inputs = self.processor(
            text=[text],
            images=[image],
            videos=None,
            padding=True,
            return_tensors="pt"
        )
        
        # Move to device
        for key in inputs:
            if isinstance(inputs[key], torch.Tensor):
                inputs[key] = inputs[key].to(self.device)
        
        actual_length = inputs['input_ids'].shape[1]
        print(f"Total sequence length: {actual_length} tokens")
        
        print("Running forward pass to extract attention...")
        
        with torch.no_grad():
            # Forward pass with attention outputs
            outputs = self.model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            
            # Clear outputs to save memory
            del outputs
            torch.cuda.empty_cache()
        
        print(f"Extracted attention from {len(attentions)} layers")
        
        # Convert to numpy for visualization (sample subset for memory efficiency)
        attention_maps = []
        
        # Select 4 layers (evenly spaced) and 4 heads from each
        layer_indices = np.linspace(0, len(attentions) - 1, 4, dtype=int)
        
        for layer_idx in layer_indices:
            layer_attention = attentions[layer_idx][0]  # First batch item
            num_heads = layer_attention.shape[0]
            
            # Select 4 heads (evenly spaced)
            head_indices = np.linspace(0, num_heads - 1, 4, dtype=int)
            
            for head_idx in head_indices:
                head_attention = layer_attention[head_idx].float().cpu().numpy()
                
                attention_maps.append({
                    'attention': head_attention,
                    'layer': layer_idx + 1,
                    'head': head_idx + 1,
                    'original_layer_idx': layer_idx,
                    'original_head_idx': head_idx,
                    'num_frames': 1,  # Single image
                    'question': question,
                    'input_type': 'image'
                })
        
        return attention_maps, actual_length
    
    def extract_all_layer_attention_maps(self, video_path: str = None, images: List[Image.Image] = None, 
                                       question: str = "What is happening in this video?", max_frames: int = 16,
                                       target_layer: int = None) -> Tuple[List[dict], int]:
        """Extract attention maps from ALL heads in a specific layer"""
        
        # Video/Image mode
        if video_path is not None:
            images = self.load_video_frames(video_path, max_frames=max_frames)
        elif images is None:
            raise ValueError("Must provide either video_path or images")
        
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
                "text": f"These are {len(images)} frames. {question}"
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
        
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=images,
            videos=None,
            padding=True,
            return_tensors="pt"
        )
        
        input_type = "video" if video_path else "image"
        input_description = f"{input_type} ({len(images)} frames)" if len(images) > 1 else f"{input_type} (1 image)"
        
        # Move to device
        for key in inputs:
            if isinstance(inputs[key], torch.Tensor):
                inputs[key] = inputs[key].to(self.device)
        
        actual_length = inputs['input_ids'].shape[1]
        print(f"Processing {input_description} + question")
        print(f"Total sequence length: {actual_length} tokens")
        
        print("Running forward pass to extract attention...")
        
        with torch.no_grad():
            # Forward pass with attention outputs
            outputs = self.model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            
            # Clear outputs to save memory
            del outputs
            torch.cuda.empty_cache()
        
        print(f"Extracted attention from {len(attentions)} layers")
        print(f"Extracting ALL heads from layer {target_layer}...")
        
        # Extract ALL heads from the target layer
        layer_attention = attentions[target_layer][0]  # First batch item
        num_heads = layer_attention.shape[0]
        print(f"Layer {target_layer} has {num_heads} attention heads")
        
        attention_maps = []
        for head_idx in range(num_heads):
            head_attention = layer_attention[head_idx].float().cpu().numpy()
            
            attention_maps.append({
                'attention': head_attention,
                'layer': target_layer + 1,  # 1-indexed for display
                'head': head_idx + 1,       # 1-indexed for display
                'original_layer_idx': target_layer,
                'original_head_idx': head_idx,
                'num_frames': len(images),
                'question': question,
                'input_type': input_type
            })
        
        # Clean up
        del attentions
        torch.cuda.empty_cache()
        
        return attention_maps, actual_length

    def analyze_token_distribution(self, video_path: str = None, images: List[Image.Image] = None, 
                                 question: str = "What is happening in this video?", max_frames: int = 16):
        """Analyze how tokens are distributed across the input"""
        if video_path is not None:
            images = self.load_video_frames(video_path, max_frames=max_frames)
        elif images is None:
            raise ValueError("Either video_path or images must be provided")
        
        # Create messages compatible with transformers Qwen2.5-VL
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
                "text": f"These are {len(images)} frames. {question}"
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
        
        # Use the standard Qwen2.5-VL processing pipeline
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        print("=== TOKEN DISTRIBUTION ANALYSIS ===")
        print(f"Number of frames: {len(images)}")
        print(f"Question: '{question}'")
        print("")
        
        print(f"Formatted text length: {len(text)} characters")
        print(f"Formatted text preview: '{text[:150]}...'")
        print("")
        
        # Process the input
        inputs = self.processor(
            text=[text],
            images=images,
            videos=None,
            padding=True,
            return_tensors="pt"
        )
        
        print("Vision processing results:")
        print(f"  image_inputs: {type(inputs.get('pixel_values', None))}, length: {len(inputs.get('pixel_values', []))}")
        print(f"  video_inputs: {type(inputs.get('pixel_values_videos', None))}, length: {len(inputs.get('pixel_values_videos', []))}")
        print("")
        
        print(f"Processed inputs keys: {list(inputs.keys())}")
        print("")
        
        # Get token count
        total_tokens = inputs['input_ids'].shape[1]
        print(f"Total tokens: {total_tokens}")
        print("")
        
        # Decode and analyze tokens
        decoded_text = self.tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=False)
        print("Token analysis:")
        print(f"Full decoded text length: {len(decoded_text)} chars")
        print("")
        
        # Show token chunks
        token_ids = inputs['input_ids'][0].tolist()
        print("Token breakdown (showing first 10 chunks of 50 tokens each):")
        for i in range(0, min(500, len(token_ids)), 50):
            chunk_ids = token_ids[i:i+50]
            chunk_text = self.tokenizer.decode(chunk_ids, skip_special_tokens=False)
            # Truncate very long chunks for display
            display_text = chunk_text[:100] + '...' if len(chunk_text) > 100 else chunk_text
            print(f"  Tokens {i:3d}-{i+49:3d}: '{display_text}'")
        print("")
        
        # Count special tokens
        special_tokens = []
        for i, token_id in enumerate(token_ids):
            token_text = self.tokenizer.decode([token_id], skip_special_tokens=False)
            if token_text.startswith('<|') and token_text.endswith('|>'):
                special_tokens.append((i, token_id, token_text))
        
        print(f"Special tokens found: {len(special_tokens)}")
        for i, (pos, token_id, token_text) in enumerate(special_tokens[:20]):  # Show first 20
            print(f"  Position {pos:4d}: ID {token_id} = '{token_text}'")
        if len(special_tokens) > 20:
            print(f"  ... and {len(special_tokens) - 20} more special tokens")
        print("")
        
        # Estimate token distribution
        question_tokens = len(self.tokenizer.encode(question))
        estimated_vision_tokens = total_tokens - question_tokens
        tokens_per_frame = estimated_vision_tokens / len(images) if len(images) > 0 else 0
        
        print("=== ESTIMATED BREAKDOWN ===")
        print(f"Question tokens: ~{question_tokens}")
        print(f"Vision tokens (estimated): ~{estimated_vision_tokens}")
        print(f"Tokens per frame (estimated): ~{tokens_per_frame:.1f}")
        print(f"Total frames: {len(images)}")
        print(f"Total sequence length: {total_tokens}")
        
        return {
            'total_tokens': total_tokens,
            'question_tokens': question_tokens,
            'estimated_vision_tokens': estimated_vision_tokens,
            'estimated_tokens_per_frame': tokens_per_frame,
            'num_frames': len(images),
            'special_tokens_count': len(special_tokens)
        }

    def plot_real_attention_grid(self, attention_maps: List[dict], seq_length: int):
        """Plot attention maps in a grid layout with enhanced visualization"""
        num_maps = len(attention_maps)
        
        # Determine grid size
        cols = 4
        rows = (num_maps + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(20, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i, att_map in enumerate(attention_maps):
            row = i // cols
            col = i % cols
            ax = axes[row, col]
            
            attention_matrix = att_map['attention']
            
            # Use log scaling for better visualization
            log_attention = np.log(attention_matrix + 1e-10)
            
            im = ax.imshow(log_attention, cmap=UCSD_CMAP, aspect='auto')
            
            ax.set_title(f"Layer {att_map['layer']}, Head {att_map['head']}\n"
                        f"Shape: {attention_matrix.shape}", fontsize=10)
            ax.set_xlabel("Key Position")
            ax.set_ylabel("Query Position")
            
            # Add colorbar
            plt.colorbar(im, ax=ax, shrink=0.6)
        
        # Hide unused subplots
        for i in range(num_maps, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].set_visible(False)
        
        # Set overall title based on input type
        if attention_maps[0]['input_type'] == 'video':
            fig.suptitle(f'Qwen2.5-VL-7B Video+Question Attention Maps\n'
                        f'{attention_maps[0]["num_frames"]} frames, Question: "{attention_maps[0]["question"][:50]}..."', 
                        fontsize=14)
        else:
            fig.suptitle(f'Real Qwen2.5-VL-7B-Instruct Attention Maps ({seq_length} tokens)', 
                        fontsize=14, y=0.95)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.88, bottom=0.15, right=0.9)
        
        return fig

    def plot_all_heads_attention(self, attention_maps: List[dict], seq_length: int, layer_num: int):
        """Plot ALL attention heads from a specific layer in a 4x7 grid"""
        num_heads = len(attention_maps)
        
        # Fixed grid: 4 rows, 7 columns for 28 heads
        rows = 4
        cols = 7
        
        # Create larger figure for comprehensive view
        fig, axes = plt.subplots(rows, cols, figsize=(3.5*cols, 2.5*rows))
        
        # Ensure axes is always a 2D array for 4x7 grid
        axes = axes.reshape(rows, cols)
        
        for i, att_map in enumerate(attention_maps):
            row = i // cols
            col = i % cols
            ax = axes[row, col]
            
            attention_matrix = att_map['attention']
            
            # Use log scaling for better visualization
            log_attention = np.log(attention_matrix + 1e-10)
            
            im = ax.imshow(log_attention, cmap=UCSD_CMAP, aspect='auto')
            
            ax.set_title(f"Head {att_map['head']}", fontsize=10)
            ax.set_xlabel("Key Position", fontsize=8)
            ax.set_ylabel("Query Position", fontsize=8)
            
            # Smaller tick labels
            ax.tick_params(axis='both', which='major', labelsize=6)
            
            # Store the image for colorbar (will add one global colorbar later)
            if i == 0:
                colorbar_im = im
        
        # Hide unused subplots
        for i in range(num_heads, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].set_visible(False)
        
        # Set overall title (centered over the image grid area, not including colorbar)
        fig.suptitle(f"Layer {layer_num}", fontsize=16, y=0.98, x=0.425, ha='center')
        
        # Adjust layout with space for title and colorbar
        plt.tight_layout()
        plt.subplots_adjust(top=0.92, right=0.85)
        
        # Add single global colorbar (thinner and closer to images)
        cbar = fig.colorbar(colorbar_im, ax=axes.ravel().tolist(), 
                           shrink=0.6, aspect=30, pad=0.01)
        
        return fig

def main_video_qa(video_path: str, question: str, max_frames: int = 16, all_layers: bool = False, output_dir: str = None, model_path: str = None, max_pixels: int = 50176):
    """Main function for video+question attention analysis"""
    try:
        print("Initializing Qwen attention extractor for video+question analysis...")
        model_name = model_path if model_path else "Qwen/Qwen2.5-VL-7B-Instruct"
        print(f"Using model: {model_name}")
        print(f"Using max_pixels: {max_pixels}")
        extractor = QwenAttentionExtractor(model_name=model_name, max_pixels=max_pixels)
        
        print(f"Processing video: {video_path}")
        print(f"Question: {question}")
        print(f"All layers mode: {all_layers}")
        
        print("Extracting video+question attention maps...")
        attention_maps, seq_length = extractor.extract_video_attention_maps(
            video_path=video_path, 
            question=question, 
            max_frames=max_frames,
            all_layers=all_layers
        )
        
        print(f"Successfully extracted {len(attention_maps)} attention maps")
        
        print("Creating visualization...")
        print(f"all_layers flag: {all_layers}")
        print(f"Total attention maps extracted: {len(attention_maps)}")
        
        if all_layers:
            print("Entering all_layers mode...")
            # Save each layer as a separate file with all heads
            num_layers_saved = extractor.save_all_layers_separately(
                attention_maps, seq_length, question, max_frames, output_dir
            )
            print(f"Saved {num_layers_saved} layer files to {output_dir or 'visualize/attention_pattern/attention_map/long'}/")
        else:
            fig = extractor.plot_real_attention_grid(attention_maps, seq_length)
            # Create output directory if it doesn't exist
            if output_dir is None:
                output_dir = 'visualize/attention_pattern/attention_map/long'
            os.makedirs(output_dir, exist_ok=True)
            save_path = f'{output_dir}/video_qwen2_5_vl_attention_maps.png'
            
            # Save the figure
            fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                        facecolor='white', edgecolor='none')
            
            plt.show()
            
            print(f"Video+Question attention maps saved to: {save_path}")
        
        # Print attention statistics
        avg_max_attention = np.mean([att_data['attention'].max() for att_data in attention_maps])
        avg_mean_attention = np.mean([att_data['attention'].mean() for att_data in attention_maps])
        print(f"Average max attention across all heads: {avg_max_attention:.4f}")
        print(f"Average mean attention across all heads: {avg_mean_attention:.6f}")
        print(f"Number of frames processed: {attention_maps[0]['num_frames']}")
        print(f"Question: {attention_maps[0]['question']}")
        
        # Clean up GPU memory
        del extractor
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

def main_images_qa(image_dir: str, question: str, max_images: int = 16):
    """Main function for images+question attention analysis"""
    try:
        print("Initializing Qwen attention extractor for images+question analysis...")
        extractor = QwenAttentionExtractor()
        
        print(f"Loading images from directory: {image_dir}")
        print(f"Question: {question}")
        
        # Load images
        images = extractor.load_images_from_directory(image_dir, max_images=max_images)
        
        print("Extracting images+question attention maps...")
        attention_maps, seq_length = extractor.extract_video_attention_maps(
            images=images, 
            question=question
        )
        
        print(f"Successfully extracted {len(attention_maps)} attention maps")
        
        print("Creating visualization...")
        fig = extractor.plot_real_attention_grid(attention_maps, seq_length)
        
        # Save the figure
        # Create output directory if it doesn't exist
        output_dir = 'visualize/attention_pattern/attention_map/long'
        os.makedirs(output_dir, exist_ok=True)
        save_path = f'{output_dir}/images_qwen2_5_vl_attention_maps.png'
        fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        
        plt.show()
        
        print(f"Images+Question attention maps saved to: {save_path}")
        
        # Print attention statistics
        avg_max_attention = np.mean([att_data['attention'].max() for att_data in attention_maps])
        avg_mean_attention = np.mean([att_data['attention'].mean() for att_data in attention_maps])
        print(f"Average max attention across all heads: {avg_max_attention:.4f}")
        print(f"Average mean attention across all heads: {avg_mean_attention:.6f}")
        print(f"Number of images processed: {attention_maps[0]['num_frames']}")
        print(f"Question: {attention_maps[0]['question']}")
        
        # Clean up GPU memory
        del extractor
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

def main_single_image_qa(image_path: str, question: str):
    """Main function for single image+question attention analysis"""
    try:
        print("Initializing Qwen attention extractor for single image+question analysis...")
        extractor = QwenAttentionExtractor()
        
        print(f"Processing image: {image_path}")
        print(f"Question: {question}")
        
        print("Extracting image+question attention maps...")
        attention_maps, seq_length = extractor.extract_image_attention_maps(
            image_path=image_path, 
            question=question
        )
        
        print(f"Successfully extracted {len(attention_maps)} attention maps")
        
        print("Creating visualization...")
        fig = extractor.plot_real_attention_grid(attention_maps, seq_length)
        
        # Save the figure
        # Create output directory if it doesn't exist
        output_dir = 'visualize/attention_pattern/attention_map/long'
        os.makedirs(output_dir, exist_ok=True)
        save_path = f'{output_dir}/single_image_qwen2_5_vl_attention_maps.png'
        fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        
        plt.show()
        
        print(f"Single Image+Question attention maps saved to: {save_path}")
        
        # Print attention statistics
        avg_max_attention = np.mean([att_data['attention'].max() for att_data in attention_maps])
        avg_mean_attention = np.mean([att_data['attention'].mean() for att_data in attention_maps])
        print(f"Average max attention across all heads: {avg_max_attention:.4f}")
        print(f"Average mean attention across all heads: {avg_mean_attention:.6f}")
        print(f"Question: {attention_maps[0]['question']}")
        
        # Clean up GPU memory
        del extractor
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

def main_token_analysis(video_path: str = None, image_path: str = None, 
                       question: str = "What is happening in this video?", max_frames: int = 16, model_path: str = None, max_pixels: int = 50176):
    """Main function for token distribution analysis"""
    try:
        print("Initializing Qwen model for token analysis...")
        model_name = model_path if model_path else "Qwen/Qwen2.5-VL-7B-Instruct"
        print(f"Using model: {model_name}")
        print(f"Using max_pixels: {max_pixels}")
        extractor = QwenAttentionExtractor(model_name=model_name, max_pixels=max_pixels)
        
        if video_path:
            print(f"Analyzing video: {video_path}")
            result = extractor.analyze_token_distribution(
                video_path=video_path, question=question, max_frames=max_frames
            )
        elif image_path:
            print(f"Analyzing single image: {image_path}")
            image = Image.open(image_path).convert('RGB')
            result = extractor.analyze_token_distribution(
                images=[image], question=question
            )
        else:
            raise ValueError("Either video_path or image_path must be provided")
        
        if result:
            print(f"\n=== FINAL SUMMARY ===")
            print(f"Input: {max_frames} frames" if video_path else "1 image")
            print(f"Question: '{question}'")
            print(f"Total tokens: {result['total_tokens']}")
            print(f"Vision tokens: ~{result['estimated_vision_tokens']}")
            print(f"Text tokens: ~{result['question_tokens']}")
            print(f"Tokens per frame: ~{result['estimated_tokens_per_frame']:.1f}")
        
        # Clean up
        del extractor
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

def main_all_heads_analysis(target_layer: int, input_mode: str = "video", 
                           video_path: str = None, image_path: str = None, 
                           question: str = "What is happening in this video?", 
                           max_frames: int = 16):
    """Main function to analyze ALL attention heads in a specific layer"""
    try:
        print(f"Initializing Qwen attention extractor for all heads analysis...")
        print(f"Target layer: {target_layer}, Input mode: {input_mode}")
        extractor = QwenAttentionExtractor()
        
        if input_mode == "video" and video_path:
            print(f"Processing video: {video_path}")
            attention_maps, seq_length = extractor.extract_all_layer_attention_maps(
                video_path=video_path, question=question, max_frames=max_frames, target_layer=target_layer
            )
            # Create output directory if it doesn't exist
            output_dir = 'visualize/attention_pattern/attention_map/long'
            os.makedirs(output_dir, exist_ok=True)
            save_path = f'{output_dir}/all_heads_layer_{target_layer}_video.png'
            
        elif input_mode == "image" and image_path:
            print(f"Processing image: {image_path}")
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            image = Image.open(image_path).convert('RGB')
            attention_maps, seq_length = extractor.extract_all_layer_attention_maps(
                images=[image], question=question, target_layer=target_layer
            )
            # Create output directory if it doesn't exist
            output_dir = 'visualize/attention_pattern/attention_map/long'
            os.makedirs(output_dir, exist_ok=True)
            save_path = f'{output_dir}/all_heads_layer_{target_layer}_image.png'
            
        else:
            raise ValueError(f"Invalid input_mode: {input_mode} or missing file path. Supported modes: video, image")
        
        print(f"Successfully extracted {len(attention_maps)} attention heads from layer {target_layer}")
        
        print("Creating comprehensive visualization...")
        fig = extractor.plot_all_heads_attention(attention_maps, seq_length, target_layer + 1)
        
        # Save the figure
        fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        
        plt.show()
        
        print(f"All heads attention maps saved to: {save_path}")
        
        # Print attention statistics
        avg_max_attention = np.mean([att_data['attention'].max() for att_data in attention_maps])
        avg_mean_attention = np.mean([att_data['attention'].mean() for att_data in attention_maps])
        print(f"Average max attention across all heads: {avg_max_attention:.4f}")
        print(f"Average mean attention across all heads: {avg_mean_attention:.6f}")
        
        # Clean up GPU memory
        del extractor
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function - demonstrates both text and video+question analysis"""
    import sys
    
    print(f"Command line arguments: {sys.argv}")
    print(f"Number of arguments: {len(sys.argv)}")
    
    # Parse output directory if provided
    output_dir = None
    if '--output-dir' in sys.argv:
        output_dir_index = sys.argv.index('--output-dir')
        if output_dir_index + 1 < len(sys.argv):
            output_dir = sys.argv[output_dir_index + 1]
            print(f"Using custom output directory: {output_dir}")
    
    # Parse model path if provided
    model_path = None
    if '--model-path' in sys.argv:
        model_path_index = sys.argv.index('--model-path')
        if model_path_index + 1 < len(sys.argv):
            model_path = sys.argv[model_path_index + 1]
            print(f"Using custom model path: {model_path}")
    
    # Parse max pixels if provided
    max_pixels = 50176
    if '--max-pixels' in sys.argv:
        max_pixels_index = sys.argv.index('--max-pixels')
        if max_pixels_index + 1 < len(sys.argv):
            max_pixels = int(sys.argv[max_pixels_index + 1])
            print(f"Using custom max pixels: {max_pixels}")
    
    # Check command line arguments for video mode
    if len(sys.argv) > 1:
        if sys.argv[1] == '--video' and len(sys.argv) >= 4:
            video_path = sys.argv[2]
            question = sys.argv[3]
            max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else 16
            all_layers = '--all-layers' in sys.argv
            main_video_qa(video_path, question, max_frames, all_layers, output_dir, model_path, max_pixels)
            return
        elif sys.argv[1] == '--images' and len(sys.argv) >= 4:
            image_dir = sys.argv[2]
            question = sys.argv[3]
            max_images = int(sys.argv[4]) if len(sys.argv) > 4 else 16
            main_images_qa(image_dir, question, max_images)
            return
        elif sys.argv[1] == '--image' and len(sys.argv) >= 4:
            image_path = sys.argv[2]
            question = sys.argv[3]
            main_single_image_qa(image_path, question)
            return
        elif sys.argv[1] == '--all-heads' and len(sys.argv) >= 3:
            target_layer = int(sys.argv[2])
            input_mode = sys.argv[3] if len(sys.argv) > 3 else "video"
            
            if input_mode == "video" and len(sys.argv) >= 6:
                video_path = sys.argv[4]
                question = sys.argv[5]
                max_frames = int(sys.argv[6]) if len(sys.argv) > 6 else 16
                main_all_heads_analysis(target_layer, input_mode="video", 
                                      video_path=video_path, question=question, max_frames=max_frames)
            elif input_mode == "image" and len(sys.argv) >= 6:
                image_path = sys.argv[4]
                question = sys.argv[5]
                main_all_heads_analysis(target_layer, input_mode="image", 
                                      image_path=image_path, question=question)
            else:
                print(f"Invalid arguments for --all-heads mode. Use --help for usage.")
                print("Supported modes: video, image")
                return
            return
        elif sys.argv[1] == '--analyze-tokens':
            if len(sys.argv) >= 3:
                if sys.argv[2].endswith('.mp4') or sys.argv[2].endswith('.avi') or sys.argv[2].endswith('.mov'):
                    # Video analysis
                    video_path = sys.argv[2]
                    question = sys.argv[3] if len(sys.argv) > 3 else "What is happening in this video?"
                    max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else 16
                    main_token_analysis(video_path=video_path, question=question, max_frames=max_frames, model_path=model_path, max_pixels=max_pixels)
                else:
                    # Image analysis
                    image_path = sys.argv[2]
                    question = sys.argv[3] if len(sys.argv) > 3 else "Describe this image."
                    main_token_analysis(image_path=image_path, question=question, model_path=model_path, max_pixels=max_pixels)
            else:
                print("Usage: --analyze-tokens <file_path> [question] [max_frames_for_video]")
                print("Examples:")
                print("  python real_qwen_attention_extractor.py --analyze-tokens /path/to/video.mp4 'What happens?' 16")
                print("  python real_qwen_attention_extractor.py --analyze-tokens /path/to/image.jpg 'Describe this.'")
                return
            return
        elif sys.argv[1] == '--help':
            print("Usage:")
            print("  python attention_pattern.py --video <video_path> <question> [max_frames] [--all-layers] [--output-dir <dir>] [--model-path <path>] [--max-pixels <num>]")
            print("  python attention_pattern.py --images <image_dir> <question> [max_images] [--output-dir <dir>] [--model-path <path>] [--max-pixels <num>]")
            print("  python attention_pattern.py --image <image_path> <question> [--output-dir <dir>] [--model-path <path>] [--max-pixels <num>]")
            print("  python attention_pattern.py --all-heads <layer_num> <mode> [args...] [--output-dir <dir>] [--model-path <path>] [--max-pixels <num>]")
            print("")
            print("Options:")
            print("  --output-dir <dir>   Custom output directory (default: visualize/attention_pattern/attention_map/long)")
            print("  --model-path <path>  Custom model path (default: Qwen/Qwen2.5-VL-7B-Instruct)")
            print("  --max-pixels <num>   Maximum pixels per image (default: 50176)")
            print("")
            print("Standard Examples:")
            print("  python attention_pattern.py --video video.mp4 'What formulas are shown?' 100")
            print("  python attention_pattern.py --video video.mp4 'What formulas are shown?' 100 --all-layers")
            print("  python attention_pattern.py --images /path/to/images/ 'Describe these images' 8")
            print("  python attention_pattern.py --image /path/to/image.jpg 'Describe this image'")
            print("")
            print("All-Heads Analysis Examples:")
            print("  python attention_pattern.py --all-heads 14 video /path/to/video.mp4 'Question?'")
            print("  python attention_pattern.py --all-heads 14 image /path/to/image.jpg 'Question?'")
            print("")
            print("New Feature:")
            print("  --all-layers: Analyze ALL 28 layers (all 28 heads per layer) instead of just 4 selected layers")
            print("")
            print("Features:")
            print("  - Uses log-scaled UCSD colormap (Navy→Blue→Yellow→Gold) for attention visualization")
            print("  - Each layer shows all 28 attention heads in a 4x7 grid layout")
            print("  - Standard Qwen2.5-VL processing with configurable max_pixels")
            print("  - --all-heads: Shows ALL attention heads from a specific layer (0-27)")
            print("  - --all-layers: Shows representative heads from ALL layers")
            print("  - Real attention map extraction with detailed statistics")
            return
    
    # Default: show help
    print("Please specify a mode. Use --help for usage information.")
    print("Available modes: --video, --images, --image, --analyze-tokens, --all-heads")

if __name__ == "__main__":
    main()