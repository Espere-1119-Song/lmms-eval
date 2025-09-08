#!/usr/bin/env python3
"""
Test script for NSA components extraction
"""

import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from nsa.nsa import nsa_func

def test_nsa_components():
    """Test NSA function with return_components=True"""
    
    # Create sample tensors
    B, M, H, D = 1, 100, 8, 64  # batch, seq_len, heads, dim
    N, G = 100, 1  # key seq_len, groups
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    q = torch.randn(B, M, H, D, device=device)
    k = torch.randn(B, N, G, D, device=device) 
    v = torch.randn(B, N, G, D, device=device)
    
    # Gate tensors
    g_cmp = torch.randn(B, M, H, device=device)
    g_slc = torch.randn(B, M, H, device=device) 
    g_swa = torch.randn(B, M, H, device=device)
    
    print("Testing NSA function with return_components=False (normal mode)...")
    
    # Normal mode - should return only output
    output_normal = nsa_func(
        q, k, v, g_cmp, g_slc, g_swa,
        block_count=16, block_size=64, window_size=32,
        return_components=False
    )
    
    print(f"Normal mode output shape: {output_normal.shape}")
    print(f"Output type: {type(output_normal)}")
    
    print("\nTesting NSA function with return_components=True (visualization mode)...")
    
    # Visualization mode - should return output and components
    result = nsa_func(
        q, k, v, g_cmp, g_slc, g_swa,
        block_count=16, block_size=64, window_size=32,
        return_components=True
    )
    
    if isinstance(result, tuple):
        output, components = result
        print(f"Visualization mode output shape: {output.shape}")
        print(f"Components keys: {list(components.keys())}")
        
        for comp_name, comp_tensor in components.items():
            print(f"  {comp_name}: shape {comp_tensor.shape}, type {type(comp_tensor)}")
            
        # Verify outputs are the same
        print(f"\nOutputs match: {torch.allclose(output_normal, output, rtol=1e-5)}")
        
    else:
        print("ERROR: Expected tuple output in visualization mode")
        
    print("\n✅ NSA components test completed!")

if __name__ == "__main__":
    test_nsa_components()