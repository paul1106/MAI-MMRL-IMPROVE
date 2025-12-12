"""
EDoRA: Efficient Weight-Decomposed Low-Rank Adaptation

Based on paper: "EDORA: Efficient Weight-Decomposed Low-Rank Adaptation via 
Singular Value Decomposition" (arXiv:2501.12067v1)

Key idea:
- Decompose weights into magnitude (m) and direction (D)
- Use SVD to initialize frozen low-rank matrices A, B
- Only train small matrix R (rank x rank) and magnitude vector m
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EDoRALinear(nn.Module):
    """
    EDoRA Linear Layer
    
    Replaces standard nn.Linear with parameter-efficient version:
    W' = m * (B @ R @ A) / ||B @ R @ A||_c
    
    Where:
    - m: trainable magnitude vector (out_features,)
    - R: trainable small matrix (rank, rank)
    - A, B: frozen SVD-initialized matrices
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        rank: Rank for low-rank decomposition (default: 16)
        bias: Whether to include bias (default: True)
    """
    
    def __init__(self, in_features, out_features, rank=16, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        
        # Initialize pre-trained weight W0 (random initialization)
        W0 = torch.randn(out_features, in_features) * 0.02
        
        # Step 1: Decompose into magnitude and direction
        # m: magnitude vector (out_features,)
        # D: directional matrix (out_features, in_features)
        m = W0.norm(p=2, dim=1)  # L2 norm along each row
        D = W0 / (m.unsqueeze(1) + 1e-8)  # Normalized direction
        
        # Step 2: SVD decomposition of direction matrix
        # D = U @ S @ Vt
        U, S, Vt = torch.linalg.svd(D, full_matrices=False)
        
        # Step 3: Initialize frozen matrices A and B
        # A = top-r right singular vectors
        # B = top-r left singular vectors @ top-r singular values
        rank = min(rank, min(out_features, in_features))  # Ensure rank is valid
        
        self.register_buffer('A', Vt[:rank, :])  # (rank, in_features) - FROZEN
        self.register_buffer('B', U[:, :rank] @ torch.diag(S[:rank]))  # (out_features, rank) - FROZEN
        
        # Step 4: Trainable parameters
        self.R = nn.Parameter(torch.randn(rank, rank) * 0.02)  # (rank, rank) - TRAINABLE
        self.m = nn.Parameter(m.clone())  # (out_features,) - TRAINABLE
        
        # Bias (optional)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x):
        """
        Forward pass: W' = m * (B @ R @ A) / ||B @ R @ A||_c
        
        Args:
            x: Input tensor (..., in_features)
        
        Returns:
            Output tensor (..., out_features)
        """
        # Compute B @ R @ A
        BRA = self.B @ self.R @ self.A  # (out_features, in_features)
        
        # Normalize by column-wise L2 norm
        BRA_norm = BRA.norm(p=2, dim=1, keepdim=True) + 1e-8  # (out_features, 1)
        
        # Apply magnitude scaling
        W_prime = self.m.unsqueeze(1) * (BRA / BRA_norm)  # (out_features, in_features)
        
        # Linear transformation
        return F.linear(x, W_prime, self.bias)
    
    def extra_repr(self):
        """String representation for printing"""
        return f'in_features={self.in_features}, out_features={self.out_features}, rank={self.rank}, bias={self.bias is not None}'
    
    @property
    def trainable_parameters(self):
        """Return number of trainable parameters"""
        params = self.rank * self.rank + self.out_features  # R + m
        if self.bias is not None:
            params += self.out_features
        return params
    
    @property
    def total_parameters(self):
        """Return total number of parameters (trainable + frozen)"""
        params = self.trainable_parameters
        params += self.rank * self.in_features  # A (frozen)
        params += self.out_features * self.rank  # B (frozen)
        return params


def convert_linear_to_edora(module, rank=16, target_modules=None):
    """
    Recursively convert nn.Linear layers to EDoRALinear
    
    Args:
        module: PyTorch module to convert
        rank: Rank for EDoRA decomposition
        target_modules: List of module names to convert (None = convert all Linear)
    
    Returns:
        Modified module
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            if target_modules is None or name in target_modules:
                # Replace Linear with EDoRA
                edora_layer = EDoRALinear(
                    child.in_features,
                    child.out_features,
                    rank=rank,
                    bias=child.bias is not None
                )
                setattr(module, name, edora_layer)
        else:
            # Recursively convert child modules
            convert_linear_to_edora(child, rank, target_modules)
    
    return module
