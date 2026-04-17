from functorch.dim import cat
import torch
import torch_npu

torch_npu.npu_grouped_matmul()


# npu_grouped_matmul 
import torch
from torch.autograd import Function

# 0. backward of MatMul
# C = A @ B 
# C[i, j] = A[i, :] (dot) B[:, j]
# So, given dC/dL[i, j]
# dA = ∂L / ∂A    # shape (M, K)
# dB = ∂L / ∂B    # shape (K, N)


# 1. backward of simple matmul
class DemoGMM_0(Function):
    @staticmethod
    def forward(ctx, x0, x1, w0, w1):
        """
        Args:
            x0:  [a part of total_tokens, k]            permuted input features for expert 0
            x1:  [the other part of total_tokens, k]    permuted input features for expert 1
            w0:  [k, n]                                 weight for expert 0
            w1:  [k, n]                                 weight for expert 1
            
        Returns:
            out: [total_tokens, n]   output after expert computation
        """
        # Save for backward
        ctx.save_for_backward(x0, x1, w0, w1) 

        # Forward matmuls
        o0 = x0 @ w0                   # [w1, n]
        o1 = x0 @ w1                   # [w2, n]
        
        return cat([o0, o1], dim=0)  # [total_tokens, n]

    @staticmethod
    def backward(ctx, grad_out):
        x0, x1, w0, w1 = ctx.saved_tensors
        
        # Split incoming gradient by expert
        go0 = grad_out.index_select(0, idx0)   # [w1, n]
        go1 = grad_out.index_select(0, idx1)   # [w2, n]
        
        # Recompute inputs for each expert (they were saved, but we retrieve them)
        x0 = x.index_select(0, idx0)
        x1 = x.index_select(0, idx1)
        
        # Weight gradients
        grad_w0 = x0.t() @ go0
        grad_w1 = x1.t() @ go1
        
        # Input gradients per expert
        grad_x0 = go0 @ w0.t()
        grad_x1 = go1 @ w1.t()
        
        # Scatter input gradient back to the full input tensor
        grad_x = torch.zeros_like(x)
        grad_x.scatter_(0, idx0.unsqueeze(1).expand(-1, grad_x0.shape[1]), grad_x0)
        grad_x.scatter_(0, idx1.unsqueeze(1).expand(-1, grad_x1.shape[1]), grad_x1)
        
        # Return gradients for all forward arguments (None for indices)
        return grad_x, grad_w0, grad_w1, None, None


# backward npu_grouped_matmul
