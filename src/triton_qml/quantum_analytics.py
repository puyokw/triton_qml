import torch
from torch import Tensor

def inner_product(state_vec1: Tensor, state_vec2: Tensor) -> Tensor:
    return torch.einsum("bi,bi->b", state_vec1.conj(), state_vec2)

def fidelity(state_vec1: Tensor, state_vec2: Tensor) -> Tensor:
    inner_prod = inner_product(state_vec1, state_vec2)
    return (inner_prod.abs() ** 2).real