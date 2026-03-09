import torch
from torch import Tensor
from torch.autograd import Function

from triton_qml.utils_kernel import calc_exp_val_triton, calc_exp_val_bwd_triton

def get_block_and_warp_size(n_qubits):
    block_size = 1024
    warp_size = 4 if n_qubits<=10 else 16
    return block_size, warp_size

def _get_complex_dtype(tensor: Tensor) -> torch.dtype:
    """入力テンソルの実数dtypeに基づいて、対応する複素数dtypeを返す"""
    if tensor.dtype == torch.float32:
        return torch.complex64
    elif tensor.dtype == torch.float64:
        return torch.complex128
    else:
        # 既に複素数の場合など
        return tensor.dtype

def save_state_for_backward(ctx, state_vec, *other_tensors, memory_save_mode: bool):
    """
    autograd.Functionのbackwardで使うために、メモリ節約戦略に応じてテンソルを保存する。

    Args:
        ctx: autograd.Functionのコンテキストオブジェクト。
        state_vec (torch.Tensor): メモリ節約の対象となる state_vector。
        *other_tensors: state_vec以外に保存するテンソル (U, thetaなど)。これらは変換されない。
        memory_save_mode (bool): メモリ節約モードが有効かどうかのフラグ。
    """
    ctx.memory_save_activated = False

    if memory_save_mode and state_vec.dtype == torch.complex64:
        # float32 -> bfloat16 で保存
        state_vec_to_save = torch.view_as_real(state_vec).to(torch.bfloat16)
        ctx.saved_dtype = torch.bfloat16
        ctx.memory_save_activated = True
    elif memory_save_mode and state_vec.dtype == torch.complex128:
        # float64 -> float32 で保存
        state_vec_to_save = state_vec.to(torch.complex64)
        ctx.saved_dtype = torch.complex64
        ctx.memory_save_activated = True
    else:
        state_vec_to_save = state_vec

    ctx.save_for_backward(state_vec_to_save, *other_tensors)

def load_state_from_backward(ctx):
    """
    save_state_for_backwardで保存されたテンソルを、元のデータ型に復元して読み込む。

    Args:
        ctx: autograd.Functionのコンテキストオブジェクト。

    Returns:
        Tuple[torch.Tensor, ...]: 復元された (state_vec, *other_tensors)。
    """
    saved_tensors = ctx.saved_tensors
    state_vec_saved = saved_tensors[0]
    other_tensors = saved_tensors[1:]

    if ctx.memory_save_activated and ctx.saved_dtype == torch.bfloat16:
        # bfloat16 -> float32 -> complex64 に復元
        state_vec = torch.view_as_complex(state_vec_saved.to(torch.float32))
    elif ctx.memory_save_activated and ctx.saved_dtype == torch.complex64:
        # complex64 -> complex128 に復元
        state_vec = state_vec_saved.to(torch.complex128)
    else:
        state_vec = state_vec_saved

    return state_vec, *other_tensors

class TritonCalExpValAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec, x_mask: int, z_mask: int, y_count: int, n_qubits: int, memory_save_mode: bool):
        ctx.x_mask = x_mask
        ctx.z_mask = z_mask
        ctx.n_qubits = n_qubits
        ctx.y_count = y_count
        save_state_for_backward(ctx, state_vec, memory_save_mode=memory_save_mode)

        ret = calc_exp_val_triton(state_vec, n_qubits, x_mask, z_mask, y_count)
        return ret

    @staticmethod
    def backward(ctx, grad_output):
        x_mask = ctx.x_mask
        z_mask = ctx.z_mask
        n_qubits = ctx.n_qubits
        y_count = ctx.y_count
        state_vec, = load_state_from_backward(ctx)

        grad_state_vec = calc_exp_val_bwd_triton(state_vec, grad_output, n_qubits, x_mask, z_mask, y_count)
        return grad_state_vec, None, None, None, None, None
