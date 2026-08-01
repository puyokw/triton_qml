import torch
from torch import Tensor
import triton
import triton.language as tl
from torch.autograd import Function
from triton_qml.gate_triton_kernel import apply_diagonal_gate_triton, functional_apply_gate_triton
from triton_qml.utils_autograd import _get_complex_dtype, save_state_for_backward, load_state_from_backward
from triton_qml.fusion_gate_triton_backward_kernel import get_single_qubit_gate_backward

def _create_Rx_matrix(theta: Tensor) -> Tensor:
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2).unsqueeze(-1).unsqueeze(-1)
    s = torch.sin(theta / 2).unsqueeze(-1).unsqueeze(-1)
    I = torch.eye(2, device=theta.device, dtype=complex_dtype)
    X = torch.tensor([[0, 1], [1, 0]], device=theta.device, dtype=complex_dtype)
    mat = c * I - 1j * s * X
    return mat.squeeze(0) if theta.ndim == 0 else mat

def _create_Ry_matrix(theta: Tensor) -> Tensor:
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2).unsqueeze(-1)
    s = torch.sin(theta / 2).unsqueeze(-1)
    row1 = torch.cat([c, -s], dim=-1)
    row2 = torch.cat([s, c], dim=-1)
    mat = torch.stack([row1, row2], dim=-2)
    return mat.to(complex_dtype)

def _create_Rz_matrix(theta: Tensor) -> Tensor:
    complex_dtype = _get_complex_dtype(theta)
    diag0 = torch.exp(-0.5j * theta)
    diag1 = torch.exp(0.5j * theta)
    if theta.ndim == 0:
        zeros = torch.zeros_like(diag0)
        Rz_mat = torch.stack([diag0, zeros, zeros, diag1]).view(2, 2)
    else:
        diag_vec = torch.stack([diag0, diag1], dim=-1)
        Rz_mat = torch.diag_embed(diag_vec)
    return Rz_mat.to(complex_dtype)

def _create_Rxx_matrix(theta: Tensor) -> Tensor:
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2).unsqueeze(-1).unsqueeze(-1)
    s = torch.sin(theta / 2).unsqueeze(-1).unsqueeze(-1)
    I = torch.eye(4, device=theta.device, dtype=complex_dtype)
    X = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], device=theta.device, dtype=complex_dtype)
    mat = c * I - 1j * s * X
    return mat.squeeze(0) if theta.ndim == 0 else mat

def _create_Ryy_matrix(theta: Tensor) -> Tensor:
    '''
    cos(t/2)II-i sin(t/2)YY = 
    [[ c,  0,  0,is], 
     [ 0,  c,-is, 0],
     [ 0,-is,  c, 0],
     [is,  0,  0, c]]
    '''
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2).unsqueeze(-1)
    s = torch.sin(theta / 2).unsqueeze(-1)
    zeros = torch.zeros_like(c)
    row1 = torch.cat([c, zeros, zeros, s*1.j], dim=-1)
    row2 = torch.cat([zeros, c, -s*1.j, zeros], dim=-1)
    row3 = torch.cat([zeros, -s*1.j, c, zeros], dim=-1)
    row4 = torch.cat([s*1.j, zeros, zeros, c], dim=-1)
    mat = torch.stack([row1, row2, row3, row4], dim=-2)
    return mat.to(complex_dtype)

def _create_Rzz_matrix(theta: Tensor) -> Tensor:
    '''
    cos(t/2)II-i sin(t/2)ZZ = 
    [[c-is, 0, 0, 0], 
     [0, c+is, 0, 0],
     [0, 0, c+is, 0],
     [0, 0, 0, c-is]]
    '''
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    diag_vec = torch.stack([c-1.j*s, c+1.j*s, c+1.j*s, c-1.j*s], dim=-1)
    mat = torch.diag_embed(diag_vec)
    return mat.to(complex_dtype)

'''
def _create_Rz_diag_vec(theta: Tensor) -> Tensor:
    diag0 = torch.exp(-0.5j * theta)
    diag1 = torch.exp(0.5j * theta)
    return torch.stack([diag0, diag1], dim=-1)
'''
def _calculate_dU_dtheta_rx(theta: Tensor):
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2).unsqueeze(-1)
    s = torch.sin(theta / 2).unsqueeze(-1)
    row1 = torch.cat([-s, -1.0j * c], dim=-1)
    row2 = torch.cat([-1.0j * c, -s], dim=-1)
    dU_dtheta = 0.5 * torch.stack([row1, row2], dim=-2)
    return dU_dtheta.to(complex_dtype)

def _calculate_dU_dtheta_ry(theta: Tensor):
    complex_dtype = _get_complex_dtype(theta)
    c = torch.cos(theta / 2).unsqueeze(-1)
    s = torch.sin(theta / 2).unsqueeze(-1)
    row1 = torch.cat([-s, -c], dim=-1)
    row2 = torch.cat([c, -s], dim=-1)
    dU_dtheta = 0.5 * torch.stack([row1, row2], dim=-2)
    return dU_dtheta.to(complex_dtype)

def _calculate_dU_dtheta_rz(theta: Tensor) -> Tensor:
    complex_dtype = _get_complex_dtype(theta)
    # Rz(theta) = [[torch.exp(-0.5j * theta), 0], [0, torch.exp(0.5j * theta)]]
    # d(Rz)/d(theta) = [[-0.5j * torch.exp(-0.5j * theta), 0], [0, 0.5j * torch.exp(0.5j * theta)]]
    d_diag0_d_theta = -0.5j * torch.exp(-0.5j * theta)
    d_diag1_d_theta = 0.5j * torch.exp(0.5j * theta)
    if theta.ndim == 0:
        zeros = torch.zeros_like(d_diag0_d_theta)
        dU_dtheta = torch.stack([d_diag0_d_theta, zeros, zeros, d_diag1_d_theta]).view(2, 2)
    else:
        d_diag_vec = torch.stack([d_diag0_d_theta, d_diag1_d_theta], dim=-1)
        dU_dtheta = torch.diag_embed(d_diag_vec)
    return dU_dtheta.to(complex_dtype)

'''
def _calculate_d_diag_d_theta_rz(theta: Tensor) -> tuple[Tensor, Tensor]:
    d_diag0_d_theta = -0.5j * torch.exp(-0.5j * theta)
    d_diag1_d_theta = 0.5j * torch.exp(0.5j * theta)
    return d_diag0_d_theta, d_diag1_d_theta
'''

'''
# ヘルパー関数や辞書を定義
GATE_NAME_TO_ID = {
    'rx': 0,
    'ry': 1,
    'rz': 2,
}
'''

GATE_MATRIX_BUILDERS = {
    'rx': _create_Rx_matrix,
    'ry': _create_Ry_matrix,
    'rz': _create_Rz_matrix,
    'rxx': _create_Rxx_matrix,
    'ryy': _create_Ryy_matrix,
    'rzz': _create_Rzz_matrix,
}

GATE_DERIVATIVES = {
    'rx': _calculate_dU_dtheta_rx, # d(Rx)/d(theta)を計算するヘルパー
    'ry': _calculate_dU_dtheta_ry, # d(Ry)/d(theta)を計算するヘルパー
    'rz': _calculate_dU_dtheta_rz, # d(Rz)/d(theta)を計算するヘルパー
}

class TritonSingleQubitRotationGateAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec, gate_str, theta, target_qubit, n_qubits, memory_save_mode):
        U = GATE_MATRIX_BUILDERS[gate_str](theta)
        save_state_for_backward(ctx, state_vec, U, theta, memory_save_mode=memory_save_mode)
        # ctx.original_dtype = state_vec.dtype
        # ctx.memory_save = memory_save_mode
        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit
        ctx.gate_str = gate_str
        output_vec = functional_apply_gate_triton(state_vec, U, n_qubits, target_qubit)
        return output_vec

    @staticmethod
    def backward(ctx, grad_output):
        state_vec, U, theta = load_state_from_backward(ctx)
        n_qubits = ctx.n_qubits
        target_qubit = ctx.target_qubit
        gate_str = ctx.gate_str

        # U_dagger = U.conj().transpose(-2, -1)
        U = U.contiguous()
        grad_output_contiguous = grad_output.contiguous()
        dU_dtheta = GATE_DERIVATIVES[gate_str](theta)

        grad_state_vec, grad_theta = get_single_qubit_gate_backward(state_vec, grad_output_contiguous,
                                       U, dU_dtheta, n_qubits, target_qubit)
        '''
        if False:
            # 1. 入力state_vecに関する勾配を計算する
            U_dagger = U.conj().transpose(-2, -1)
            grad_output_contiguous = grad_output.contiguous()
            grad_state_vec = functional_apply_gate_triton(grad_output_contiguous, U_dagger, n_qubits, target_qubit)
            
            dU_dtheta = GATE_DERIVATIVES[gate_str](theta)
            vec_prime = functional_apply_gate_triton(state_vec, dU_dtheta, n_qubits, target_qubit)
            # <grad_output|vec_prime> の内積を計算
            # (A*B).sum() は torch.vdot(A.flatten(), B.flatten()) と同じ
            if grad_output.ndim > 1 and vec_prime.ndim > 1:
                # バッチ処理の場合
                grad_theta = torch.sum(grad_output.conj() * vec_prime, dim=1).real
            else:
                # バッチなしの場合
                grad_theta = torch.sum(grad_output.conj() * vec_prime).real
            #print("correct grad:", grad_theta)
        '''
        # forwardの入力 (state_vec, U, n_qubits, target_qubit) に対応する勾配を返す
        return grad_state_vec, None, grad_theta, None, None, None

class TritonGateAutogradRz(Function):
    @staticmethod
    def forward(ctx, state_vec, theta, n_qubits, target_qubit, memory_save_mode):
        # backwardで使うため、入力とパラメータを保存
        # Uはthetaから再計算できるので、保存不要でメモリ効率が良い
        save_state_for_backward(ctx, state_vec, theta, memory_save_mode=memory_save_mode)
        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit

        # diag_vec = _create_Rz_matrix_diag_vec(theta)
        diag0 = torch.exp(-0.5j * theta)
        diag1 = torch.exp(0.5j * theta)
        diag_vec = torch.stack([diag0, diag1], dim=-1)
        return apply_diagonal_gate_triton(state_vec, diag_vec, n_qubits, target_qubit)

    @staticmethod
    def backward(ctx, grad_output):
        state_vec, theta = load_state_from_backward(ctx)
        # state_vec_saved, theta = ctx.saved_tensors
        n_qubits = ctx.n_qubits
        target_qubit = ctx.target_qubit

        # diag_vec = _create_Rz_matrix_diag_vec(theta)
        diag0 = torch.exp(-0.5j * theta)
        diag1 = torch.exp(0.5j * theta)
        diag_vec = torch.stack([diag0, diag1], dim=-1)

        diag_vec_dagger = diag_vec.conj()
        grad_state_vec = apply_diagonal_gate_triton(
            grad_output.contiguous(), diag_vec_dagger, n_qubits, target_qubit
        )

        # --- 2. grad_theta の計算 (Chain Rule) ---
        # d(loss)/d(diag_i) = grad_output_i * state_vec_i.conj()
        # マスクを使って、target_qubitが0と1の要素を分離
        all_indices = torch.arange(2**n_qubits, device=state_vec.device)
        mask1 = ((all_indices >> target_qubit) & 1) == 1
        mask0 = ~mask1

        # d(loss)/d(diag0) と d(loss)/d(diag1) を計算
        #grad_diag0 = torch.sum(grad_output[:, mask0] * state_vec[:, mask0].conj())
        #grad_diag1 = torch.sum(grad_output[:, mask1] * state_vec[:, mask1].conj())
        grad_diag0 = torch.einsum('bi,bi->b', grad_output[:, mask0], state_vec[:, mask0].conj())
        grad_diag1 = torch.einsum('bi,bi->b', grad_output[:, mask1], state_vec[:, mask1].conj())

        # d(diag_i)/d(theta) を計算
        #d_diag0_d_theta, d_diag1_d_theta = _calculate_dU_dtheta_rz(theta)
        d_diag0_d_theta = -0.5j * diag0 # torch.exp(-0.5j * theta)
        d_diag1_d_theta = 0.5j * diag1 # torch.exp(0.5j * theta)
        # 全てを結合
        grad_theta = (grad_diag0.conj() * d_diag0_d_theta + grad_diag1.conj() * d_diag1_d_theta).real

        # forward入力 (state_vec, theta, ...) に対応
        return grad_state_vec, grad_theta, None, None, None


