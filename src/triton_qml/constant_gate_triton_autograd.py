import torch
from torch import Tensor
import triton
import triton.language as tl
from torch.autograd import Function
from triton_qml.gate_triton_kernel import (
    apply_diagonal_gate_triton, functional_apply_gate_triton, 
    apply_cz_triton, apply_cnot_triton, apply_swap_triton, apply_ccx_triton, 
    functional_apply_pauli_x_string_triton, functional_apply_pauli_z_string_triton
)

class TritonGateAutogradCZ(Function):
    @staticmethod
    def forward(ctx, state_vec, n_qubits, control_qubit, target_qubit):
        ctx.n_qubits = n_qubits
        ctx.control_qubit = control_qubit
        ctx.target_qubit = target_qubit
        return apply_cz_triton(state_vec, n_qubits, control_qubit, target_qubit)

    @staticmethod
    def backward(ctx, grad_output):
        grad_state_vec = apply_cz_triton(
            grad_output.contiguous(), # backwardではcontiguousにしておくのが安全
            ctx.n_qubits, 
            ctx.control_qubit, 
            ctx.target_qubit
        )        
        # forwardの入力 (state_vec, n_qubits, control, target) に対応する勾配を返す
        return grad_state_vec, None, None, None

class TritonGateAutogradCNOT(Function):
    @staticmethod
    def forward(ctx, state_vec, n_qubits, control_qubit, target_qubit):
        ctx.n_qubits = n_qubits
        ctx.control_qubit = control_qubit
        ctx.target_qubit = target_qubit
        return apply_cnot_triton(state_vec, n_qubits, control_qubit, target_qubit)

    @staticmethod
    def backward(ctx, grad_output):
        grad_state_vec = apply_cnot_triton(
            grad_output.contiguous(), 
            ctx.n_qubits, 
            ctx.control_qubit, 
            ctx.target_qubit
        )        
        # forwardの入力 (state_vec, n_qubits, control, target) に対応する勾配を返す
        return grad_state_vec, None, None, None

class TritonGateAutogradSWAP(Function):
    @staticmethod
    def forward(ctx, state_vec, n_qubits, target_qubit1, target_qubit2):
        ctx.n_qubits = n_qubits
        ctx.target_qubit1 = target_qubit1
        ctx.target_qubit2 = target_qubit2
        return apply_swap_triton(state_vec, n_qubits, target_qubit1, target_qubit2)

    @staticmethod
    def backward(ctx, grad_output):
        grad_state_vec = apply_swap_triton(
            grad_output.contiguous(), 
            ctx.n_qubits, 
            ctx.target_qubit1, 
            ctx.target_qubit2
        )        
        # forwardの入力 (state_vec, n_qubits, control, target) に対応する勾配を返す
        return grad_state_vec, None, None, None

class TritonGateAutogradCCX(Function):
    @staticmethod
    def forward(ctx, state_vec, control_qubit1, control_qubit2, target_qubit, n_qubits):
        ctx.n_qubits = n_qubits
        ctx.control_qubit1 = control_qubit1
        ctx.control_qubit2 = control_qubit2
        ctx.target_qubit = target_qubit
        return apply_ccx_triton(state_vec, control_qubit1, control_qubit2, target_qubit, n_qubits)

    @staticmethod
    def backward(ctx, grad_output):
        grad_state_vec = apply_ccx_triton(
            grad_output.contiguous(), 
            ctx.control_qubit1, 
            ctx.control_qubit2, 
            ctx.target_qubit, 
            ctx.n_qubits
        )        
        return grad_state_vec, None, None, None, None

class TritonGateAutogradConstantDense(Function):
    @staticmethod
    def forward(ctx, state_vec: Tensor, U: Tensor, n_qubits: int, target_qubit: int):
        ctx.save_for_backward(U)
        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit
        
        return functional_apply_gate_triton(state_vec, U, n_qubits, target_qubit)

    @staticmethod
    def backward(ctx, grad_output: Tensor | None):
        U, = ctx.saved_tensors
        U_dagger = U.conj().transpose(-2, -1)
        
        grad_state_vec = functional_apply_gate_triton(
            grad_output.contiguous(),
            U_dagger, 
            ctx.n_qubits, 
            ctx.target_qubit
        )
        # forwardの入力 (state_vec, U, n_qubits, target) に対応する勾配
        return grad_state_vec, None, None, None

class TritonGateAutogradDiagonalConstant(Function):
    @staticmethod
    def forward(ctx, state_vec, diag_vec, n_qubits, target_qubit):
        # backwardで使うために対角ベクトルを保存
        ctx.save_for_backward(diag_vec)
        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit
        return apply_diagonal_gate_triton(state_vec, diag_vec, n_qubits, target_qubit)

    @staticmethod
    def backward(ctx, grad_output):
        diag_vec, = ctx.saved_tensors
        diag_vec_dagger = diag_vec.conj()
        grad_state_vec = apply_diagonal_gate_triton(
            grad_output.contiguous(),
            diag_vec_dagger,
            ctx.n_qubits,
            ctx.target_qubit
        )
        return grad_state_vec, None, None, None

class TritonGateAutogradMultiX(Function):
    @staticmethod
    def forward(ctx, state_vec, x_mask: int, n_qubits: int):
        # 複数Xゲートを一括適用する
        output_vec = functional_apply_pauli_x_string_triton(state_vec, n_qubits, x_mask)
        ctx.x_mask = x_mask
        ctx.n_qubits = n_qubits
        return output_vec

    @staticmethod
    def backward(ctx, grad_output):
        # X_dagger = X
        grad_state_vec = functional_apply_pauli_x_string_triton(
            grad_output.contiguous(), ctx.n_qubits, ctx.x_mask
        )
        return grad_state_vec, None, None

class TritonGateAutogradMultiZ(Function):
    @staticmethod
    def forward(ctx, state_vec, z_mask: int, n_qubits: int):
        # 複数Zゲートを一括適用する
        output_vec = functional_apply_pauli_z_string_triton(state_vec, n_qubits, z_mask)
        ctx.z_mask = z_mask
        ctx.n_qubits = n_qubits
        return output_vec

    @staticmethod
    def backward(ctx, grad_output):
        # Z_dagger = Z
        grad_state_vec = functional_apply_pauli_z_string_triton(
            grad_output.contiguous(), ctx.n_qubits, ctx.z_mask
        )
        return grad_state_vec, None, None

class TritonGateAutogradMultiY(Function):
    @staticmethod
    def forward(ctx, state_vec, y_mask: int, n_qubits: int):
        # 複数Yゲートを一括適用する
        y_count = bin(y_mask).count('1')            
        ctx.y_mask = y_mask
        ctx.n_qubits = n_qubits
        ctx.y_count = y_count
                
        intermediate_state = functional_apply_pauli_z_string_triton(state_vec, n_qubits, y_mask, in_place=False)
        intermediate_state = functional_apply_pauli_x_string_triton(intermediate_state, n_qubits, y_mask, in_place=True)

        rem = y_count & 3
        if rem == 0: # * 1
            output_vec = intermediate_state
        elif rem == 1: # * i
            output_vec = torch.complex(-intermediate_state.imag, intermediate_state.real)
        elif rem == 2: # * -1
            output_vec = -intermediate_state
        else: # rem == 3, * -i
            output_vec = torch.complex(intermediate_state.imag, -intermediate_state.real)

        return output_vec

    @staticmethod
    def backward(ctx, grad_output):
        y_mask = ctx.y_mask
        n_qubits = ctx.n_qubits
        y_count = ctx.y_count
        # Y=Y^dagger        
        grad_intermediate = functional_apply_pauli_z_string_triton(grad_output.contiguous(), n_qubits, y_mask, in_place=False)
        grad_intermediate = functional_apply_pauli_x_string_triton(grad_intermediate, n_qubits, y_mask, in_place=True)

        rem = y_count & 3
        if rem == 0:
            grad_state_vec = grad_intermediate
        elif rem == 1:
            grad_state_vec = torch.complex(-grad_intermediate.imag, grad_intermediate.real)
        elif rem == 2:
            grad_state_vec = -grad_intermediate
        else: # rem == 3
            grad_state_vec = torch.complex(grad_intermediate.imag, -grad_intermediate.real)
        
        return grad_state_vec, None, None
