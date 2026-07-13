from torch.autograd import Function
import torch
from torch import Tensor
from triton_qml.gate_triton_kernel import functional_apply_gate_triton
from triton_qml.fusion_gate_triton_kernel import (
    functional_apply_n_single_qubit_gate_sequence_with_matrix_triton, 
    apply_fused_cz_triton, apply_fused_cnot_triton, 
    # functional_apply_fused_two_qubit_block_triton, 
    functional_apply_fused_three_qubit_block_triton
)
from triton_qml.gate_triton_autograd import GATE_MATRIX_BUILDERS, GATE_DERIVATIVES
from triton_qml.utils_autograd import _get_complex_dtype, save_state_for_backward, load_state_from_backward
from triton_qml.fusion_gate_triton_backward_kernel import (
    get_n_single_qubit_gate_sequence_backward_v2
    # get_fused_two_qubit_block_backward_triton_v3, 
    # get_fused_three_qubit_block_backward_triton
)
from triton_qml.fusion_gate_1q_triton_kernel import functional_apply_n_1q_pauli_rotation_gate_sequence_triton, functional_apply_n_single_qubit_gate_sequence_triton 
from triton_qml.fusion_gate_1q_triton_backward_kernel import get_n_1q_pauli_rotation_gate_sequence_backward, get_n_single_qubit_gate_sequence_backward_triton
from triton_qml.fusion_gate_2q_triton_kernel import functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_2q_triton, functional_apply_fused_two_qubit_block_triton
from triton_qml.fusion_gate_2q_triton_backward_kernel import get_n_1q2q_pauli_rotation_gate_sequence_on_2q_backward, get_fused_two_qubit_block_backward_triton
from triton_qml.fusion_gate_3q_triton_kernel import functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_3q_triton, functional_apply_fused_three_qubit_block_triton
from triton_qml.fusion_gate_3q_triton_backward_kernel import get_n_1q2q_pauli_rotation_gate_sequence_on_3q_backward, get_fused_three_qubit_block_backward_triton
from triton_qml.fusion_gate_4q_triton_kernel import functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_4q_triton, functional_apply_fused_four_qubit_block_triton
from triton_qml.fusion_gate_4q_triton_backward_kernel import get_n_1q2q_pauli_rotation_gate_sequence_on_4q_backward, get_fused_four_qubit_block_backward_triton
from triton_qml.fusion_gate_5q_triton_kernel import functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_5q_triton
from triton_qml.fusion_gate_5q_triton_backward_kernel import get_n_1q2q_pauli_rotation_gate_sequence_on_5q_backward

class FusedCZLayerAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec, control_target_list, n_qubits):
        ctx.n_qubits = n_qubits
        cz_masks = [(1 << list_i[0]) | (1 << list_i[1]) for list_i in control_target_list]
        cz_masks_tensor = torch.tensor(cz_masks, dtype=torch.int64, device=state_vec.device)
        ctx.save_for_backward(cz_masks_tensor)
        return apply_fused_cz_triton(state_vec, cz_masks_tensor, n_qubits)

    @staticmethod
    def backward(ctx, grad_output):
        # CZ = CZ^\dagger
        n_qubits = ctx.n_qubits
        cz_masks_tensor, = ctx.saved_tensors
        grad_state_vec = apply_fused_cz_triton(
            grad_output.contiguous(), 
            cz_masks_tensor,
            n_qubits
        )
        return grad_state_vec, None, None

class FusedCNOTLayerAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec, control_list, target_list, n_qubits):
        control_masks = torch.tensor([(1 << c) for c in control_list], dtype=torch.int64, device=state_vec.device)
        target_masks = torch.tensor([(1 << t) for t in target_list], dtype=torch.int64, device=state_vec.device)
        ctx.n_qubits = n_qubits
        ctx.save_for_backward(control_masks, target_masks)
        return apply_fused_cnot_triton(state_vec, control_masks, target_masks, n_qubits)

    @staticmethod
    def backward(ctx, grad_output):
        n_qubits = ctx.n_qubits
        control_masks, target_masks = ctx.saved_tensors
        control_masks_reversed = torch.flip(control_masks, dims=[0])
        target_masks_reversed = torch.flip(target_masks, dims=[0])
        grad_state_vec = apply_fused_cnot_triton(
            grad_output.contiguous(), 
            control_masks_reversed, 
            target_masks_reversed, 
            n_qubits
        )
        # forwardの入力 (state_vec, control_list, target_list) に対応
        return grad_state_vec, None, None, None


class NConsecutive1QPauliRotationGatesAutograd(Function):
    """
    同一の1つのtarget_qubitに作用する「N個」の連続したsingle Pauli rotation gates
    角度と軸のみ保持
    """
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                gate_id_list: list[int], 
                target_qubit: int, n_qubits: int, memory_save_mode: bool, *gate_params: Tensor):

        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit
        ctx.gate_id_list = gate_id_list

        theta_list = [t for t in gate_params]

        # output_vec = state_vec.clone()
        output_vec = functional_apply_n_1q_pauli_rotation_gate_sequence_triton(state_vec, theta_list, gate_id_list, n_qubits, target_qubit, in_place=False)
        save_state_for_backward(ctx, output_vec, *gate_params, memory_save_mode=memory_save_mode)
        return output_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]

        n_qubits = ctx.n_qubits
        target_qubit = ctx.target_qubit
        gate_id_list = ctx.gate_id_list
        
        theta_list = [t for t in gate_params]
        final_grad_state_vec, grad_params = get_n_1q_pauli_rotation_gate_sequence_backward(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, target_qubit)
        return final_grad_state_vec, None, None, None, None, *grad_params

class NConsecutiveSingleQubitGatesAutograd(Function):
    """
    同一の1つのtarget_qubitに作用する「N個」の連続した単一量子ビットゲート
    ゲートの行列を保持
    -> PauliRotation + H, S, Sdag, T, Tdag, X, Y, Z, sqrtX, sqrtXdag
    """
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                gate_names: list[str], 
                n_qubits: int, target_qubit: int, memory_save_mode: bool, *gate_params: Tensor):

        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit
        ctx.gate_names = gate_names
        
        U_list = [GATE_MATRIX_BUILDERS[name](param) for name, param in zip(gate_names, gate_params)]
        
        # output_vec = state_vec.clone()
        output_vec = functional_apply_n_single_qubit_gate_sequence_with_matrix_triton(state_vec, U_list, n_qubits, target_qubit, in_place=False)
        save_state_for_backward(ctx, output_vec, *gate_params, memory_save_mode=memory_save_mode)
        return output_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]

        n_qubits = ctx.n_qubits
        target_qubit = ctx.target_qubit
        gate_names = ctx.gate_names
        
        U_list = [GATE_MATRIX_BUILDERS[name](param) for name, param in zip(gate_names, gate_params)]
        dU_dtheta_list = [GATE_DERIVATIVES[gate_name](gate_param) for gate_name, gate_param in zip(gate_names, gate_params)]
        final_grad_state_vec, grad_params = get_n_single_qubit_gate_sequence_backward_v2(final_state_vec, grad_output, U_list, dU_dtheta_list, n_qubits, target_qubit)
        return final_grad_state_vec, None, None, None, None, *grad_params


class NConsecutive1Q2QPauliRotationGatesAutograd(Function):
    """
    「N個」の連続した Pauli rotation gates
    Rx, Ry, Rz, Rxx, Ryy, Rzz
    """
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                gate_id_list: list[int], target_qubit_list: list[int | list[int]], sorted_unique_targets_list: list[int], 
                n_qubits: int, memory_save_mode: bool, *gate_params: Tensor):
        ctx.n_qubits = n_qubits
        # ctx.target_qubit = target_qubit_list
        ctx.sorted_unique_targets_list = sorted_unique_targets_list
        ctx.gate_id_list = gate_id_list
        
        theta_list = [t for t in gate_params]
        n_target_wires = len(sorted_unique_targets_list)
        if n_target_wires==2:
            smaller_target_qubit, larger_target_qubit = sorted_unique_targets_list
            output_vec = functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_2q_triton(state_vec, theta_list, gate_id_list, n_qubits, smaller_target_qubit, larger_target_qubit, in_place=False)
        elif n_target_wires==3:
            t1, t2, t3 = sorted_unique_targets_list
            output_vec = functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_3q_triton(state_vec, theta_list, gate_id_list, n_qubits, t1, t2, t3, in_place=False)
        elif n_target_wires==4:
            t1, t2, t3, t4 = sorted_unique_targets_list
            output_vec = functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_4q_triton(state_vec, theta_list, gate_id_list, n_qubits, t1, t2, t3, t4, in_place=False)
        # the compile time for n_target_wires==5 is too long
        # elif n_target_wires==5:
        #     t1, t2, t3, t4, t5 = sorted_unique_targets_list
        #     output_vec = functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_5q_triton(state_vec, theta_list, gate_id_list, n_qubits, t1, t2, t3, t4, t5, in_place=False)
        else:
            assert n_target_wires<=4, "targets must be <=4"
        # print(f"params: {theta_list}")
        save_state_for_backward(ctx, output_vec, *gate_params, memory_save_mode=memory_save_mode)
        return output_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]

        n_qubits = ctx.n_qubits
        sorted_unique_targets_list = ctx.sorted_unique_targets_list
        gate_id_list = ctx.gate_id_list
        theta_list = [t for t in gate_params]

        n_target_wires = len(sorted_unique_targets_list)
        if n_target_wires==2:
            smaller_target_qubit, larger_target_qubit = sorted_unique_targets_list
            final_grad_state_vec, grad_params = get_n_1q2q_pauli_rotation_gate_sequence_on_2q_backward(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, smaller_target_qubit, larger_target_qubit)
        elif n_target_wires==3:
            t1, t2, t3 = sorted_unique_targets_list
            final_grad_state_vec, grad_params = get_n_1q2q_pauli_rotation_gate_sequence_on_3q_backward(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, t1, t2, t3)
        elif n_target_wires==4:
            t1, t2, t3, t4 = sorted_unique_targets_list
            final_grad_state_vec, grad_params = get_n_1q2q_pauli_rotation_gate_sequence_on_4q_backward(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, t1, t2, t3, t4)
        # the compile time for n_target_wires==5 is too long
        # elif n_target_wires==5:
        #     t1, t2, t3, t4, t5 = sorted_unique_targets_list
        #     final_grad_state_vec, grad_params = get_n_1q2q_pauli_rotation_gate_sequence_on_5q_backward(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, t1, t2, t3, t4, t5)
        else:
            assert n_target_wires<=4, "targets must be <=4"
        # print(f"params: {theta_list}")
        return final_grad_state_vec, None, None, None, None, None, *grad_params

class FusedOneQubitBlockAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                gate_id_list: list[int], 
                target_qubit: int, 
                n_qubits: int, memory_save_mode: bool, *gate_params: Tensor):        
        ctx.n_qubits = n_qubits
        ctx.target_qubit = target_qubit
        ctx.gate_id_list = gate_id_list
        theta_list = [t for t in gate_params]
        output_state_vec = functional_apply_n_single_qubit_gate_sequence_triton(state_vec, theta_list, gate_id_list, n_qubits, target_qubit, in_place=False)
        save_state_for_backward(ctx, output_state_vec, *gate_params, memory_save_mode=memory_save_mode)
        return output_state_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]

        n_qubits = ctx.n_qubits
        gate_id_list = ctx.gate_id_list
        target_qubit = ctx.target_qubit
        theta_list = [t for t in gate_params]

        current_grad, grad_params = get_n_single_qubit_gate_sequence_backward_triton(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, target_qubit)
        return current_grad, None, None, None, None, *grad_params

class FusedTwoQubitBlockAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                gate_id_list: list[int], 
                smaller_target_qubit: int, 
                larger_target_qubit: int, 
                n_qubits: int, memory_save_mode: bool, *gate_params: Tensor):        
        ctx.n_qubits = n_qubits
        ctx.smaller_target_qubit = smaller_target_qubit
        ctx.larger_target_qubit = larger_target_qubit
        ctx.gate_id_list = gate_id_list
        theta_list = [t for t in gate_params]
        output_state_vec = functional_apply_fused_two_qubit_block_triton(state_vec, theta_list, gate_id_list, n_qubits, smaller_target_qubit, larger_target_qubit, in_place=False)
        save_state_for_backward(ctx, output_state_vec, *gate_params, memory_save_mode=memory_save_mode)
        return output_state_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]
        
        n_qubits = ctx.n_qubits
        gate_id_list = ctx.gate_id_list

        smaller_target_qubit = ctx.smaller_target_qubit
        larger_target_qubit = ctx.larger_target_qubit
        theta_list = [t for t in gate_params]
        
        current_grad, grad_params = get_fused_two_qubit_block_backward_triton(final_state_vec, grad_output, theta_list, gate_id_list, n_qubits, smaller_target_qubit, larger_target_qubit)
        return current_grad, None, None, None, None, None, *grad_params

class FusedThreeQubitBlockAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                gate_id_list: list[int], 
                smaller_target_qubit: int,
                mid_target_qubit: int,  
                larger_target_qubit: int, 
                n_qubits: int, 
                memory_save_mode: bool, 
                *gate_params: Tensor):
        
        ctx.n_qubits = n_qubits
        ctx.smaller_target_qubit = smaller_target_qubit
        ctx.mid_target_qubit = mid_target_qubit
        ctx.larger_target_qubit = larger_target_qubit
        ctx.gate_id_list = gate_id_list
        theta_list = [t for t in gate_params]
        
        final_state_vec = functional_apply_fused_three_qubit_block_triton(state_vec, theta_list, gate_id_list, n_qubits, smaller_target_qubit, mid_target_qubit, larger_target_qubit, in_place=False)
        save_state_for_backward(ctx, final_state_vec, *gate_params, memory_save_mode=memory_save_mode) # 保存する時も順序を保証
        return final_state_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]
        
        n_qubits = ctx.n_qubits
        gate_id_list = ctx.gate_id_list

        smaller_target_qubit = ctx.smaller_target_qubit
        mid_target_qubit = ctx.mid_target_qubit
        larger_target_qubit = ctx.larger_target_qubit
        theta_list = [t for t in gate_params]

        current_grad, grad_params = get_fused_three_qubit_block_backward_triton(final_state_vec, grad_output, theta_list, gate_id_list, 
                                                                                n_qubits, smaller_target_qubit, mid_target_qubit, larger_target_qubit)
        return (
            current_grad, None, None, None, None, None, None, *grad_params
        )

class FusedFourQubitBlockAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec: Tensor, 
                raw_gate_id_list: list[int], 
                t0: int, t1: int, t2: int, t3: int, 
                n_qubits: int, 
                memory_save_mode: bool, 
                *gate_params: Tensor):
        ctx.n_qubits = n_qubits
        ctx.t0 = t0
        ctx.t1 = t1
        ctx.t2 = t2
        ctx.t3 = t3
        ctx.raw_gate_id_list = raw_gate_id_list
        theta_list = [t for t in gate_params]
        
        final_state_vec = functional_apply_fused_four_qubit_block_triton(state_vec, theta_list, raw_gate_id_list, n_qubits, t0, t1, t2, t3, in_place=False)
        save_state_for_backward(ctx, final_state_vec, *gate_params, memory_save_mode=memory_save_mode) # 保存する時も順序を保証
        return final_state_vec

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved_tensors = load_state_from_backward(ctx)
        final_state_vec = saved_tensors[0]
        gate_params = saved_tensors[1:]
        
        n_qubits = ctx.n_qubits
        raw_gate_id_list = ctx.raw_gate_id_list
        t0 = ctx.t0
        t1 = ctx.t1
        t2 = ctx.t2
        t3 = ctx.t3
        theta_list = [t for t in gate_params]

        current_grad, grad_params = get_fused_four_qubit_block_backward_triton(final_state_vec, grad_output, theta_list, raw_gate_id_list, 
                                                                                n_qubits, t0, t1, t2, t3)
        return (
            current_grad, None, None, None, None, None, None, None, *grad_params
        )

