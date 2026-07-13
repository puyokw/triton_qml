import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import (
    _multiply_complex_numbers_real, _multiply_complex_numbers_imag, _multiply_complex_numbers, 
    _apply_1q_gate, _apply_1q_diag_gate, 
    _apply_2q_pauli_rotation_gate, _apply_2q_diag_gate, 
    _create_Rx_matrix, _create_Ry_matrix, _create_Rz_diag_vec, 
    _create_Rxx_matrix, _create_Ryy_matrix, _create_Rzz_diag_vec, 
    _create_sqrtX_matrix, _create_sqrtXdag_matrix, 
    _calculate_dU_dtheta_rx, _calculate_dU_dtheta_ry, _calculate_dU_dtheta_rz_vec, 
    _calculate_dU_dtheta_rxx, _calculate_dU_dtheta_ryy, _calculate_dU_dtheta_rzz_vec
)
from triton_qml.fusion_gate_4q_triton_kernel import (
    _insert_zeros_4q, 
    _apply_1q_gate_on_t0_for_4q, _apply_1q_gate_on_t1_for_4q, _apply_1q_gate_on_t2_for_4q, _apply_1q_gate_on_t3_for_4q, 
    _apply_1q_diag_gate_on_t0_for_4q, _apply_1q_diag_gate_on_t1_for_4q, _apply_1q_diag_gate_on_t2_for_4q, _apply_1q_diag_gate_on_t3_for_4q, 
    _apply_2q_pauli_rotation_on_t0t1_for_4q, _apply_2q_pauli_rotation_on_t0t2_for_4q, _apply_2q_pauli_rotation_on_t0t3_for_4q, 
    _apply_2q_pauli_rotation_on_t1t2_for_4q, _apply_2q_pauli_rotation_on_t1t3_for_4q, _apply_2q_pauli_rotation_on_t2t3_for_4q, 
    _apply_2q_diag_on_t0t1_for_4q, _apply_2q_diag_on_t0t2_for_4q, _apply_2q_diag_on_t0t3_for_4q, 
    _apply_2q_diag_on_t1t2_for_4q, _apply_2q_diag_on_t1t3_for_4q, _apply_2q_diag_on_t2t3_for_4q 
)
from triton_qml.fusion_gate_3q_triton_kernel import (
    _apply_1q_gate_on_t0_for_3q, _apply_1q_gate_on_t1_for_3q, _apply_1q_gate_on_t2_for_3q, 
    _apply_1q_diag_gate_on_t0_for_3q, _apply_1q_diag_gate_on_t1_for_3q, _apply_1q_diag_gate_on_t2_for_3q, 
    _apply_2q_pauli_rotation_on_t0t1_for_3q, _apply_2q_pauli_rotation_on_t1t2_for_3q, _apply_2q_pauli_rotation_on_t0t2_for_3q, 
    _apply_2q_diag_on_t0t1_for_3q, _apply_2q_diag_on_t1t2_for_3q, _apply_2q_diag_on_t0t2_for_3q
)
from triton_qml.fusion_gate_3q_triton_backward_kernel import (
    _backward_1q_on_t0_for_3q, _backward_1q_on_t1_for_3q, _backward_1q_on_t2_for_3q, 
    _backward_1q_diag_on_t0_for_3q, _backward_1q_diag_on_t1_for_3q, _backward_1q_diag_on_t2_for_3q, 
    _backward_2q_diag_on_t0t1_for_3q, _backward_2q_diag_on_t0t2_for_3q, _backward_2q_diag_on_t1t2_for_3q, 
    _backward_2q_pauli_rotation_on_t0t1_for_3q, _backward_2q_pauli_rotation_on_t0t2_for_3q, _backward_2q_pauli_rotation_on_t1t2_for_3q
)
from triton_qml.fusion_gate_2q_triton_backward_kernel import (
    _backward_controlled_1q_for_2q, _backward_controlled_1q_diag_for_2q
)
from triton_qml.utils_autograd import get_block_and_warp_size

########################
# GPU device functions #
########################
@triton.jit
def _backward_1q_on_t0_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U01_r, U01_i,
    U10_r, U10_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
    dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    backward calculation of a single qubit gate acting on the smaller target qubit
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_1q_on_t0_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, 
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_1q_on_t0_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, 
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t1_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U01_r, U01_i,
    U10_r, U10_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
    dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    backward calculation of a single qubit gate acting on the larget target qubit
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_1q_on_t1_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, 
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_1q_on_t1_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, 
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real


@triton.jit
def _backward_1q_on_t2_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U01_r, U01_i,
    U10_r, U10_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
    dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    backward calculation of a single qubit gate acting on the larget target qubit
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_1q_on_t2_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, 
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_1q_on_t2_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, 
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U01_r, U01_i,
    U10_r, U10_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
    dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    backward calculation of a single qubit gate acting on the larget target qubit
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi1000_r, psi1000_i = _apply_1q_gate(psi0000_r, psi0000_i, psi1000_r, psi1000_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_gate(psi0001_r, psi0001_i, psi1001_r, psi1001_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_gate(psi0010_r, psi0010_i, psi1010_r, psi1010_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_gate(psi0011_r, psi0011_i, psi1011_r, psi1011_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real0 = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i)
    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_gate(psi0100_r, psi0100_i, psi1100_r, psi1100_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_gate(psi0101_r, psi0101_i, psi1101_r, psi1101_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_gate(psi0110_r, psi0110_i, psi1110_r, psi1110_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(psi0111_r, psi0111_i, psi1111_r, psi1111_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    grad_theta_real1 = _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj1000_r, adj1000_i = _apply_1q_gate(adj0000_r, adj0000_i, adj1000_r, adj1000_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0001_r, adj0001_i, adj1001_r, adj1001_i = _apply_1q_gate(adj0001_r, adj0001_i, adj1001_r, adj1001_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0010_r, adj0010_i, adj1010_r, adj1010_i = _apply_1q_gate(adj0010_r, adj0010_i, adj1010_r, adj1010_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0011_r, adj0011_i, adj1011_r, adj1011_i = _apply_1q_gate(adj0011_r, adj0011_i, adj1011_r, adj1011_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0100_r, adj0100_i, adj1100_r, adj1100_i = _apply_1q_gate(adj0100_r, adj0100_i, adj1100_r, adj1100_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0101_r, adj0101_i, adj1101_r, adj1101_i = _apply_1q_gate(adj0101_r, adj0101_i, adj1101_r, adj1101_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0110_r, adj0110_i, adj1110_r, adj1110_i = _apply_1q_gate(adj0110_r, adj0110_i, adj1110_r, adj1110_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj0111_r, adj0111_i, adj1111_r, adj1111_i = _apply_1q_gate(adj0111_r, adj0111_i, adj1111_r, adj1111_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real


@triton.jit
def _backward_1q_diag_on_t0_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_1q_diag_on_t0_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, 
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_1q_diag_on_t0_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, 
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real


@triton.jit
def _backward_1q_diag_on_t1_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_1q_diag_on_t1_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, 
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_1q_diag_on_t1_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, 
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t2_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_1q_diag_on_t2_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, 
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_1q_diag_on_t2_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, 
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_1q_diag_gate_on_t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U11_r, -U11_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real


@triton.jit
def _backward_2q_pauli_rotation_on_t0t1_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i,
    U30_r, U30_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
    dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
    dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
    dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    backward calculation for Rxx, Ryy
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t0t1_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t0t1_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t2_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i,
    U30_r, U30_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
    dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
    dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
    dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    backward calculation for Rxx, Ryy
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t0t2_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t0t2_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i,
    U30_r, U30_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
    dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
    dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
    dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    backward calculation for Rxx, Ryy
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    """
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t0t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_2q_pauli_rotation_on_t0t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t1t2_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i,
    U30_r, U30_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
    dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
    dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
    dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    backward calculation for Rxx, Ryy
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t1t2_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t1t2_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t1t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i,
    U30_r, U30_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
    dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
    dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
    dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    backward calculation for Rxx, Ryy
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    """
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t1t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_2q_pauli_rotation_on_t1t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t2t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i,
    U30_r, U30_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
    dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
    dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
    dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    backward calculation for Rxx, Ryy
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    """
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t2t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_2q_pauli_rotation_on_t2t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real


@triton.jit
def _backward_2q_diag_on_t0t1_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
    dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_2q_diag_on_t0t1_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_2q_diag_on_t0t1_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )    
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t2_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
    dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_2q_diag_on_t0t2_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_2q_diag_on_t0t2_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )    
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
    dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t0t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_2q_diag_on_t0t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t1t2_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
    dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real0 = _backward_2q_diag_on_t1t2_for_3q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real1 = _backward_2q_diag_on_t1t2_for_3q(
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )    
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t1t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
    dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t1t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_2q_diag_on_t1t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t2t3_for_4q(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
    dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t2t3_for_4q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj0000_r, -adj0000_i, psi0000_r, psi0000_i) \
                    + _multiply_complex_numbers_real(adj0001_r, -adj0001_i, psi0001_r, psi0001_i) \
                    + _multiply_complex_numbers_real(adj0010_r, -adj0010_i, psi0010_r, psi0010_i) \
                    + _multiply_complex_numbers_real(adj0011_r, -adj0011_i, psi0011_r, psi0011_i) \
                    + _multiply_complex_numbers_real(adj0100_r, -adj0100_i, psi0100_r, psi0100_i) \
                    + _multiply_complex_numbers_real(adj0101_r, -adj0101_i, psi0101_r, psi0101_i) \
                    + _multiply_complex_numbers_real(adj0110_r, -adj0110_i, psi0110_r, psi0110_i) \
                    + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, psi0111_r, psi0111_i) \
                    + _multiply_complex_numbers_real(adj1000_r, -adj1000_i, psi1000_r, psi1000_i) \
                    + _multiply_complex_numbers_real(adj1001_r, -adj1001_i, psi1001_r, psi1001_i) \
                    + _multiply_complex_numbers_real(adj1010_r, -adj1010_i, psi1010_r, psi1010_i) \
                    + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, psi1011_r, psi1011_i) \
                    + _multiply_complex_numbers_real(adj1100_r, -adj1100_i, psi1100_r, psi1100_i) \
                    + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, psi1101_r, psi1101_i) \
                    + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, psi1110_r, psi1110_i) \
                    + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, psi1111_r, psi1111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj0000_r, adj0000_i, adj0001_r, adj0001_i, \
    adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
    adj0100_r, adj0100_i, adj0101_r, adj0101_i, \
    adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
    adj1000_r, adj1000_i, adj1001_r, adj1001_i, \
    adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
    adj1100_r, adj1100_i, adj1101_r, adj1101_i, \
    adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_2q_diag_on_t2t3_for_4q(
        adj0000_r, adj0000_i, adj0001_r, adj0001_i,
        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real


@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_4q_backward_device_v2(
    adj0000_r, adj0000_i, adj0001_r, adj0001_i,
    adj0010_r, adj0010_i, adj0011_r, adj0011_i,
    adj0100_r, adj0100_i, adj0101_r, adj0101_i,
    adj0110_r, adj0110_i, adj0111_r, adj0111_i,
    adj1000_r, adj1000_i, adj1001_r, adj1001_i,
    adj1010_r, adj1010_i, adj1011_r, adj1011_i,
    adj1100_r, adj1100_i, adj1101_r, adj1101_i,
    adj1110_r, adj1110_i, adj1111_r, adj1111_i,
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i,
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i,
    current_theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx
        if current_gate_id==0: # rx
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        else: # current_gate_id==1: ry
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
        if local_target1_id==0: # acting on t1
            # print("on t1")
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t0_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_on_t0_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1: # acting on t2
            # print("on t2")
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_on_t1_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==2: # acting on t3
            # print("on t3")
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_on_t2_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # if local_target1_id==3: # t4 
            # print("on t4")
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_on_t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
    elif current_gate_id==2: # rz on t1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        if local_target1_id==0: # acting on t1
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t0_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_diag_on_t0_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1: # acting on t2
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_diag_on_t1_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==2: # acting on t3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_diag_on_t2_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # if local_target1_id==3: # t4
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_1q_diag_on_t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6: # rxx
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag = _calculate_dU_dtheta_rxx(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(current_theta)
        else: # current_gate_id==7: # ryy
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_ryy(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(current_theta)
        if flag==3: # on t1t2, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t0t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t1_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==5: # on t1t3, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t0t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t2_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==9: # on t1t4, b1001=9
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t0t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t2t3, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t1t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t2_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==10: # on t2t4, b1010=10
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t1t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t4, b1100=12
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t2t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t2t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
    else: #if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, \
        dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_rzz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(current_theta)
        if flag==3: # on t1t2, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t0t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_diag_on_t0t1_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==5: # on t1t3, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t0t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_diag_on_t0t2_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==9: # on t1t4, b1001=9
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t0t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_diag_on_t0t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t2t3, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t1t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_diag_on_t1t2_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==10: # on t2t4, b1010=10
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t1t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_diag_on_t1t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t4, b1100=12
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t2t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _backward_2q_diag_on_t2t3_for_4q(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, \
           adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
           adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
           adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
           adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real

################
# main kernels #
################

@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_4q_backward_kernel_v2(
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    out_adj_state_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    raw_gate_id_ptr, 
    t0, t1, t2, t3, 
    batch_size, 
    len_flattend_theta, 
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 2))
    SWAP_AXIS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    if SWAP_AXIS:
        batch_idx = tl.program_id(axis=1) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=0).to(tl.int64)
    else:
        batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=1).to(tl.int64)
    
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < transforms_per_batch
    
    in_batch_idx = offset
    idx0000_in_batch = _insert_zeros_4q(in_batch_idx, t0, t1, t2, t3)

    state_vec_dim = 1 << n_qubits
    idx0000 = batch_idx * state_vec_dim + idx0000_in_batch
    idx0001 = idx0000 | (1 << t0)
    idx0010 = idx0000 | (1 << t1)
    idx0011 = idx0001 | (1 << t1)
    idx0100 = idx0000 | (1 << t2)
    idx0101 = idx0100 | (1 << t0)
    idx0110 = idx0100 | (1 << t1)
    idx0111 = idx0101 | (1 << t1)

    idx1000 = idx0000 | (1 << t3)
    idx1001 = idx1000 | (1 << t0)
    idx1010 = idx1000 | (1 << t1)
    idx1011 = idx1001 | (1 << t1)
    idx1100 = idx1000 | (1 << t2)
    idx1101 = idx1100 | (1 << t0)
    idx1110 = idx1100 | (1 << t1)
    idx1111 = idx1101 | (1 << t1)

    psi0000_ptr = final_state_vec_ptr + 2 * idx0000
    psi0001_ptr = final_state_vec_ptr + 2 * idx0001
    psi0010_ptr = final_state_vec_ptr + 2 * idx0010
    psi0011_ptr = final_state_vec_ptr + 2 * idx0011
    psi0100_ptr = final_state_vec_ptr + 2 * idx0100
    psi0101_ptr = final_state_vec_ptr + 2 * idx0101
    psi0110_ptr = final_state_vec_ptr + 2 * idx0110
    psi0111_ptr = final_state_vec_ptr + 2 * idx0111

    psi1000_ptr = final_state_vec_ptr + 2 * idx1000
    psi1001_ptr = final_state_vec_ptr + 2 * idx1001
    psi1010_ptr = final_state_vec_ptr + 2 * idx1010
    psi1011_ptr = final_state_vec_ptr + 2 * idx1011
    psi1100_ptr = final_state_vec_ptr + 2 * idx1100
    psi1101_ptr = final_state_vec_ptr + 2 * idx1101
    psi1110_ptr = final_state_vec_ptr + 2 * idx1110
    psi1111_ptr = final_state_vec_ptr + 2 * idx1111

    psi0000_r, psi0000_i = tl.load(psi0000_ptr, mask=mask, other=0.0), tl.load(psi0000_ptr+1, mask=mask, other=0.0)
    psi0001_r, psi0001_i = tl.load(psi0001_ptr, mask=mask, other=0.0), tl.load(psi0001_ptr+1, mask=mask, other=0.0)
    psi0010_r, psi0010_i = tl.load(psi0010_ptr, mask=mask, other=0.0), tl.load(psi0010_ptr+1, mask=mask, other=0.0)
    psi0011_r, psi0011_i = tl.load(psi0011_ptr, mask=mask, other=0.0), tl.load(psi0011_ptr+1, mask=mask, other=0.0)
    psi0100_r, psi0100_i = tl.load(psi0100_ptr, mask=mask, other=0.0), tl.load(psi0100_ptr+1, mask=mask, other=0.0)
    psi0101_r, psi0101_i = tl.load(psi0101_ptr, mask=mask, other=0.0), tl.load(psi0101_ptr+1, mask=mask, other=0.0)
    psi0110_r, psi0110_i = tl.load(psi0110_ptr, mask=mask, other=0.0), tl.load(psi0110_ptr+1, mask=mask, other=0.0)
    psi0111_r, psi0111_i = tl.load(psi0111_ptr, mask=mask, other=0.0), tl.load(psi0111_ptr+1, mask=mask, other=0.0)

    psi1000_r, psi1000_i = tl.load(psi1000_ptr, mask=mask, other=0.0), tl.load(psi1000_ptr+1, mask=mask, other=0.0)
    psi1001_r, psi1001_i = tl.load(psi1001_ptr, mask=mask, other=0.0), tl.load(psi1001_ptr+1, mask=mask, other=0.0)
    psi1010_r, psi1010_i = tl.load(psi1010_ptr, mask=mask, other=0.0), tl.load(psi1010_ptr+1, mask=mask, other=0.0)
    psi1011_r, psi1011_i = tl.load(psi1011_ptr, mask=mask, other=0.0), tl.load(psi1011_ptr+1, mask=mask, other=0.0)
    psi1100_r, psi1100_i = tl.load(psi1100_ptr, mask=mask, other=0.0), tl.load(psi1100_ptr+1, mask=mask, other=0.0)
    psi1101_r, psi1101_i = tl.load(psi1101_ptr, mask=mask, other=0.0), tl.load(psi1101_ptr+1, mask=mask, other=0.0)
    psi1110_r, psi1110_i = tl.load(psi1110_ptr, mask=mask, other=0.0), tl.load(psi1110_ptr+1, mask=mask, other=0.0)
    psi1111_r, psi1111_i = tl.load(psi1111_ptr, mask=mask, other=0.0), tl.load(psi1111_ptr+1, mask=mask, other=0.0)

    final_adj_state0000_ptr = final_adj_state_ptr + 2* idx0000
    final_adj_state0001_ptr = final_adj_state_ptr + 2* idx0001
    final_adj_state0010_ptr = final_adj_state_ptr + 2* idx0010
    final_adj_state0011_ptr = final_adj_state_ptr + 2* idx0011
    final_adj_state0100_ptr = final_adj_state_ptr + 2* idx0100
    final_adj_state0101_ptr = final_adj_state_ptr + 2* idx0101
    final_adj_state0110_ptr = final_adj_state_ptr + 2* idx0110
    final_adj_state0111_ptr = final_adj_state_ptr + 2* idx0111

    final_adj_state1000_ptr = final_adj_state_ptr + 2* idx1000
    final_adj_state1001_ptr = final_adj_state_ptr + 2* idx1001
    final_adj_state1010_ptr = final_adj_state_ptr + 2* idx1010
    final_adj_state1011_ptr = final_adj_state_ptr + 2* idx1011
    final_adj_state1100_ptr = final_adj_state_ptr + 2* idx1100
    final_adj_state1101_ptr = final_adj_state_ptr + 2* idx1101
    final_adj_state1110_ptr = final_adj_state_ptr + 2* idx1110
    final_adj_state1111_ptr = final_adj_state_ptr + 2* idx1111

    adj0000_r, adj0000_i = tl.load(final_adj_state0000_ptr, mask=mask, other=0.0), tl.load(final_adj_state0000_ptr + 1, mask=mask, other=0.0)
    adj0001_r, adj0001_i = tl.load(final_adj_state0001_ptr, mask=mask, other=0.0), tl.load(final_adj_state0001_ptr + 1, mask=mask, other=0.0)
    adj0010_r, adj0010_i = tl.load(final_adj_state0010_ptr, mask=mask, other=0.0), tl.load(final_adj_state0010_ptr + 1, mask=mask, other=0.0)
    adj0011_r, adj0011_i = tl.load(final_adj_state0011_ptr, mask=mask, other=0.0), tl.load(final_adj_state0011_ptr + 1, mask=mask, other=0.0)
    adj0100_r, adj0100_i = tl.load(final_adj_state0100_ptr, mask=mask, other=0.0), tl.load(final_adj_state0100_ptr + 1, mask=mask, other=0.0)
    adj0101_r, adj0101_i = tl.load(final_adj_state0101_ptr, mask=mask, other=0.0), tl.load(final_adj_state0101_ptr + 1, mask=mask, other=0.0)
    adj0110_r, adj0110_i = tl.load(final_adj_state0110_ptr, mask=mask, other=0.0), tl.load(final_adj_state0110_ptr + 1, mask=mask, other=0.0)
    adj0111_r, adj0111_i = tl.load(final_adj_state0111_ptr, mask=mask, other=0.0), tl.load(final_adj_state0111_ptr + 1, mask=mask, other=0.0)

    adj1000_r, adj1000_i = tl.load(final_adj_state1000_ptr, mask=mask, other=0.0), tl.load(final_adj_state1000_ptr + 1, mask=mask, other=0.0)
    adj1001_r, adj1001_i = tl.load(final_adj_state1001_ptr, mask=mask, other=0.0), tl.load(final_adj_state1001_ptr + 1, mask=mask, other=0.0)
    adj1010_r, adj1010_i = tl.load(final_adj_state1010_ptr, mask=mask, other=0.0), tl.load(final_adj_state1010_ptr + 1, mask=mask, other=0.0)
    adj1011_r, adj1011_i = tl.load(final_adj_state1011_ptr, mask=mask, other=0.0), tl.load(final_adj_state1011_ptr + 1, mask=mask, other=0.0)
    adj1100_r, adj1100_i = tl.load(final_adj_state1100_ptr, mask=mask, other=0.0), tl.load(final_adj_state1100_ptr + 1, mask=mask, other=0.0)
    adj1101_r, adj1101_i = tl.load(final_adj_state1101_ptr, mask=mask, other=0.0), tl.load(final_adj_state1101_ptr + 1, mask=mask, other=0.0)
    adj1110_r, adj1110_i = tl.load(final_adj_state1110_ptr, mask=mask, other=0.0), tl.load(final_adj_state1110_ptr + 1, mask=mask, other=0.0)
    adj1111_r, adj1111_i = tl.load(final_adj_state1111_ptr, mask=mask, other=0.0), tl.load(final_adj_state1111_ptr + 1, mask=mask, other=0.0)

    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_raw_gate_id = tl.load(raw_gate_id_ptr + gate_idx)
        # grad_theta_real = tl.arange(0, BLOCK_SIZE) + 0.0

        current_gate_id = current_raw_gate_id & 255 # b1111 1111=bFF=255
        local_target1_id = (current_raw_gate_id >> 8) & 255
        local_target2_id = current_raw_gate_id >> 16
        # print(f"gate id: {current_gate_id}, local target id: {local_target1_id}")
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, \
        adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
        adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
        adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
        adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_4q_backward_device_v2(
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
            current_theta, current_gate_id, local_target1_id, local_target2_id
        )
        # current_grad_params_theta_ptr = grad_params_theta_ptr + theta_offset + is_batched_int * batch_idx
        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
        # tl.device_print("adj0000_r, ", adj0000_r)
        # tl.device_print("adj0000_i, ", adj0000_i)
        # tl.device_print("adj0001_r, ", adj0001_r)
        # tl.device_print("adj0001_i, ", adj0001_i)
    out0000_ptr = out_adj_state_ptr + 2 * idx0000
    out0001_ptr = out_adj_state_ptr + 2 * idx0001
    out0010_ptr = out_adj_state_ptr + 2 * idx0010
    out0011_ptr = out_adj_state_ptr + 2 * idx0011
    out0100_ptr = out_adj_state_ptr + 2 * idx0100
    out0101_ptr = out_adj_state_ptr + 2 * idx0101
    out0110_ptr = out_adj_state_ptr + 2 * idx0110
    out0111_ptr = out_adj_state_ptr + 2 * idx0111

    out1000_ptr = out_adj_state_ptr + 2 * idx1000
    out1001_ptr = out_adj_state_ptr + 2 * idx1001
    out1010_ptr = out_adj_state_ptr + 2 * idx1010
    out1011_ptr = out_adj_state_ptr + 2 * idx1011
    out1100_ptr = out_adj_state_ptr + 2 * idx1100
    out1101_ptr = out_adj_state_ptr + 2 * idx1101
    out1110_ptr = out_adj_state_ptr + 2 * idx1110
    out1111_ptr = out_adj_state_ptr + 2 * idx1111

    tl.store(out0000_ptr,     adj0000_r, mask=mask)
    tl.store(out0000_ptr + 1, adj0000_i, mask=mask)
    tl.store(out0001_ptr,     adj0001_r, mask=mask)
    tl.store(out0001_ptr + 1, adj0001_i, mask=mask)
    tl.store(out0010_ptr,     adj0010_r, mask=mask)
    tl.store(out0010_ptr + 1, adj0010_i, mask=mask)
    tl.store(out0011_ptr,     adj0011_r, mask=mask)
    tl.store(out0011_ptr + 1, adj0011_i, mask=mask)
    tl.store(out0100_ptr,     adj0100_r, mask=mask)
    tl.store(out0100_ptr + 1, adj0100_i, mask=mask)
    tl.store(out0101_ptr,     adj0101_r, mask=mask)
    tl.store(out0101_ptr + 1, adj0101_i, mask=mask)
    tl.store(out0110_ptr,     adj0110_r, mask=mask)
    tl.store(out0110_ptr + 1, adj0110_i, mask=mask)
    tl.store(out0111_ptr,     adj0111_r, mask=mask)
    tl.store(out0111_ptr + 1, adj0111_i, mask=mask)

    tl.store(out1000_ptr,     adj1000_r, mask=mask)
    tl.store(out1000_ptr + 1, adj1000_i, mask=mask)
    tl.store(out1001_ptr,     adj1001_r, mask=mask)
    tl.store(out1001_ptr + 1, adj1001_i, mask=mask)
    tl.store(out1010_ptr,     adj1010_r, mask=mask)
    tl.store(out1010_ptr + 1, adj1010_i, mask=mask)
    tl.store(out1011_ptr,     adj1011_r, mask=mask)
    tl.store(out1011_ptr + 1, adj1011_i, mask=mask)
    tl.store(out1100_ptr,     adj1100_r, mask=mask)
    tl.store(out1100_ptr + 1, adj1100_i, mask=mask)
    tl.store(out1101_ptr,     adj1101_r, mask=mask)
    tl.store(out1101_ptr + 1, adj1101_i, mask=mask)
    tl.store(out1110_ptr,     adj1110_r, mask=mask)
    tl.store(out1110_ptr + 1, adj1110_i, mask=mask)
    tl.store(out1111_ptr,     adj1111_r, mask=mask)
    tl.store(out1111_ptr + 1, adj1111_i, mask=mask)

def get_n_1q2q_pauli_rotation_gate_sequence_on_4q_backward(
        final_state_vec: torch.Tensor, 
        final_adj_state: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        t0: int, t1: int, t2: int, t3: int # t0 < t1 < t2 < t3
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_adj_state = torch.empty_like(final_adj_state)
    transforms_per_batch = 1<<(n_qubits-4)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    gate_id_tensor = torch.tensor(gate_id_list, device=final_state_vec.device, dtype=torch.int32).contiguous()
    len_flattend_theta = len(theta_tensor)
    # print(f"is_batched_flag: {is_batched_flag:b}, theta_list: {theta_list}")

    final_state_vec_materialized = final_state_vec.resolve_conj()
    if final_state_vec.dtype==torch.complex64:
        dtype = torch.float32
        # ctype = torch.complex64
    elif final_state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128
    
    final_state_vec_fp = final_state_vec_materialized.view(dtype)
    output_adj_state_fp = output_adj_state.view(dtype)
    final_adj_state_fp = final_adj_state.contiguous().view(dtype)

    output_grad_params_theta = torch.zeros( (n_gates, batch_size, ), device=final_state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)
    # stride_grad_params = output_grad_params_theta.stride(0)

    # float32(complex64)
    block_size, warp_size = 256, 8 
    # note Number of registers used in Backward: 185, Spill loads: 8
    # RTX5070, Number of registers used in Backward: 186, Spill loads: 8
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _n_1q2q_pauli_rotation_sequence_on_4q_backward_kernel_v2[grid](
        final_state_vec_fp, # input, state_vec
        final_adj_state_fp, # input, adjoint state
        output_adj_state_fp, # output, adjoint state
        output_grad_params_theta_fp, # output, params
        theta_tensor, 
        gate_id_tensor, 
        t0, t1, t2, t3, 
        batch_size, 
        len_flattend_theta, 
        IS_BATCHED_FLAGS=is_batched_flag,
        N_GATES=n_gates,
        n_qubits=n_qubits,
        transforms_per_batch=transforms_per_batch,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    # print(f"Number of registers used in Backward: {triton_kernel.n_regs}, Spill loads: {triton_kernel.n_spills}")
    # with open(f'triton_PTX_{n_gates}gates_backward.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_adj_state, output_grad_params_theta


@triton.jit
def _fused_four_qubit_block_backward_kernel_v2(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    output_adj_state_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    raw_gate_id_ptr, 
    t0, t1, t2, t3, 
    batch_size, 
    len_flattend_theta, 
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 2))
    SWAP_AXIS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    if SWAP_AXIS:
        batch_idx = tl.program_id(axis=1) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=0).to(tl.int64)
    else:
        batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=1).to(tl.int64)
    
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < transforms_per_batch
    
    in_batch_idx = offset
    idx0000_in_batch = _insert_zeros_4q(in_batch_idx, t0, t1, t2, t3)
    
    state_vec_dim = 1 << n_qubits
    idx0000 = batch_idx * state_vec_dim + idx0000_in_batch
    idx0001 = idx0000 | (1 << t0)
    idx0010 = idx0000 | (1 << t1)
    idx0011 = idx0001 | (1 << t1)
    idx0100 = idx0000 | (1 << t2)
    idx0101 = idx0100 | (1 << t0)
    idx0110 = idx0100 | (1 << t1)
    idx0111 = idx0101 | (1 << t1)

    idx1000 = idx0000 | (1 << t3)
    idx1001 = idx1000 | (1 << t0)
    idx1010 = idx1000 | (1 << t1)
    idx1011 = idx1001 | (1 << t1)
    idx1100 = idx1000 | (1 << t2)
    idx1101 = idx1100 | (1 << t0)
    idx1110 = idx1100 | (1 << t1)
    idx1111 = idx1101 | (1 << t1)

    psi0000_ptr = final_state_vec_ptr + 2 * idx0000
    psi0001_ptr = final_state_vec_ptr + 2 * idx0001
    psi0010_ptr = final_state_vec_ptr + 2 * idx0010
    psi0011_ptr = final_state_vec_ptr + 2 * idx0011
    psi0100_ptr = final_state_vec_ptr + 2 * idx0100
    psi0101_ptr = final_state_vec_ptr + 2 * idx0101
    psi0110_ptr = final_state_vec_ptr + 2 * idx0110
    psi0111_ptr = final_state_vec_ptr + 2 * idx0111
    psi1000_ptr = final_state_vec_ptr + 2 * idx1000
    psi1001_ptr = final_state_vec_ptr + 2 * idx1001
    psi1010_ptr = final_state_vec_ptr + 2 * idx1010
    psi1011_ptr = final_state_vec_ptr + 2 * idx1011
    psi1100_ptr = final_state_vec_ptr + 2 * idx1100
    psi1101_ptr = final_state_vec_ptr + 2 * idx1101
    psi1110_ptr = final_state_vec_ptr + 2 * idx1110
    psi1111_ptr = final_state_vec_ptr + 2 * idx1111

    psi0000_r, psi0000_i = tl.load(psi0000_ptr, mask=mask, other=0.0), tl.load(psi0000_ptr+1, mask=mask, other=0.0)
    psi0001_r, psi0001_i = tl.load(psi0001_ptr, mask=mask, other=0.0), tl.load(psi0001_ptr+1, mask=mask, other=0.0)
    psi0010_r, psi0010_i = tl.load(psi0010_ptr, mask=mask, other=0.0), tl.load(psi0010_ptr+1, mask=mask, other=0.0)
    psi0011_r, psi0011_i = tl.load(psi0011_ptr, mask=mask, other=0.0), tl.load(psi0011_ptr+1, mask=mask, other=0.0)
    psi0100_r, psi0100_i = tl.load(psi0100_ptr, mask=mask, other=0.0), tl.load(psi0100_ptr+1, mask=mask, other=0.0)
    psi0101_r, psi0101_i = tl.load(psi0101_ptr, mask=mask, other=0.0), tl.load(psi0101_ptr+1, mask=mask, other=0.0)
    psi0110_r, psi0110_i = tl.load(psi0110_ptr, mask=mask, other=0.0), tl.load(psi0110_ptr+1, mask=mask, other=0.0)
    psi0111_r, psi0111_i = tl.load(psi0111_ptr, mask=mask, other=0.0), tl.load(psi0111_ptr+1, mask=mask, other=0.0)

    psi1000_r, psi1000_i = tl.load(psi1000_ptr, mask=mask, other=0.0), tl.load(psi1000_ptr+1, mask=mask, other=0.0)
    psi1001_r, psi1001_i = tl.load(psi1001_ptr, mask=mask, other=0.0), tl.load(psi1001_ptr+1, mask=mask, other=0.0)
    psi1010_r, psi1010_i = tl.load(psi1010_ptr, mask=mask, other=0.0), tl.load(psi1010_ptr+1, mask=mask, other=0.0)
    psi1011_r, psi1011_i = tl.load(psi1011_ptr, mask=mask, other=0.0), tl.load(psi1011_ptr+1, mask=mask, other=0.0)
    psi1100_r, psi1100_i = tl.load(psi1100_ptr, mask=mask, other=0.0), tl.load(psi1100_ptr+1, mask=mask, other=0.0)
    psi1101_r, psi1101_i = tl.load(psi1101_ptr, mask=mask, other=0.0), tl.load(psi1101_ptr+1, mask=mask, other=0.0)
    psi1110_r, psi1110_i = tl.load(psi1110_ptr, mask=mask, other=0.0), tl.load(psi1110_ptr+1, mask=mask, other=0.0)
    psi1111_r, psi1111_i = tl.load(psi1111_ptr, mask=mask, other=0.0), tl.load(psi1111_ptr+1, mask=mask, other=0.0)

    final_adj_state0000_ptr = final_adj_state_ptr + 2* idx0000
    final_adj_state0001_ptr = final_adj_state_ptr + 2* idx0001
    final_adj_state0010_ptr = final_adj_state_ptr + 2* idx0010
    final_adj_state0011_ptr = final_adj_state_ptr + 2* idx0011
    final_adj_state0100_ptr = final_adj_state_ptr + 2* idx0100
    final_adj_state0101_ptr = final_adj_state_ptr + 2* idx0101
    final_adj_state0110_ptr = final_adj_state_ptr + 2* idx0110
    final_adj_state0111_ptr = final_adj_state_ptr + 2* idx0111
    final_adj_state1000_ptr = final_adj_state_ptr + 2* idx1000
    final_adj_state1001_ptr = final_adj_state_ptr + 2* idx1001
    final_adj_state1010_ptr = final_adj_state_ptr + 2* idx1010
    final_adj_state1011_ptr = final_adj_state_ptr + 2* idx1011
    final_adj_state1100_ptr = final_adj_state_ptr + 2* idx1100
    final_adj_state1101_ptr = final_adj_state_ptr + 2* idx1101
    final_adj_state1110_ptr = final_adj_state_ptr + 2* idx1110
    final_adj_state1111_ptr = final_adj_state_ptr + 2* idx1111

    adj0000_r, adj0000_i = tl.load(final_adj_state0000_ptr, mask=mask, other=0.0), tl.load(final_adj_state0000_ptr + 1, mask=mask, other=0.0)
    adj0001_r, adj0001_i = tl.load(final_adj_state0001_ptr, mask=mask, other=0.0), tl.load(final_adj_state0001_ptr + 1, mask=mask, other=0.0)
    adj0010_r, adj0010_i = tl.load(final_adj_state0010_ptr, mask=mask, other=0.0), tl.load(final_adj_state0010_ptr + 1, mask=mask, other=0.0)
    adj0011_r, adj0011_i = tl.load(final_adj_state0011_ptr, mask=mask, other=0.0), tl.load(final_adj_state0011_ptr + 1, mask=mask, other=0.0)
    adj0100_r, adj0100_i = tl.load(final_adj_state0100_ptr, mask=mask, other=0.0), tl.load(final_adj_state0100_ptr + 1, mask=mask, other=0.0)
    adj0101_r, adj0101_i = tl.load(final_adj_state0101_ptr, mask=mask, other=0.0), tl.load(final_adj_state0101_ptr + 1, mask=mask, other=0.0)
    adj0110_r, adj0110_i = tl.load(final_adj_state0110_ptr, mask=mask, other=0.0), tl.load(final_adj_state0110_ptr + 1, mask=mask, other=0.0)
    adj0111_r, adj0111_i = tl.load(final_adj_state0111_ptr, mask=mask, other=0.0), tl.load(final_adj_state0111_ptr + 1, mask=mask, other=0.0)
    adj1000_r, adj1000_i = tl.load(final_adj_state1000_ptr, mask=mask, other=0.0), tl.load(final_adj_state1000_ptr + 1, mask=mask, other=0.0)
    adj1001_r, adj1001_i = tl.load(final_adj_state1001_ptr, mask=mask, other=0.0), tl.load(final_adj_state1001_ptr + 1, mask=mask, other=0.0)
    adj1010_r, adj1010_i = tl.load(final_adj_state1010_ptr, mask=mask, other=0.0), tl.load(final_adj_state1010_ptr + 1, mask=mask, other=0.0)
    adj1011_r, adj1011_i = tl.load(final_adj_state1011_ptr, mask=mask, other=0.0), tl.load(final_adj_state1011_ptr + 1, mask=mask, other=0.0)
    adj1100_r, adj1100_i = tl.load(final_adj_state1100_ptr, mask=mask, other=0.0), tl.load(final_adj_state1100_ptr + 1, mask=mask, other=0.0)
    adj1101_r, adj1101_i = tl.load(final_adj_state1101_ptr, mask=mask, other=0.0), tl.load(final_adj_state1101_ptr + 1, mask=mask, other=0.0)
    adj1110_r, adj1110_i = tl.load(final_adj_state1110_ptr, mask=mask, other=0.0), tl.load(final_adj_state1110_ptr + 1, mask=mask, other=0.0)
    adj1111_r, adj1111_i = tl.load(final_adj_state1111_ptr, mask=mask, other=0.0), tl.load(final_adj_state1111_ptr + 1, mask=mask, other=0.0)

    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_raw_gate_id = tl.load(raw_gate_id_ptr + gate_idx)
        
        current_gate_id = current_raw_gate_id & 255 # b1111 1111=bFF=255
        local_target0_id = (current_raw_gate_id >>  8) & 255
        local_target1_id = (current_raw_gate_id >> 16) & 255
        local_target2_id = (current_raw_gate_id >> 24) & 255

        if current_gate_id<=8:
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, \
            adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
            adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
            adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
            adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_4q_backward_device_v2(
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                current_theta, current_gate_id, local_target0_id, local_target1_id
            )
        elif current_gate_id<=13: # crx(c1,t2), cry(c1,t2)
            # psi00 and psi10 are unchanged
            if current_gate_id==12:
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
                dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rx(current_theta)
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            else:
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
                dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_ry(current_theta)
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            if local_target0_id==0:
                if local_target1_id==1: # (c,t)=(0,1), **01, **11
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0001_r, psi0001_i, psi0011_r, psi0011_i = _apply_1q_gate(
                        psi0001_r, psi0001_i, psi0011_r, psi0011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0001_r, adj0001_i, adj0011_r, adj0011_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0001_r, adj0001_i, adj0011_r, adj0011_i,
                        psi0001_r, psi0001_i, psi0011_r, psi0011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_gate(
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj0111_r, adj0111_i,
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_gate(
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1011_r, adj1011_i,
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1101_r, adj1101_i, adj1111_r, adj1111_i,
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==2: # (c,t)=(0,2), *0*1, *1*1
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0001_r, psi0001_i, psi0101_r, psi0101_i = _apply_1q_gate(
                        psi0001_r, psi0001_i, psi0101_r, psi0101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0001_r, adj0001_i, adj0101_r, adj0101_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0001_r, adj0001_i, adj0101_r, adj0101_i,
                        psi0001_r, psi0001_i, psi0101_r, psi0101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_gate(
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj0111_r, adj0111_i,
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # (c,t)=(0,2), *0*1, *1*1
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_gate(
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1101_r, adj1101_i,
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1011_r, adj1011_i, adj1111_r, adj1111_i,
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==3:, (c,t)=(0,3), 0**1 and 1**1
                    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_gate(
                        psi0001_r, psi0001_i, psi1001_r, psi1001_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0001_r, adj0001_i, adj1001_r, adj1001_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0001_r, adj0001_i, adj1001_r, adj1001_i,
                        psi0001_r, psi0001_i, psi1001_r, psi1001_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_gate(
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj1011_r, adj1011_i,
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #(c,t)=(0,3), 0**1 and 1**1 
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_gate(
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj1101_r, adj1101_i,
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj0111_r, adj0111_i, adj1111_r, adj1111_i,
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11                    
            elif local_target0_id==1:
                if local_target1_id==0: # (c,t)=(1,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0010_r, psi0010_i, psi0011_r, psi0011_i = _apply_1q_gate(
                        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0010_r, adj0010_i, adj0011_r, adj0011_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate(
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_gate(
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==2: # local_target1_id==2 (c,t)=(1,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0010_r, psi0010_i, psi0110_r, psi0110_i = _apply_1q_gate(
                        psi0010_r, psi0010_i, psi0110_r, psi0110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    # 2,6
                    adj0010_r, adj0010_i, adj0110_r, adj0110_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0010_r, adj0010_i, adj0110_r, adj0110_i,
                        psi0010_r, psi0010_i, psi0110_r, psi0110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_gate(
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    # 3, 7
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj0111_r, adj0111_i,
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_gate(
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1110_r, adj1110_i,
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1011_r, adj1011_i, adj1111_r, adj1111_i,
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )                    
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==3, (c,t)=(1,3), 0*1* and 1*1*
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_gate(
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    # 2,6
                    adj0010_r, adj0010_i, adj1010_r, adj1010_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0010_r, adj0010_i, adj1010_r, adj1010_i,
                        psi0010_r, psi0010_i, psi1010_r, psi1010_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_gate(
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    # 3, 7
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj1011_r, adj1011_i,
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # (c,t)=(1,3), 0*1* and 1*1*
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_gate(
                        psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj1110_r, adj1110_i,
                        psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj0111_r, adj0111_i, adj1111_r, adj1111_i,
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )                    
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
            elif local_target0_id==2:
                if local_target1_id==0: # (c,t)=(2,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i = _apply_1q_gate(
                        psi0100_r, psi0100_i, psi0101_r, psi0101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
                        psi0100_r, psi0100_i, psi0101_r, psi0101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate(
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_gate(
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==1: # local_target1_id==1 (c,t)=(2,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0100_r, psi0100_i, psi0110_r, psi0110_i = _apply_1q_gate(
                        psi0100_r, psi0100_i, psi0110_r, psi0110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0100_r, adj0100_i, adj0110_r, adj0110_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0100_r, adj0100_i, adj0110_r, adj0110_i,
                        psi0100_r, psi0100_i, psi0110_r, psi0110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_gate(
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj0111_r, adj0111_i,
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_gate(
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i,
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_gate(
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i,
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==3, (c,t)=(2,3), 01** and 11**
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_gate(
                        psi0100_r, psi0100_i, psi1100_r, psi1100_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0100_r, adj0100_i, adj1100_r, adj1100_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj0100_r, adj0100_i, adj1100_r, adj1100_i,
                        psi0100_r, psi0100_i, psi1100_r, psi1100_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_gate(
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj1101_r, adj1101_i,
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(2,3), 01** and 11**
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_gate(
                        psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj1110_r, adj1110_i,
                        psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj0111_r, adj0111_i, adj1111_r, adj1111_i,
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
            else: # c3
                if local_target1_id==0: # (c,t)=(3,0), 1**0 and 1**1
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i = _apply_1q_gate(
                        psi1000_r, psi1000_i, psi1001_r, psi1001_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
                        psi1000_r, psi1000_i, psi1001_r, psi1001_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_gate(
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(3,0), 1**0 and 1**1
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_gate(
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==1: # (c,t)=(3,1), 1*0* and 1*1*
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi1000_r, psi1000_i, psi1010_r, psi1010_i = _apply_1q_gate(
                        psi1000_r, psi1000_i, psi1010_r, psi1010_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1000_r, adj1000_i, adj1010_r, adj1010_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj1000_r, adj1000_i, adj1010_r, adj1010_i,
                        psi1000_r, psi1000_i, psi1010_r, psi1010_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_gate(
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1011_r, adj1011_i,
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(3,1), 1*0* and 1*1*
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_gate(
                        psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1110_r, adj1110_i,
                        psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1101_r, adj1101_i, adj1111_r, adj1111_i,
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==2, (c,t)=(3,2), 10** and 11**
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi1000_r, psi1000_i, psi1100_r, psi1100_i = _apply_1q_gate(
                        psi1000_r, psi1000_i, psi1100_r, psi1100_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1000_r, adj1000_i, adj1100_r, adj1100_i, grad_theta_real_00 = _backward_controlled_1q_for_2q( # c0t1
                        adj1000_r, adj1000_i, adj1100_r, adj1100_i,
                        psi1000_r, psi1000_i, psi1100_r, psi1100_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_gate(
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i, grad_theta_real_01 = _backward_controlled_1q_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1101_r, adj1101_i,
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(3,2), 10** and 11**
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_gate(
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1110_r, adj1110_i,
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_gate(
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_for_2q( # c0t1
                        adj1011_r, adj1011_i, adj1111_r, adj1111_i,
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
        elif current_gate_id==14: # crz(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged, but required for calculating gradients
            # rz on (psi01, psi11)
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rz_vec(current_theta)
            # load  U
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            if local_target0_id==0:
                if local_target1_id==1: # (c,t)=(0,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0001_r, psi0001_i, psi0011_r, psi0011_i = _apply_1q_diag_gate(
                        psi0001_r, psi0001_i, psi0011_r, psi0011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0001_r, adj0001_i, adj0011_r, adj0011_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0001_r, adj0001_i, adj0011_r, adj0011_i,
                        psi0001_r, psi0001_i, psi0011_r, psi0011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj0111_r, adj0111_i,
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1011_r, adj1011_i,
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1101_r, adj1101_i, adj1111_r, adj1111_i,
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==2: # (c,t)=(0,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0001_r, psi0001_i, psi0101_r, psi0101_i = _apply_1q_diag_gate(
                        psi0001_r, psi0001_i, psi0101_r, psi0101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0001_r, adj0001_i, adj0101_r, adj0101_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0001_r, adj0001_i, adj0101_r, adj0101_i,
                        psi0001_r, psi0001_i, psi0101_r, psi0101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj0111_r, adj0111_i,
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1101_r, adj1101_i,
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1011_r, adj1011_i, adj1111_r, adj1111_i,
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==3:, (c,t)=(0,3), 0**1 and 1**1
                    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_diag_gate(
                        psi0001_r, psi0001_i, psi1001_r, psi1001_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0001_r, adj0001_i, adj1001_r, adj1001_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0001_r, adj0001_i, adj1001_r, adj1001_i,
                        psi0001_r, psi0001_i, psi1001_r, psi1001_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj1011_r, adj1011_i,
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #(c,t)=(0,3), 0**1 and 1**1 
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj1101_r, adj1101_i,
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0111_r, adj0111_i, adj1111_r, adj1111_i,
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11                    
            elif local_target0_id==1:
                if local_target1_id==0: # (c,t)=(1,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0010_r, psi0010_i, psi0011_r, psi0011_i = _apply_1q_diag_gate(
                        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0010_r, adj0010_i, adj0011_r, adj0011_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==2: # local_target1_id==2 (c,t)=(1,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0010_r, psi0010_i, psi0110_r, psi0110_i = _apply_1q_diag_gate(
                        psi0010_r, psi0010_i, psi0110_r, psi0110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    # 2,6
                    adj0010_r, adj0010_i, adj0110_r, adj0110_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0010_r, adj0010_i, adj0110_r, adj0110_i,
                        psi0010_r, psi0010_i, psi0110_r, psi0110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    # 3, 7
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj0111_r, adj0111_i,
                        psi0011_r, psi0011_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1110_r, adj1110_i,
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1011_r, adj1011_i, adj1111_r, adj1111_i,
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )                    
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==3, (c,t)=(1,3), 0*1* and 1*1*
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_diag_gate(
                        psi0010_r, psi0010_i, psi1010_r, psi1010_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    # 2,6
                    adj0010_r, adj0010_i, adj1010_r, adj1010_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0010_r, adj0010_i, adj1010_r, adj1010_i,
                        psi0010_r, psi0010_i, psi1010_r, psi1010_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    # 3, 7
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0011_r, adj0011_i, adj1011_r, adj1011_i,
                        psi0011_r, psi0011_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # (c,t)=(1,3), 0*1* and 1*1*
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i,
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i,
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )                    
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
            elif local_target0_id==2:
                if local_target1_id==0: # (c,t)=(2,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i = _apply_1q_diag_gate(
                        psi0100_r, psi0100_i, psi0101_r, psi0101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0100_r, adj0100_i, adj0101_r, adj0101_i,
                        psi0100_r, psi0100_i, psi0101_r, psi0101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj0111_r, adj0111_i,
                        psi0110_r, psi0110_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    # 
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==1: # local_target1_id==1 (c,t)=(2,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0100_r, psi0100_i, psi0110_r, psi0110_i = _apply_1q_diag_gate(
                        psi0100_r, psi0100_i, psi0110_r, psi0110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0100_r, adj0100_i, adj0110_r, adj0110_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0100_r, adj0100_i, adj0110_r, adj0110_i,
                        psi0100_r, psi0100_i, psi0110_r, psi0110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj0111_r, adj0111_i,
                        psi0101_r, psi0101_i, psi0111_r, psi0111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(
                        psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1110_r, adj1110_i,
                        psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1101_r, adj1101_i, adj1111_r, adj1111_i,
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==3, (c,t)=(2,3), 01** and 11**
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_diag_gate(
                        psi0100_r, psi0100_i, psi1100_r, psi1100_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0100_r, adj0100_i, adj1100_r, adj1100_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0100_r, adj0100_i, adj1100_r, adj1100_i,
                        psi0100_r, psi0100_i, psi1100_r, psi1100_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0101_r, adj0101_i, adj1101_r, adj1101_i,
                        psi0101_r, psi0101_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(2,3), 01** and 11**
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(
                        psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0110_r, adj0110_i, adj1110_r, adj1110_i,
                        psi0110_r, psi0110_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj0111_r, adj0111_i, adj1111_r, adj1111_i,
                        psi0111_r, psi0111_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
            else: # c3
                if local_target1_id==0: # (c,t)=(3,0), 1**0 and 1**1
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i = _apply_1q_diag_gate(
                        psi1000_r, psi1000_i, psi1001_r, psi1001_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1000_r, adj1000_i, adj1001_r, adj1001_i,
                        psi1000_r, psi1000_i, psi1001_r, psi1001_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(3,0), 1**0 and 1**1
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1101_r, adj1101_i,
                        psi1100_r, psi1100_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1110_r, adj1110_i, adj1111_r, adj1111_i,
                        psi1110_r, psi1110_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                elif local_target1_id==1: # (c,t)=(3,1), 1*0* and 1*1*
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi1000_r, psi1000_i, psi1010_r, psi1010_i = _apply_1q_diag_gate(
                        psi1000_r, psi1000_i, psi1010_r, psi1010_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1000_r, adj1000_i, adj1010_r, adj1010_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1000_r, adj1000_i, adj1010_r, adj1010_i,
                        psi1000_r, psi1000_i, psi1010_r, psi1010_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1011_r, adj1011_i,
                        psi1001_r, psi1001_i, psi1011_r, psi1011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(3,1), 1*0* and 1*1*
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(
                        psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1100_r, adj1100_i, adj1110_r, adj1110_i,
                        psi1100_r, psi1100_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1101_r, adj1101_i, adj1111_r, adj1111_i,
                        psi1101_r, psi1101_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
                else: # local_target1_id==2, (c,t)=(3,2), 10** and 11**
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi1000_r, psi1000_i, psi1100_r, psi1100_i = _apply_1q_diag_gate(
                        psi1000_r, psi1000_i, psi1100_r, psi1100_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1000_r, adj1000_i, adj1100_r, adj1100_i, grad_theta_real_00 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1000_r, adj1000_i, adj1100_r, adj1100_i,
                        psi1000_r, psi1000_i, psi1100_r, psi1100_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i, grad_theta_real_01 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1001_r, adj1001_i, adj1101_r, adj1101_i,
                        psi1001_r, psi1001_i, psi1101_r, psi1101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    #  (c,t)=(3,2), 10** and 11**
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i, grad_theta_real_10 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1010_r, adj1010_i, adj1110_r, adj1110_i,
                        psi1010_r, psi1010_i, psi1110_r, psi1110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i, grad_theta_real_11 = _backward_controlled_1q_diag_for_2q( # c0t1
                        adj1011_r, adj1011_i, adj1111_r, adj1111_i,
                        psi1011_r, psi1011_i, psi1111_r, psi1111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
        elif current_gate_id==18: # cp(t1,t2)
            # cos(t)+isin(t) => -sin(t)+icos(t)
            c = tl.cos(current_theta)
            s = tl.sin(current_theta)
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011, **11
                # U^dagger |psi>
                psi0011_r, psi0011_i = _multiply_complex_numbers(psi0011_r, psi0011_i, c, -s)
                psi0111_r, psi0111_i = _multiply_complex_numbers(psi0111_r, psi0111_i, c, -s)
                psi1011_r, psi1011_i = _multiply_complex_numbers(psi1011_r, psi1011_i, c, -s)
                psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi0011_r, tmp_psi0011_i = _multiply_complex_numbers(-s, c, psi0011_r, psi0011_i)
                tmp_psi0111_r, tmp_psi0111_i = _multiply_complex_numbers(-s, c, psi0111_r, psi0111_i)
                tmp_psi1011_r, tmp_psi1011_i = _multiply_complex_numbers(-s, c, psi1011_r, psi1011_i)
                tmp_psi1111_r, tmp_psi1111_i = _multiply_complex_numbers(-s, c, psi1111_r, psi1111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj0011_r, -adj0011_i, tmp_psi0011_r, tmp_psi0011_i) \
                                + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, tmp_psi0111_r, tmp_psi0111_i) \
                                + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, tmp_psi1011_r, tmp_psi1011_i) \
                                + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, tmp_psi1111_r, tmp_psi1111_i)
                # U^dagger |adj>
                adj0011_r, adj0011_i = _multiply_complex_numbers(adj0011_r, adj0011_i, c, -s)
                adj0111_r, adj0111_i = _multiply_complex_numbers(adj0111_r, adj0111_i, c, -s)
                adj1011_r, adj1011_i = _multiply_complex_numbers(adj1011_r, adj1011_i, c, -s)
                adj1111_r, adj1111_i = _multiply_complex_numbers(adj1111_r, adj1111_i, c, -s)
            elif flag==5: # b0101, *1*1
                # U^dagger |psi>
                psi0101_r, psi0101_i = _multiply_complex_numbers(psi0101_r, psi0101_i, c, -s)
                psi0111_r, psi0111_i = _multiply_complex_numbers(psi0111_r, psi0111_i, c, -s)
                psi1101_r, psi1101_i = _multiply_complex_numbers(psi1101_r, psi1101_i, c, -s)
                psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi0101_r, tmp_psi0101_i = _multiply_complex_numbers(-s, c, psi0101_r, psi0101_i)
                tmp_psi0111_r, tmp_psi0111_i = _multiply_complex_numbers(-s, c, psi0111_r, psi0111_i)
                tmp_psi1101_r, tmp_psi1101_i = _multiply_complex_numbers(-s, c, psi1101_r, psi1101_i)
                tmp_psi1111_r, tmp_psi1111_i = _multiply_complex_numbers(-s, c, psi1111_r, psi1111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj0101_r, -adj0101_i, tmp_psi0101_r, tmp_psi0101_i) \
                                + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, tmp_psi0111_r, tmp_psi0111_i) \
                                + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, tmp_psi1101_r, tmp_psi1101_i) \
                                + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, tmp_psi1111_r, tmp_psi1111_i)
                # U^dagger |adj>
                adj0101_r, adj0101_i = _multiply_complex_numbers(adj0101_r, adj0101_i, c, -s)
                adj0111_r, adj0111_i = _multiply_complex_numbers(adj0111_r, adj0111_i, c, -s)
                adj1101_r, adj1101_i = _multiply_complex_numbers(adj1101_r, adj1101_i, c, -s)
                adj1111_r, adj1111_i = _multiply_complex_numbers(adj1111_r, adj1111_i, c, -s)
            elif flag==9: # b1001, 1**1
                # U^dagger |psi>
                psi1001_r, psi1001_i = _multiply_complex_numbers(psi1001_r, psi1001_i, c, -s)
                psi1011_r, psi1011_i = _multiply_complex_numbers(psi1011_r, psi1011_i, c, -s)
                psi1101_r, psi1101_i = _multiply_complex_numbers(psi1101_r, psi1101_i, c, -s)
                psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi1001_r, tmp_psi1001_i = _multiply_complex_numbers(-s, c, psi1001_r, psi1001_i)
                tmp_psi1011_r, tmp_psi1011_i = _multiply_complex_numbers(-s, c, psi1011_r, psi1011_i)
                tmp_psi1101_r, tmp_psi1101_i = _multiply_complex_numbers(-s, c, psi1101_r, psi1101_i)
                tmp_psi1111_r, tmp_psi1111_i = _multiply_complex_numbers(-s, c, psi1111_r, psi1111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj1001_r, -adj1001_i, tmp_psi1001_r, tmp_psi1001_i) \
                                + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, tmp_psi1011_r, tmp_psi1011_i) \
                                + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, tmp_psi1101_r, tmp_psi1101_i) \
                                + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, tmp_psi1111_r, tmp_psi1111_i)
                # U^dagger |adj>
                adj1001_r, adj1001_i = _multiply_complex_numbers(adj1001_r, adj1001_i, c, -s)
                adj1011_r, adj1011_i = _multiply_complex_numbers(adj1011_r, adj1011_i, c, -s)
                adj1101_r, adj1101_i = _multiply_complex_numbers(adj1101_r, adj1101_i, c, -s)
                adj1111_r, adj1111_i = _multiply_complex_numbers(adj1111_r, adj1111_i, c, -s)
            elif flag==6: # b0110, *11*
                psi0110_r, psi0110_i = _multiply_complex_numbers(psi0110_r, psi0110_i, c, -s)
                psi0111_r, psi0111_i = _multiply_complex_numbers(psi0111_r, psi0111_i, c, -s)
                psi1110_r, psi1110_i = _multiply_complex_numbers(psi1110_r, psi1110_i, c, -s)
                psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi0110_r, tmp_psi0110_i = _multiply_complex_numbers(-s, c, psi0110_r, psi0110_i)
                tmp_psi0111_r, tmp_psi0111_i = _multiply_complex_numbers(-s, c, psi0111_r, psi0111_i)
                tmp_psi1110_r, tmp_psi1110_i = _multiply_complex_numbers(-s, c, psi1110_r, psi1110_i)
                tmp_psi1111_r, tmp_psi1111_i = _multiply_complex_numbers(-s, c, psi1111_r, psi1111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj0110_r, -adj0110_i, tmp_psi0110_r, tmp_psi0110_i) \
                                + _multiply_complex_numbers_real(adj0111_r, -adj0111_i, tmp_psi0111_r, tmp_psi0111_i) \
                                + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, tmp_psi1110_r, tmp_psi1110_i) \
                                + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, tmp_psi1111_r, tmp_psi1111_i)
                # U^dagger |adj>
                adj0110_r, adj0110_i = _multiply_complex_numbers(adj0110_r, adj0110_i, c, -s)
                adj0111_r, adj0111_i = _multiply_complex_numbers(adj0111_r, adj0111_i, c, -s)
                adj1110_r, adj1110_i = _multiply_complex_numbers(adj1110_r, adj1110_i, c, -s)
                adj1111_r, adj1111_i = _multiply_complex_numbers(adj1111_r, adj1111_i, c, -s)
            elif flag==10: # b1010, 1*1*
                # U^dagger |psi>
                psi1010_r, psi1010_i = _multiply_complex_numbers(psi1010_r, psi1010_i, c, -s)
                psi1011_r, psi1011_i = _multiply_complex_numbers(psi1011_r, psi1011_i, c, -s)
                psi1110_r, psi1110_i = _multiply_complex_numbers(psi1110_r, psi1110_i, c, -s)
                psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi1010_r, tmp_psi1010_i = _multiply_complex_numbers(-s, c, psi1010_r, psi1010_i)
                tmp_psi1011_r, tmp_psi1011_i = _multiply_complex_numbers(-s, c, psi1011_r, psi1011_i)
                tmp_psi1110_r, tmp_psi1110_i = _multiply_complex_numbers(-s, c, psi1110_r, psi1110_i)
                tmp_psi1111_r, tmp_psi1111_i = _multiply_complex_numbers(-s, c, psi1111_r, psi1111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj1010_r, -adj1010_i, tmp_psi1010_r, tmp_psi1010_i) \
                                + _multiply_complex_numbers_real(adj1011_r, -adj1011_i, tmp_psi1011_r, tmp_psi1011_i) \
                                + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, tmp_psi1110_r, tmp_psi1110_i) \
                                + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, tmp_psi1111_r, tmp_psi1111_i)
                # U^dagger |adj>
                adj1010_r, adj1010_i = _multiply_complex_numbers(adj1010_r, adj1010_i, c, -s)
                adj1011_r, adj1011_i = _multiply_complex_numbers(adj1011_r, adj1011_i, c, -s)
                adj1110_r, adj1110_i = _multiply_complex_numbers(adj1110_r, adj1110_i, c, -s)
                adj1111_r, adj1111_i = _multiply_complex_numbers(adj1111_r, adj1111_i, c, -s)
            else: # b1100, 11**
                # U^dagger |psi>
                psi1100_r, psi1100_i = _multiply_complex_numbers(psi1100_r, psi1100_i, c, -s)
                psi1101_r, psi1101_i = _multiply_complex_numbers(psi1101_r, psi1101_i, c, -s)
                psi1110_r, psi1110_i = _multiply_complex_numbers(psi1110_r, psi1110_i, c, -s)
                psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi1100_r, tmp_psi1100_i = _multiply_complex_numbers(-s, c, psi1100_r, psi1100_i)
                tmp_psi1101_r, tmp_psi1101_i = _multiply_complex_numbers(-s, c, psi1101_r, psi1101_i)
                tmp_psi1110_r, tmp_psi1110_i = _multiply_complex_numbers(-s, c, psi1110_r, psi1110_i)
                tmp_psi1111_r, tmp_psi1111_i = _multiply_complex_numbers(-s, c, psi1111_r, psi1111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj1100_r, -adj1100_i, tmp_psi1100_r, tmp_psi1100_i) \
                                + _multiply_complex_numbers_real(adj1101_r, -adj1101_i, tmp_psi1101_r, tmp_psi1101_i) \
                                + _multiply_complex_numbers_real(adj1110_r, -adj1110_i, tmp_psi1110_r, tmp_psi1110_i) \
                                + _multiply_complex_numbers_real(adj1111_r, -adj1111_i, tmp_psi1111_r, tmp_psi1111_i)
                # U^dagger |adj>
                adj1100_r, adj1100_i = _multiply_complex_numbers(adj1100_r, adj1100_i, c, -s)
                adj1101_r, adj1101_i = _multiply_complex_numbers(adj1101_r, adj1101_i, c, -s)
                adj1110_r, adj1110_i = _multiply_complex_numbers(adj1110_r, adj1110_i, c, -s)
                adj1111_r, adj1111_i = _multiply_complex_numbers(adj1111_r, adj1111_i, c, -s)
        ### constant gates ###
        elif current_gate_id==100: # X
            if local_target0_id==0:
                psi0000_r, psi0000_i, psi0001_r, psi0001_i = psi0001_r, psi0001_i, psi0000_r, psi0000_i
                psi0010_r, psi0010_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0010_r, psi0010_i
                psi0100_r, psi0100_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0100_r, psi0100_i
                psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                psi1000_r, psi1000_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi1000_r, psi1000_i
                psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                adj0000_r, adj0000_i, adj0001_r, adj0001_i = adj0001_r, adj0001_i, adj0000_r, adj0000_i
                adj0010_r, adj0010_i, adj0011_r, adj0011_i = adj0011_r, adj0011_i, adj0010_r, adj0010_i
                adj0100_r, adj0100_i, adj0101_r, adj0101_i = adj0101_r, adj0101_i, adj0100_r, adj0100_i
                adj0110_r, adj0110_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0110_r, adj0110_i
                adj1000_r, adj1000_i, adj1001_r, adj1001_i = adj1001_r, adj1001_i, adj1000_r, adj1000_i
                adj1010_r, adj1010_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1010_r, adj1010_i
                adj1100_r, adj1100_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1100_r, adj1100_i
                adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
            elif local_target0_id==1:
                psi0000_r, psi0000_i, psi0010_r, psi0010_i = psi0010_r, psi0010_i, psi0000_r, psi0000_i
                psi0001_r, psi0001_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0001_r, psi0001_i
                psi0100_r, psi0100_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0100_r, psi0100_i
                psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                psi1000_r, psi1000_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi1000_r, psi1000_i
                psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                adj0000_r, adj0000_i, adj0010_r, adj0010_i = adj0010_r, adj0010_i, adj0000_r, adj0000_i
                adj0001_r, adj0001_i, adj0011_r, adj0011_i = adj0011_r, adj0011_i, adj0001_r, adj0001_i
                adj0100_r, adj0100_i, adj0110_r, adj0110_i = adj0110_r, adj0110_i, adj0100_r, adj0100_i
                adj0101_r, adj0101_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0101_r, adj0101_i
                adj1000_r, adj1000_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj1000_r, adj1000_i
                adj1001_r, adj1001_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1001_r, adj1001_i
                adj1100_r, adj1100_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1100_r, adj1100_i
                adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
            elif local_target0_id==2:
                psi0000_r, psi0000_i, psi0100_r, psi0100_i = psi0100_r, psi0100_i, psi0000_r, psi0000_i
                psi0001_r, psi0001_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0001_r, psi0001_i
                psi0010_r, psi0010_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                psi1000_r, psi1000_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1000_r, psi1000_i
                psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                adj0000_r, adj0000_i, adj0100_r, adj0100_i = adj0100_r, adj0100_i, adj0000_r, adj0000_i
                adj0001_r, adj0001_i, adj0101_r, adj0101_i = adj0101_r, adj0101_i, adj0001_r, adj0001_i
                adj0010_r, adj0010_i, adj0110_r, adj0110_i = adj0110_r, adj0110_i, adj0010_r, adj0010_i
                adj0011_r, adj0011_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0011_r, adj0011_i
                adj1000_r, adj1000_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj1000_r, adj1000_i
                adj1001_r, adj1001_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1001_r, adj1001_i
                adj1010_r, adj1010_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1010_r, adj1010_i
                adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
            else:
                psi0000_r, psi0000_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0000_r, psi0000_i
                psi0001_r, psi0001_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0001_r, psi0001_i
                psi0010_r, psi0010_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                psi0100_r, psi0100_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0100_r, psi0100_i
                psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                adj0000_r, adj0000_i, adj1000_r, adj1000_i = adj1000_r, adj1000_i, adj0000_r, adj0000_i
                adj0001_r, adj0001_i, adj1001_r, adj1001_i = adj1001_r, adj1001_i, adj0001_r, adj0001_i
                adj0010_r, adj0010_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj0010_r, adj0010_i
                adj0011_r, adj0011_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj0011_r, adj0011_i
                adj0100_r, adj0100_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj0100_r, adj0100_i
                adj0101_r, adj0101_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj0101_r, adj0101_i
                adj0110_r, adj0110_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj0110_r, adj0110_i
                adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==101: # Y
            if local_target0_id==0:
                psi0000_r, psi0000_i, psi0001_r, psi0001_i = psi0001_i, -psi0001_r, -psi0000_i, psi0000_r
                psi0010_r, psi0010_i, psi0011_r, psi0011_i = psi0011_i, -psi0011_r, -psi0010_i, psi0010_r
                psi0100_r, psi0100_i, psi0101_r, psi0101_i = psi0101_i, -psi0101_r, -psi0100_i, psi0100_r
                psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_i, -psi0111_r, -psi0110_i, psi0110_r
                psi1000_r, psi1000_i, psi1001_r, psi1001_i = psi1001_i, -psi1001_r, -psi1000_i, psi1000_r
                psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_i, -psi1011_r, -psi1010_i, psi1010_r
                psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_i, -psi1101_r, -psi1100_i, psi1100_r
                psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi1110_i, psi1110_r
                adj0000_r, adj0000_i, adj0001_r, adj0001_i = adj0001_i, -adj0001_r, -adj0000_i, adj0000_r
                adj0010_r, adj0010_i, adj0011_r, adj0011_i = adj0011_i, -adj0011_r, -adj0010_i, adj0010_r
                adj0100_r, adj0100_i, adj0101_r, adj0101_i = adj0101_i, -adj0101_r, -adj0100_i, adj0100_r
                adj0110_r, adj0110_i, adj0111_r, adj0111_i = adj0111_i, -adj0111_r, -adj0110_i, adj0110_r
                adj1000_r, adj1000_i, adj1001_r, adj1001_i = adj1001_i, -adj1001_r, -adj1000_i, adj1000_r
                adj1010_r, adj1010_i, adj1011_r, adj1011_i = adj1011_i, -adj1011_r, -adj1010_i, adj1010_r
                adj1100_r, adj1100_i, adj1101_r, adj1101_i = adj1101_i, -adj1101_r, -adj1100_i, adj1100_r
                adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_i, -adj1111_r, -adj1110_i, adj1110_r 
            elif local_target0_id==1:
                psi0000_r, psi0000_i, psi0010_r, psi0010_i = psi0010_i, -psi0010_r, -psi0000_i, psi0000_r
                psi0001_r, psi0001_i, psi0011_r, psi0011_i = psi0011_i, -psi0011_r, -psi0001_i, psi0001_r
                psi0100_r, psi0100_i, psi0110_r, psi0110_i = psi0110_i, -psi0110_r, -psi0100_i, psi0100_r
                psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_i, -psi0111_r, -psi0101_i, psi0101_r
                psi1000_r, psi1000_i, psi1010_r, psi1010_i = psi1010_i, -psi1010_r, -psi1000_i, psi1000_r
                psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_i, -psi1011_r, -psi1001_i, psi1001_r
                psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_i, -psi1110_r, -psi1100_i, psi1100_r
                psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi1101_i, psi1101_r
                adj0000_r, adj0000_i, adj0010_r, adj0010_i = adj0010_i, -adj0010_r, -adj0000_i, adj0000_r
                adj0001_r, adj0001_i, adj0011_r, adj0011_i = adj0011_i, -adj0011_r, -adj0001_i, adj0001_r
                adj0100_r, adj0100_i, adj0110_r, adj0110_i = adj0110_i, -adj0110_r, -adj0100_i, adj0100_r
                adj0101_r, adj0101_i, adj0111_r, adj0111_i = adj0111_i, -adj0111_r, -adj0101_i, adj0101_r
                adj1000_r, adj1000_i, adj1010_r, adj1010_i = adj1010_i, -adj1010_r, -adj1000_i, adj1000_r
                adj1001_r, adj1001_i, adj1011_r, adj1011_i = adj1011_i, -adj1011_r, -adj1001_i, adj1001_r
                adj1100_r, adj1100_i, adj1110_r, adj1110_i = adj1110_i, -adj1110_r, -adj1100_i, adj1100_r
                adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_i, -adj1111_r, -adj1101_i, adj1101_r
            elif local_target0_id==2:
                psi0000_r, psi0000_i, psi0100_r, psi0100_i = psi0100_i, -psi0100_r, -psi0000_i, psi0000_r
                psi0001_r, psi0001_i, psi0101_r, psi0101_i = psi0101_i, -psi0101_r, -psi0001_i, psi0001_r
                psi0010_r, psi0010_i, psi0110_r, psi0110_i = psi0110_i, -psi0110_r, -psi0010_i, psi0010_r
                psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_i, -psi0111_r, -psi0011_i, psi0011_r
                psi1000_r, psi1000_i, psi1100_r, psi1100_i = psi1100_i, -psi1100_r, -psi1000_i, psi1000_r
                psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_i, -psi1101_r, -psi1001_i, psi1001_r
                psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_i, -psi1110_r, -psi1010_i, psi1010_r
                psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi1011_i, psi1011_r
                adj0000_r, adj0000_i, adj0100_r, adj0100_i = adj0100_i, -adj0100_r, -adj0000_i, adj0000_r
                adj0001_r, adj0001_i, adj0101_r, adj0101_i = adj0101_i, -adj0101_r, -adj0001_i, adj0001_r
                adj0010_r, adj0010_i, adj0110_r, adj0110_i = adj0110_i, -adj0110_r, -adj0010_i, adj0010_r
                adj0011_r, adj0011_i, adj0111_r, adj0111_i = adj0111_i, -adj0111_r, -adj0011_i, adj0011_r
                adj1000_r, adj1000_i, adj1100_r, adj1100_i = adj1100_i, -adj1100_r, -adj1000_i, adj1000_r
                adj1001_r, adj1001_i, adj1101_r, adj1101_i = adj1101_i, -adj1101_r, -adj1001_i, adj1001_r
                adj1010_r, adj1010_i, adj1110_r, adj1110_i = adj1110_i, -adj1110_r, -adj1010_i, adj1010_r
                adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_i, -adj1111_r, -adj1011_i, adj1011_r
            else:
                psi0000_r, psi0000_i, psi1000_r, psi1000_i = psi1000_i, -psi1000_r, -psi0000_i, psi0000_r
                psi0001_r, psi0001_i, psi1001_r, psi1001_i = psi1001_i, -psi1001_r, -psi0001_i, psi0001_r
                psi0010_r, psi0010_i, psi1010_r, psi1010_i = psi1010_i, -psi1010_r, -psi0010_i, psi0010_r
                psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_i, -psi1011_r, -psi0011_i, psi0011_r
                psi0100_r, psi0100_i, psi1100_r, psi1100_i = psi1100_i, -psi1100_r, -psi0100_i, psi0100_r
                psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_i, -psi1101_r, -psi0101_i, psi0101_r
                psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_i, -psi1110_r, -psi0110_i, psi0110_r
                psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi0111_i, psi0111_r
                adj0000_r, adj0000_i, adj1000_r, adj1000_i = adj1000_i, -adj1000_r, -adj0000_i, adj0000_r
                adj0001_r, adj0001_i, adj1001_r, adj1001_i = adj1001_i, -adj1001_r, -adj0001_i, adj0001_r
                adj0010_r, adj0010_i, adj1010_r, adj1010_i = adj1010_i, -adj1010_r, -adj0010_i, adj0010_r
                adj0011_r, adj0011_i, adj1011_r, adj1011_i = adj1011_i, -adj1011_r, -adj0011_i, adj0011_r
                adj0100_r, adj0100_i, adj1100_r, adj1100_i = adj1100_i, -adj1100_r, -adj0100_i, adj0100_r
                adj0101_r, adj0101_i, adj1101_r, adj1101_i = adj1101_i, -adj1101_r, -adj0101_i, adj0101_r
                adj0110_r, adj0110_i, adj1110_r, adj1110_i = adj1110_i, -adj1110_r, -adj0110_i, adj0110_r
                adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_i, -adj1111_r, -adj0111_i, adj0111_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==102: # Z
            if local_target0_id==0:
                psi0001_r, psi0001_i = -psi0001_r, -psi0001_i
                psi0011_r, psi0011_i = -psi0011_r, -psi0011_i
                psi0101_r, psi0101_i = -psi0101_r, -psi0101_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1001_r, psi1001_i = -psi1001_r, -psi1001_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj0001_r, adj0001_i = -adj0001_r, -adj0001_i
                adj0011_r, adj0011_i = -adj0011_r, -adj0011_i
                adj0101_r, adj0101_i = -adj0101_r, -adj0101_i
                adj0111_r, adj0111_i = -adj0111_r, -adj0111_i
                adj1001_r, adj1001_i = -adj1001_r, -adj1001_i
                adj1011_r, adj1011_i = -adj1011_r, -adj1011_i
                adj1101_r, adj1101_i = -adj1101_r, -adj1101_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            elif local_target0_id==1:
                psi0010_r, psi0010_i = -psi0010_r, -psi0010_i
                psi0011_r, psi0011_i = -psi0011_r, -psi0011_i
                psi0110_r, psi0110_i = -psi0110_r, -psi0110_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1010_r, psi1010_i = -psi1010_r, -psi1010_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj0010_r, adj0010_i = -adj0010_r, -adj0010_i
                adj0011_r, adj0011_i = -adj0011_r, -adj0011_i
                adj0110_r, adj0110_i = -adj0110_r, -adj0110_i
                adj0111_r, adj0111_i = -adj0111_r, -adj0111_i
                adj1010_r, adj1010_i = -adj1010_r, -adj1010_i
                adj1011_r, adj1011_i = -adj1011_r, -adj1011_i
                adj1110_r, adj1110_i = -adj1110_r, -adj1110_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            elif local_target0_id==2:
                psi0100_r, psi0100_i = -psi0100_r, -psi0100_i
                psi0101_r, psi0101_i = -psi0101_r, -psi0101_i
                psi0110_r, psi0110_i = -psi0110_r, -psi0110_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1100_r, psi1100_i = -psi1100_r, -psi1100_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj0100_r, adj0100_i = -adj0100_r, -adj0100_i
                adj0101_r, adj0101_i = -adj0101_r, -adj0101_i
                adj0110_r, adj0110_i = -adj0110_r, -adj0110_i
                adj0111_r, adj0111_i = -adj0111_r, -adj0111_i
                adj1100_r, adj1100_i = -adj1100_r, -adj1100_i
                adj1101_r, adj1101_i = -adj1101_r, -adj1101_i
                adj1110_r, adj1110_i = -adj1110_r, -adj1110_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            else:
                psi1000_r, psi1000_i = -psi1000_r, -psi1000_i
                psi1001_r, psi1001_i = -psi1001_r, -psi1001_i
                psi1010_r, psi1010_i = -psi1010_r, -psi1010_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1100_r, psi1100_i = -psi1100_r, -psi1100_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj1000_r, adj1000_i = -adj1000_r, -adj1000_i
                adj1001_r, adj1001_i = -adj1001_r, -adj1001_i
                adj1010_r, adj1010_i = -adj1010_r, -adj1010_i
                adj1011_r, adj1011_i = -adj1011_r, -adj1011_i
                adj1100_r, adj1100_i = -adj1100_r, -adj1100_i
                adj1101_r, adj1101_i = -adj1101_r, -adj1101_i
                adj1110_r, adj1110_i = -adj1110_r, -adj1110_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==103: # S
            # apply Sdag (backward)
            if local_target0_id==0:
                psi0001_r, psi0001_i = psi0001_i, -psi0001_r
                psi0011_r, psi0011_i = psi0011_i, -psi0011_r
                psi0101_r, psi0101_i = psi0101_i, -psi0101_r
                psi0111_r, psi0111_i = psi0111_i, -psi0111_r
                psi1001_r, psi1001_i = psi1001_i, -psi1001_r
                psi1011_r, psi1011_i = psi1011_i, -psi1011_r
                psi1101_r, psi1101_i = psi1101_i, -psi1101_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
                adj0001_r, adj0001_i = adj0001_i, -adj0001_r
                adj0011_r, adj0011_i = adj0011_i, -adj0011_r
                adj0101_r, adj0101_i = adj0101_i, -adj0101_r
                adj0111_r, adj0111_i = adj0111_i, -adj0111_r
                adj1001_r, adj1001_i = adj1001_i, -adj1001_r
                adj1011_r, adj1011_i = adj1011_i, -adj1011_r
                adj1101_r, adj1101_i = adj1101_i, -adj1101_r
                adj1111_r, adj1111_i = adj1111_i, -adj1111_r
            elif local_target0_id==1:
                psi0010_r, psi0010_i = psi0010_i, -psi0010_r
                psi0011_r, psi0011_i = psi0011_i, -psi0011_r
                psi0110_r, psi0110_i = psi0110_i, -psi0110_r
                psi0111_r, psi0111_i = psi0111_i, -psi0111_r
                psi1010_r, psi1010_i = psi1010_i, -psi1010_r
                psi1011_r, psi1011_i = psi1011_i, -psi1011_r
                psi1110_r, psi1110_i = psi1110_i, -psi1110_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
                adj0010_r, adj0010_i = adj0010_i, -adj0010_r
                adj0011_r, adj0011_i = adj0011_i, -adj0011_r
                adj0110_r, adj0110_i = adj0110_i, -adj0110_r
                adj0111_r, adj0111_i = adj0111_i, -adj0111_r
                adj1010_r, adj1010_i = adj1010_i, -adj1010_r
                adj1011_r, adj1011_i = adj1011_i, -adj1011_r
                adj1110_r, adj1110_i = adj1110_i, -adj1110_r
                adj1111_r, adj1111_i = adj1111_i, -adj1111_r
            elif local_target0_id==2:
                psi0100_r, psi0100_i = psi0100_i, -psi0100_r
                psi0101_r, psi0101_i = psi0101_i, -psi0101_r
                psi0110_r, psi0110_i = psi0110_i, -psi0110_r
                psi0111_r, psi0111_i = psi0111_i, -psi0111_r
                psi1100_r, psi1100_i = psi1100_i, -psi1100_r
                psi1101_r, psi1101_i = psi1101_i, -psi1101_r
                psi1110_r, psi1110_i = psi1110_i, -psi1110_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
                adj0100_r, adj0100_i = adj0100_i, -adj0100_r
                adj0101_r, adj0101_i = adj0101_i, -adj0101_r
                adj0110_r, adj0110_i = adj0110_i, -adj0110_r
                adj0111_r, adj0111_i = adj0111_i, -adj0111_r
                adj1100_r, adj1100_i = adj1100_i, -adj1100_r
                adj1101_r, adj1101_i = adj1101_i, -adj1101_r
                adj1110_r, adj1110_i = adj1110_i, -adj1110_r
                adj1111_r, adj1111_i = adj1111_i, -adj1111_r
            else:
                psi1000_r, psi1000_i = psi1000_i, -psi1000_r
                psi1001_r, psi1001_i = psi1001_i, -psi1001_r
                psi1010_r, psi1010_i = psi1010_i, -psi1010_r
                psi1011_r, psi1011_i = psi1011_i, -psi1011_r
                psi1100_r, psi1100_i = psi1100_i, -psi1100_r
                psi1101_r, psi1101_i = psi1101_i, -psi1101_r
                psi1110_r, psi1110_i = psi1110_i, -psi1110_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
                adj1000_r, adj1000_i = adj1000_i, -adj1000_r
                adj1001_r, adj1001_i = adj1001_i, -adj1001_r
                adj1010_r, adj1010_i = adj1010_i, -adj1010_r
                adj1011_r, adj1011_i = adj1011_i, -adj1011_r
                adj1100_r, adj1100_i = adj1100_i, -adj1100_r
                adj1101_r, adj1101_i = adj1101_i, -adj1101_r
                adj1110_r, adj1110_i = adj1110_i, -adj1110_r
                adj1111_r, adj1111_i = adj1111_i, -adj1111_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==104: # Sdag
            # apply S (backward)
            if local_target0_id==0:
                psi0001_r, psi0001_i = -psi0001_i, psi0001_r
                psi0011_r, psi0011_i = -psi0011_i, psi0011_r
                psi0101_r, psi0101_i = -psi0101_i, psi0101_r
                psi0111_r, psi0111_i = -psi0111_i, psi0111_r
                psi1001_r, psi1001_i = -psi1001_i, psi1001_r
                psi1011_r, psi1011_i = -psi1011_i, psi1011_r
                psi1101_r, psi1101_i = -psi1101_i, psi1101_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
                adj0001_r, adj0001_i = -adj0001_i, adj0001_r
                adj0011_r, adj0011_i = -adj0011_i, adj0011_r
                adj0101_r, adj0101_i = -adj0101_i, adj0101_r
                adj0111_r, adj0111_i = -adj0111_i, adj0111_r
                adj1001_r, adj1001_i = -adj1001_i, adj1001_r
                adj1011_r, adj1011_i = -adj1011_i, adj1011_r
                adj1101_r, adj1101_i = -adj1101_i, adj1101_r
                adj1111_r, adj1111_i = -adj1111_i, adj1111_r
            elif local_target0_id==1:
                psi0010_r, psi0010_i = -psi0010_i, psi0010_r
                psi0011_r, psi0011_i = -psi0011_i, psi0011_r
                psi0110_r, psi0110_i = -psi0110_i, psi0110_r
                psi0111_r, psi0111_i = -psi0111_i, psi0111_r
                psi1010_r, psi1010_i = -psi1010_i, psi1010_r
                psi1011_r, psi1011_i = -psi1011_i, psi1011_r
                psi1110_r, psi1110_i = -psi1110_i, psi1110_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
                adj0010_r, adj0010_i = -adj0010_i, adj0010_r
                adj0011_r, adj0011_i = -adj0011_i, adj0011_r
                adj0110_r, adj0110_i = -adj0110_i, adj0110_r
                adj0111_r, adj0111_i = -adj0111_i, adj0111_r
                adj1010_r, adj1010_i = -adj1010_i, adj1010_r
                adj1011_r, adj1011_i = -adj1011_i, adj1011_r
                adj1110_r, adj1110_i = -adj1110_i, adj1110_r
                adj1111_r, adj1111_i = -adj1111_i, adj1111_r
            elif local_target0_id==2:
                psi0100_r, psi0100_i = -psi0100_i, psi0100_r
                psi0101_r, psi0101_i = -psi0101_i, psi0101_r
                psi0110_r, psi0110_i = -psi0110_i, psi0110_r
                psi0111_r, psi0111_i = -psi0111_i, psi0111_r
                psi1100_r, psi1100_i = -psi1100_i, psi1100_r
                psi1101_r, psi1101_i = -psi1101_i, psi1101_r
                psi1110_r, psi1110_i = -psi1110_i, psi1110_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
                adj0100_r, adj0100_i = -adj0100_i, adj0100_r
                adj0101_r, adj0101_i = -adj0101_i, adj0101_r
                adj0110_r, adj0110_i = -adj0110_i, adj0110_r
                adj0111_r, adj0111_i = -adj0111_i, adj0111_r
                adj1100_r, adj1100_i = -adj1100_i, adj1100_r
                adj1101_r, adj1101_i = -adj1101_i, adj1101_r
                adj1110_r, adj1110_i = -adj1110_i, adj1110_r
                adj1111_r, adj1111_i = -adj1111_i, adj1111_r
            else:
                psi1000_r, psi1000_i = -psi1000_i, psi1000_r
                psi1001_r, psi1001_i = -psi1001_i, psi1001_r
                psi1010_r, psi1010_i = -psi1010_i, psi1010_r
                psi1011_r, psi1011_i = -psi1011_i, psi1011_r
                psi1100_r, psi1100_i = -psi1100_i, psi1100_r
                psi1101_r, psi1101_i = -psi1101_i, psi1101_r
                psi1110_r, psi1110_i = -psi1110_i, psi1110_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
                adj1000_r, adj1000_i = -adj1000_i, adj1000_r
                adj1001_r, adj1001_i = -adj1001_i, adj1001_r
                adj1010_r, adj1010_i = -adj1010_i, adj1010_r
                adj1011_r, adj1011_i = -adj1011_i, adj1011_r
                adj1100_r, adj1100_i = -adj1100_i, adj1100_r
                adj1101_r, adj1101_i = -adj1101_i, adj1101_r
                adj1110_r, adj1110_i = -adj1110_i, adj1110_r
                adj1111_r, adj1111_i = -adj1111_i, adj1111_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==105: # T
            INV_SQRT2 = 0.7071067811865475
            # apply Tdag (backward)
            if local_target0_id==0:
                psi0001_r, psi0001_i = INV_SQRT2*( psi0001_r+psi0001_i), INV_SQRT2*(-psi0001_r+psi0001_i)
                psi0011_r, psi0011_i = INV_SQRT2*( psi0011_r+psi0011_i), INV_SQRT2*(-psi0011_r+psi0011_i)
                psi0101_r, psi0101_i = INV_SQRT2*( psi0101_r+psi0101_i), INV_SQRT2*(-psi0101_r+psi0101_i)
                psi0111_r, psi0111_i = INV_SQRT2*( psi0111_r+psi0111_i), INV_SQRT2*(-psi0111_r+psi0111_i)
                psi1001_r, psi1001_i = INV_SQRT2*( psi1001_r+psi1001_i), INV_SQRT2*(-psi1001_r+psi1001_i)
                psi1011_r, psi1011_i = INV_SQRT2*( psi1011_r+psi1011_i), INV_SQRT2*(-psi1011_r+psi1011_i)
                psi1101_r, psi1101_i = INV_SQRT2*( psi1101_r+psi1101_i), INV_SQRT2*(-psi1101_r+psi1101_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
                adj0001_r, adj0001_i = INV_SQRT2*( adj0001_r+adj0001_i), INV_SQRT2*(-adj0001_r+adj0001_i)
                adj0011_r, adj0011_i = INV_SQRT2*( adj0011_r+adj0011_i), INV_SQRT2*(-adj0011_r+adj0011_i)
                adj0101_r, adj0101_i = INV_SQRT2*( adj0101_r+adj0101_i), INV_SQRT2*(-adj0101_r+adj0101_i)
                adj0111_r, adj0111_i = INV_SQRT2*( adj0111_r+adj0111_i), INV_SQRT2*(-adj0111_r+adj0111_i)
                adj1001_r, adj1001_i = INV_SQRT2*( adj1001_r+adj1001_i), INV_SQRT2*(-adj1001_r+adj1001_i)
                adj1011_r, adj1011_i = INV_SQRT2*( adj1011_r+adj1011_i), INV_SQRT2*(-adj1011_r+adj1011_i)
                adj1101_r, adj1101_i = INV_SQRT2*( adj1101_r+adj1101_i), INV_SQRT2*(-adj1101_r+adj1101_i)
                adj1111_r, adj1111_i = INV_SQRT2*( adj1111_r+adj1111_i), INV_SQRT2*(-adj1111_r+adj1111_i)
            elif local_target0_id==1:
                psi0010_r, psi0010_i = INV_SQRT2*( psi0010_r+psi0010_i), INV_SQRT2*(-psi0010_r+psi0010_i)
                psi0011_r, psi0011_i = INV_SQRT2*( psi0011_r+psi0011_i), INV_SQRT2*(-psi0011_r+psi0011_i)
                psi0110_r, psi0110_i = INV_SQRT2*( psi0110_r+psi0110_i), INV_SQRT2*(-psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*( psi0111_r+psi0111_i), INV_SQRT2*(-psi0111_r+psi0111_i)
                psi1010_r, psi1010_i = INV_SQRT2*( psi1010_r+psi1010_i), INV_SQRT2*(-psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*( psi1011_r+psi1011_i), INV_SQRT2*(-psi1011_r+psi1011_i)
                psi1110_r, psi1110_i = INV_SQRT2*( psi1110_r+psi1110_i), INV_SQRT2*(-psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
                adj0010_r, adj0010_i = INV_SQRT2*( adj0010_r+adj0010_i), INV_SQRT2*(-adj0010_r+adj0010_i)
                adj0011_r, adj0011_i = INV_SQRT2*( adj0011_r+adj0011_i), INV_SQRT2*(-adj0011_r+adj0011_i)
                adj0110_r, adj0110_i = INV_SQRT2*( adj0110_r+adj0110_i), INV_SQRT2*(-adj0110_r+adj0110_i)
                adj0111_r, adj0111_i = INV_SQRT2*( adj0111_r+adj0111_i), INV_SQRT2*(-adj0111_r+adj0111_i)
                adj1010_r, adj1010_i = INV_SQRT2*( adj1010_r+adj1010_i), INV_SQRT2*(-adj1010_r+adj1010_i)
                adj1011_r, adj1011_i = INV_SQRT2*( adj1011_r+adj1011_i), INV_SQRT2*(-adj1011_r+adj1011_i)
                adj1110_r, adj1110_i = INV_SQRT2*( adj1110_r+adj1110_i), INV_SQRT2*(-adj1110_r+adj1110_i)
                adj1111_r, adj1111_i = INV_SQRT2*( adj1111_r+adj1111_i), INV_SQRT2*(-adj1111_r+adj1111_i)
            elif local_target0_id==2:
                psi0100_r, psi0100_i = INV_SQRT2*( psi0100_r+psi0100_i), INV_SQRT2*(-psi0100_r+psi0100_i)
                psi0101_r, psi0101_i = INV_SQRT2*( psi0101_r+psi0101_i), INV_SQRT2*(-psi0101_r+psi0101_i)
                psi0110_r, psi0110_i = INV_SQRT2*( psi0110_r+psi0110_i), INV_SQRT2*(-psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*( psi0111_r+psi0111_i), INV_SQRT2*(-psi0111_r+psi0111_i)
                psi1100_r, psi1100_i = INV_SQRT2*( psi1100_r+psi1100_i), INV_SQRT2*(-psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*( psi1101_r+psi1101_i), INV_SQRT2*(-psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*( psi1110_r+psi1110_i), INV_SQRT2*(-psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
                adj0100_r, adj0100_i = INV_SQRT2*( adj0100_r+adj0100_i), INV_SQRT2*(-adj0100_r+adj0100_i)
                adj0101_r, adj0101_i = INV_SQRT2*( adj0101_r+adj0101_i), INV_SQRT2*(-adj0101_r+adj0101_i)
                adj0110_r, adj0110_i = INV_SQRT2*( adj0110_r+adj0110_i), INV_SQRT2*(-adj0110_r+adj0110_i)
                adj0111_r, adj0111_i = INV_SQRT2*( adj0111_r+adj0111_i), INV_SQRT2*(-adj0111_r+adj0111_i)
                adj1100_r, adj1100_i = INV_SQRT2*( adj1100_r+adj1100_i), INV_SQRT2*(-adj1100_r+adj1100_i)
                adj1101_r, adj1101_i = INV_SQRT2*( adj1101_r+adj1101_i), INV_SQRT2*(-adj1101_r+adj1101_i)
                adj1110_r, adj1110_i = INV_SQRT2*( adj1110_r+adj1110_i), INV_SQRT2*(-adj1110_r+adj1110_i)
                adj1111_r, adj1111_i = INV_SQRT2*( adj1111_r+adj1111_i), INV_SQRT2*(-adj1111_r+adj1111_i)
            else:
                psi1000_r, psi1000_i = INV_SQRT2*( psi1000_r+psi1000_i), INV_SQRT2*(-psi1000_r+psi1000_i)
                psi1001_r, psi1001_i = INV_SQRT2*( psi1001_r+psi1001_i), INV_SQRT2*(-psi1001_r+psi1001_i)
                psi1010_r, psi1010_i = INV_SQRT2*( psi1010_r+psi1010_i), INV_SQRT2*(-psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*( psi1011_r+psi1011_i), INV_SQRT2*(-psi1011_r+psi1011_i)
                psi1100_r, psi1100_i = INV_SQRT2*( psi1100_r+psi1100_i), INV_SQRT2*(-psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*( psi1101_r+psi1101_i), INV_SQRT2*(-psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*( psi1110_r+psi1110_i), INV_SQRT2*(-psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
                adj1000_r, adj1000_i = INV_SQRT2*( adj1000_r+adj1000_i), INV_SQRT2*(-adj1000_r+adj1000_i)
                adj1001_r, adj1001_i = INV_SQRT2*( adj1001_r+adj1001_i), INV_SQRT2*(-adj1001_r+adj1001_i)
                adj1010_r, adj1010_i = INV_SQRT2*( adj1010_r+adj1010_i), INV_SQRT2*(-adj1010_r+adj1010_i)
                adj1011_r, adj1011_i = INV_SQRT2*( adj1011_r+adj1011_i), INV_SQRT2*(-adj1011_r+adj1011_i)
                adj1100_r, adj1100_i = INV_SQRT2*( adj1100_r+adj1100_i), INV_SQRT2*(-adj1100_r+adj1100_i)
                adj1101_r, adj1101_i = INV_SQRT2*( adj1101_r+adj1101_i), INV_SQRT2*(-adj1101_r+adj1101_i)
                adj1110_r, adj1110_i = INV_SQRT2*( adj1110_r+adj1110_i), INV_SQRT2*(-adj1110_r+adj1110_i)
                adj1111_r, adj1111_i = INV_SQRT2*( adj1111_r+adj1111_i), INV_SQRT2*(-adj1111_r+adj1111_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==106: # Tdag
            INV_SQRT2 = 0.7071067811865475
            # apply T (backward)
            if local_target0_id==0:
                psi0001_r, psi0001_i = INV_SQRT2*(psi0001_r-psi0001_i), INV_SQRT2*(psi0001_r+psi0001_i)
                psi0011_r, psi0011_i = INV_SQRT2*(psi0011_r-psi0011_i), INV_SQRT2*(psi0011_r+psi0011_i)
                psi0101_r, psi0101_i = INV_SQRT2*(psi0101_r-psi0101_i), INV_SQRT2*(psi0101_r+psi0101_i)
                psi0111_r, psi0111_i = INV_SQRT2*(psi0111_r-psi0111_i), INV_SQRT2*(psi0111_r+psi0111_i)
                psi1001_r, psi1001_i = INV_SQRT2*(psi1001_r-psi1001_i), INV_SQRT2*(psi1001_r+psi1001_i)
                psi1011_r, psi1011_i = INV_SQRT2*(psi1011_r-psi1011_i), INV_SQRT2*(psi1011_r+psi1011_i)
                psi1101_r, psi1101_i = INV_SQRT2*(psi1101_r-psi1101_i), INV_SQRT2*(psi1101_r+psi1101_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
                adj0001_r, adj0001_i = INV_SQRT2*(adj0001_r-adj0001_i), INV_SQRT2*(adj0001_r+adj0001_i)
                adj0011_r, adj0011_i = INV_SQRT2*(adj0011_r-adj0011_i), INV_SQRT2*(adj0011_r+adj0011_i)
                adj0101_r, adj0101_i = INV_SQRT2*(adj0101_r-adj0101_i), INV_SQRT2*(adj0101_r+adj0101_i)
                adj0111_r, adj0111_i = INV_SQRT2*(adj0111_r-adj0111_i), INV_SQRT2*(adj0111_r+adj0111_i)
                adj1001_r, adj1001_i = INV_SQRT2*(adj1001_r-adj1001_i), INV_SQRT2*(adj1001_r+adj1001_i)
                adj1011_r, adj1011_i = INV_SQRT2*(adj1011_r-adj1011_i), INV_SQRT2*(adj1011_r+adj1011_i)
                adj1101_r, adj1101_i = INV_SQRT2*(adj1101_r-adj1101_i), INV_SQRT2*(adj1101_r+adj1101_i)
                adj1111_r, adj1111_i = INV_SQRT2*(adj1111_r-adj1111_i), INV_SQRT2*(adj1111_r+adj1111_i)
            elif local_target0_id==1:
                psi0010_r, psi0010_i = INV_SQRT2*(psi0010_r-psi0010_i), INV_SQRT2*(psi0010_r+psi0010_i)
                psi0011_r, psi0011_i = INV_SQRT2*(psi0011_r-psi0011_i), INV_SQRT2*(psi0011_r+psi0011_i)
                psi0110_r, psi0110_i = INV_SQRT2*(psi0110_r-psi0110_i), INV_SQRT2*(psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*(psi0111_r-psi0111_i), INV_SQRT2*(psi0111_r+psi0111_i)
                psi1010_r, psi1010_i = INV_SQRT2*(psi1010_r-psi1010_i), INV_SQRT2*(psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*(psi1011_r-psi1011_i), INV_SQRT2*(psi1011_r+psi1011_i)
                psi1110_r, psi1110_i = INV_SQRT2*(psi1110_r-psi1110_i), INV_SQRT2*(psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
                adj0010_r, adj0010_i = INV_SQRT2*(adj0010_r-adj0010_i), INV_SQRT2*(adj0010_r+adj0010_i)
                adj0011_r, adj0011_i = INV_SQRT2*(adj0011_r-adj0011_i), INV_SQRT2*(adj0011_r+adj0011_i)
                adj0110_r, adj0110_i = INV_SQRT2*(adj0110_r-adj0110_i), INV_SQRT2*(adj0110_r+adj0110_i)
                adj0111_r, adj0111_i = INV_SQRT2*(adj0111_r-adj0111_i), INV_SQRT2*(adj0111_r+adj0111_i)
                adj1010_r, adj1010_i = INV_SQRT2*(adj1010_r-adj1010_i), INV_SQRT2*(adj1010_r+adj1010_i)
                adj1011_r, adj1011_i = INV_SQRT2*(adj1011_r-adj1011_i), INV_SQRT2*(adj1011_r+adj1011_i)
                adj1110_r, adj1110_i = INV_SQRT2*(adj1110_r-adj1110_i), INV_SQRT2*(adj1110_r+adj1110_i)
                adj1111_r, adj1111_i = INV_SQRT2*(adj1111_r-adj1111_i), INV_SQRT2*(adj1111_r+adj1111_i)
            elif local_target0_id==2:
                psi0100_r, psi0100_i = INV_SQRT2*(psi0100_r-psi0100_i), INV_SQRT2*(psi0100_r+psi0100_i)
                psi0101_r, psi0101_i = INV_SQRT2*(psi0101_r-psi0101_i), INV_SQRT2*(psi0101_r+psi0101_i)
                psi0110_r, psi0110_i = INV_SQRT2*(psi0110_r-psi0110_i), INV_SQRT2*(psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*(psi0111_r-psi0111_i), INV_SQRT2*(psi0111_r+psi0111_i)
                psi1100_r, psi1100_i = INV_SQRT2*(psi1100_r-psi1100_i), INV_SQRT2*(psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*(psi1101_r-psi1101_i), INV_SQRT2*(psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*(psi1110_r-psi1110_i), INV_SQRT2*(psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
                adj0100_r, adj0100_i = INV_SQRT2*(adj0100_r-adj0100_i), INV_SQRT2*(adj0100_r+adj0100_i)
                adj0101_r, adj0101_i = INV_SQRT2*(adj0101_r-adj0101_i), INV_SQRT2*(adj0101_r+adj0101_i)
                adj0110_r, adj0110_i = INV_SQRT2*(adj0110_r-adj0110_i), INV_SQRT2*(adj0110_r+adj0110_i)
                adj0111_r, adj0111_i = INV_SQRT2*(adj0111_r-adj0111_i), INV_SQRT2*(adj0111_r+adj0111_i)
                adj1100_r, adj1100_i = INV_SQRT2*(adj1100_r-adj1100_i), INV_SQRT2*(adj1100_r+adj1100_i)
                adj1101_r, adj1101_i = INV_SQRT2*(adj1101_r-adj1101_i), INV_SQRT2*(adj1101_r+adj1101_i)
                adj1110_r, adj1110_i = INV_SQRT2*(adj1110_r-adj1110_i), INV_SQRT2*(adj1110_r+adj1110_i)
                adj1111_r, adj1111_i = INV_SQRT2*(adj1111_r-adj1111_i), INV_SQRT2*(adj1111_r+adj1111_i)
            else:
                psi1000_r, psi1000_i = INV_SQRT2*(psi1000_r-psi1000_i), INV_SQRT2*(psi1000_r+psi1000_i)
                psi1001_r, psi1001_i = INV_SQRT2*(psi1001_r-psi1001_i), INV_SQRT2*(psi1001_r+psi1001_i)
                psi1010_r, psi1010_i = INV_SQRT2*(psi1010_r-psi1010_i), INV_SQRT2*(psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*(psi1011_r-psi1011_i), INV_SQRT2*(psi1011_r+psi1011_i)
                psi1100_r, psi1100_i = INV_SQRT2*(psi1100_r-psi1100_i), INV_SQRT2*(psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*(psi1101_r-psi1101_i), INV_SQRT2*(psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*(psi1110_r-psi1110_i), INV_SQRT2*(psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
                adj1000_r, adj1000_i = INV_SQRT2*(adj1000_r-adj1000_i), INV_SQRT2*(adj1000_r+adj1000_i)
                adj1001_r, adj1001_i = INV_SQRT2*(adj1001_r-adj1001_i), INV_SQRT2*(adj1001_r+adj1001_i)
                adj1010_r, adj1010_i = INV_SQRT2*(adj1010_r-adj1010_i), INV_SQRT2*(adj1010_r+adj1010_i)
                adj1011_r, adj1011_i = INV_SQRT2*(adj1011_r-adj1011_i), INV_SQRT2*(adj1011_r+adj1011_i)
                adj1100_r, adj1100_i = INV_SQRT2*(adj1100_r-adj1100_i), INV_SQRT2*(adj1100_r+adj1100_i)
                adj1101_r, adj1101_i = INV_SQRT2*(adj1101_r-adj1101_i), INV_SQRT2*(adj1101_r+adj1101_i)
                adj1110_r, adj1110_i = INV_SQRT2*(adj1110_r-adj1110_i), INV_SQRT2*(adj1110_r+adj1110_i)
                adj1111_r, adj1111_i = INV_SQRT2*(adj1111_r-adj1111_i), INV_SQRT2*(adj1111_r+adj1111_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==107: # H
            INV_SQRT2 = 0.7071067811865475
            if local_target0_id==0:
                psi0000_r, psi0001_r = INV_SQRT2*(psi0000_r+psi0001_r), INV_SQRT2*(psi0000_r-psi0001_r)
                psi0000_i, psi0001_i = INV_SQRT2*(psi0000_i+psi0001_i), INV_SQRT2*(psi0000_i-psi0001_i)
                psi0010_r, psi0011_r = INV_SQRT2*(psi0010_r+psi0011_r), INV_SQRT2*(psi0010_r-psi0011_r)
                psi0010_i, psi0011_i = INV_SQRT2*(psi0010_i+psi0011_i), INV_SQRT2*(psi0010_i-psi0011_i)
                psi0100_r, psi0101_r = INV_SQRT2*(psi0100_r+psi0101_r), INV_SQRT2*(psi0100_r-psi0101_r)
                psi0100_i, psi0101_i = INV_SQRT2*(psi0100_i+psi0101_i), INV_SQRT2*(psi0100_i-psi0101_i)
                psi0110_r, psi0111_r = INV_SQRT2*(psi0110_r+psi0111_r), INV_SQRT2*(psi0110_r-psi0111_r)
                psi0110_i, psi0111_i = INV_SQRT2*(psi0110_i+psi0111_i), INV_SQRT2*(psi0110_i-psi0111_i)
                psi1000_r, psi1001_r = INV_SQRT2*(psi1000_r+psi1001_r), INV_SQRT2*(psi1000_r-psi1001_r)
                psi1000_i, psi1001_i = INV_SQRT2*(psi1000_i+psi1001_i), INV_SQRT2*(psi1000_i-psi1001_i)
                psi1010_r, psi1011_r = INV_SQRT2*(psi1010_r+psi1011_r), INV_SQRT2*(psi1010_r-psi1011_r)
                psi1010_i, psi1011_i = INV_SQRT2*(psi1010_i+psi1011_i), INV_SQRT2*(psi1010_i-psi1011_i)
                psi1100_r, psi1101_r = INV_SQRT2*(psi1100_r+psi1101_r), INV_SQRT2*(psi1100_r-psi1101_r)
                psi1100_i, psi1101_i = INV_SQRT2*(psi1100_i+psi1101_i), INV_SQRT2*(psi1100_i-psi1101_i)
                psi1110_r, psi1111_r = INV_SQRT2*(psi1110_r+psi1111_r), INV_SQRT2*(psi1110_r-psi1111_r)
                psi1110_i, psi1111_i = INV_SQRT2*(psi1110_i+psi1111_i), INV_SQRT2*(psi1110_i-psi1111_i)
                adj0000_r, adj0001_r = INV_SQRT2*(adj0000_r+adj0001_r), INV_SQRT2*(adj0000_r-adj0001_r)
                adj0000_i, adj0001_i = INV_SQRT2*(adj0000_i+adj0001_i), INV_SQRT2*(adj0000_i-adj0001_i)
                adj0010_r, adj0011_r = INV_SQRT2*(adj0010_r+adj0011_r), INV_SQRT2*(adj0010_r-adj0011_r)
                adj0010_i, adj0011_i = INV_SQRT2*(adj0010_i+adj0011_i), INV_SQRT2*(adj0010_i-adj0011_i)
                adj0100_r, adj0101_r = INV_SQRT2*(adj0100_r+adj0101_r), INV_SQRT2*(adj0100_r-adj0101_r)
                adj0100_i, adj0101_i = INV_SQRT2*(adj0100_i+adj0101_i), INV_SQRT2*(adj0100_i-adj0101_i)
                adj0110_r, adj0111_r = INV_SQRT2*(adj0110_r+adj0111_r), INV_SQRT2*(adj0110_r-adj0111_r)
                adj0110_i, adj0111_i = INV_SQRT2*(adj0110_i+adj0111_i), INV_SQRT2*(adj0110_i-adj0111_i)
                adj1000_r, adj1001_r = INV_SQRT2*(adj1000_r+adj1001_r), INV_SQRT2*(adj1000_r-adj1001_r)
                adj1000_i, adj1001_i = INV_SQRT2*(adj1000_i+adj1001_i), INV_SQRT2*(adj1000_i-adj1001_i)
                adj1010_r, adj1011_r = INV_SQRT2*(adj1010_r+adj1011_r), INV_SQRT2*(adj1010_r-adj1011_r)
                adj1010_i, adj1011_i = INV_SQRT2*(adj1010_i+adj1011_i), INV_SQRT2*(adj1010_i-adj1011_i)
                adj1100_r, adj1101_r = INV_SQRT2*(adj1100_r+adj1101_r), INV_SQRT2*(adj1100_r-adj1101_r)
                adj1100_i, adj1101_i = INV_SQRT2*(adj1100_i+adj1101_i), INV_SQRT2*(adj1100_i-adj1101_i)
                adj1110_r, adj1111_r = INV_SQRT2*(adj1110_r+adj1111_r), INV_SQRT2*(adj1110_r-adj1111_r)
                adj1110_i, adj1111_i = INV_SQRT2*(adj1110_i+adj1111_i), INV_SQRT2*(adj1110_i-adj1111_i)
            elif local_target0_id==1:
                psi0000_r, psi0010_r = INV_SQRT2*(psi0000_r+psi0010_r), INV_SQRT2*(psi0000_r-psi0010_r)
                psi0000_i, psi0010_i = INV_SQRT2*(psi0000_i+psi0010_i), INV_SQRT2*(psi0000_i-psi0010_i)
                psi0001_r, psi0011_r = INV_SQRT2*(psi0001_r+psi0011_r), INV_SQRT2*(psi0001_r-psi0011_r)
                psi0001_i, psi0011_i = INV_SQRT2*(psi0001_i+psi0011_i), INV_SQRT2*(psi0001_i-psi0011_i)
                psi0100_r, psi0110_r = INV_SQRT2*(psi0100_r+psi0110_r), INV_SQRT2*(psi0100_r-psi0110_r)
                psi0100_i, psi0110_i = INV_SQRT2*(psi0100_i+psi0110_i), INV_SQRT2*(psi0100_i-psi0110_i)
                psi0101_r, psi0111_r = INV_SQRT2*(psi0101_r+psi0111_r), INV_SQRT2*(psi0101_r-psi0111_r)
                psi0101_i, psi0111_i = INV_SQRT2*(psi0101_i+psi0111_i), INV_SQRT2*(psi0101_i-psi0111_i)
                psi1000_r, psi1010_r = INV_SQRT2*(psi1000_r+psi1010_r), INV_SQRT2*(psi1000_r-psi1010_r)
                psi1000_i, psi1010_i = INV_SQRT2*(psi1000_i+psi1010_i), INV_SQRT2*(psi1000_i-psi1010_i)
                psi1001_r, psi1011_r = INV_SQRT2*(psi1001_r+psi1011_r), INV_SQRT2*(psi1001_r-psi1011_r)
                psi1001_i, psi1011_i = INV_SQRT2*(psi1001_i+psi1011_i), INV_SQRT2*(psi1001_i-psi1011_i)
                psi1100_r, psi1110_r = INV_SQRT2*(psi1100_r+psi1110_r), INV_SQRT2*(psi1100_r-psi1110_r)
                psi1100_i, psi1110_i = INV_SQRT2*(psi1100_i+psi1110_i), INV_SQRT2*(psi1100_i-psi1110_i)
                psi1101_r, psi1111_r = INV_SQRT2*(psi1101_r+psi1111_r), INV_SQRT2*(psi1101_r-psi1111_r)
                psi1101_i, psi1111_i = INV_SQRT2*(psi1101_i+psi1111_i), INV_SQRT2*(psi1101_i-psi1111_i)
                adj0000_r, adj0010_r = INV_SQRT2*(adj0000_r+adj0010_r), INV_SQRT2*(adj0000_r-adj0010_r)
                adj0000_i, adj0010_i = INV_SQRT2*(adj0000_i+adj0010_i), INV_SQRT2*(adj0000_i-adj0010_i)
                adj0001_r, adj0011_r = INV_SQRT2*(adj0001_r+adj0011_r), INV_SQRT2*(adj0001_r-adj0011_r)
                adj0001_i, adj0011_i = INV_SQRT2*(adj0001_i+adj0011_i), INV_SQRT2*(adj0001_i-adj0011_i)
                adj0100_r, adj0110_r = INV_SQRT2*(adj0100_r+adj0110_r), INV_SQRT2*(adj0100_r-adj0110_r)
                adj0100_i, adj0110_i = INV_SQRT2*(adj0100_i+adj0110_i), INV_SQRT2*(adj0100_i-adj0110_i)
                adj0101_r, adj0111_r = INV_SQRT2*(adj0101_r+adj0111_r), INV_SQRT2*(adj0101_r-adj0111_r)
                adj0101_i, adj0111_i = INV_SQRT2*(adj0101_i+adj0111_i), INV_SQRT2*(adj0101_i-adj0111_i)
                adj1000_r, adj1010_r = INV_SQRT2*(adj1000_r+adj1010_r), INV_SQRT2*(adj1000_r-adj1010_r)
                adj1000_i, adj1010_i = INV_SQRT2*(adj1000_i+adj1010_i), INV_SQRT2*(adj1000_i-adj1010_i)
                adj1001_r, adj1011_r = INV_SQRT2*(adj1001_r+adj1011_r), INV_SQRT2*(adj1001_r-adj1011_r)
                adj1001_i, adj1011_i = INV_SQRT2*(adj1001_i+adj1011_i), INV_SQRT2*(adj1001_i-adj1011_i)
                adj1100_r, adj1110_r = INV_SQRT2*(adj1100_r+adj1110_r), INV_SQRT2*(adj1100_r-adj1110_r)
                adj1100_i, adj1110_i = INV_SQRT2*(adj1100_i+adj1110_i), INV_SQRT2*(adj1100_i-adj1110_i)
                adj1101_r, adj1111_r = INV_SQRT2*(adj1101_r+adj1111_r), INV_SQRT2*(adj1101_r-adj1111_r)
                adj1101_i, adj1111_i = INV_SQRT2*(adj1101_i+adj1111_i), INV_SQRT2*(adj1101_i-adj1111_i)
            elif local_target0_id==2:
                psi0000_r, psi0100_r = INV_SQRT2*(psi0000_r+psi0100_r), INV_SQRT2*(psi0000_r-psi0100_r)
                psi0000_i, psi0100_i = INV_SQRT2*(psi0000_i+psi0100_i), INV_SQRT2*(psi0000_i-psi0100_i)
                psi0001_r, psi0101_r = INV_SQRT2*(psi0001_r+psi0101_r), INV_SQRT2*(psi0001_r-psi0101_r)
                psi0001_i, psi0101_i = INV_SQRT2*(psi0001_i+psi0101_i), INV_SQRT2*(psi0001_i-psi0101_i)
                psi0010_r, psi0110_r = INV_SQRT2*(psi0010_r+psi0110_r), INV_SQRT2*(psi0010_r-psi0110_r)
                psi0010_i, psi0110_i = INV_SQRT2*(psi0010_i+psi0110_i), INV_SQRT2*(psi0010_i-psi0110_i)
                psi0011_r, psi0111_r = INV_SQRT2*(psi0011_r+psi0111_r), INV_SQRT2*(psi0011_r-psi0111_r)
                psi0011_i, psi0111_i = INV_SQRT2*(psi0011_i+psi0111_i), INV_SQRT2*(psi0011_i-psi0111_i)
                psi1000_r, psi1100_r = INV_SQRT2*(psi1000_r+psi1100_r), INV_SQRT2*(psi1000_r-psi1100_r)
                psi1000_i, psi1100_i = INV_SQRT2*(psi1000_i+psi1100_i), INV_SQRT2*(psi1000_i-psi1100_i)
                psi1001_r, psi1101_r = INV_SQRT2*(psi1001_r+psi1101_r), INV_SQRT2*(psi1001_r-psi1101_r)
                psi1001_i, psi1101_i = INV_SQRT2*(psi1001_i+psi1101_i), INV_SQRT2*(psi1001_i-psi1101_i)
                psi1010_r, psi1110_r = INV_SQRT2*(psi1010_r+psi1110_r), INV_SQRT2*(psi1010_r-psi1110_r)
                psi1010_i, psi1110_i = INV_SQRT2*(psi1010_i+psi1110_i), INV_SQRT2*(psi1010_i-psi1110_i)
                psi1011_r, psi1111_r = INV_SQRT2*(psi1011_r+psi1111_r), INV_SQRT2*(psi1011_r-psi1111_r)
                psi1011_i, psi1111_i = INV_SQRT2*(psi1011_i+psi1111_i), INV_SQRT2*(psi1011_i-psi1111_i)
                adj0000_r, adj0100_r = INV_SQRT2*(adj0000_r+adj0100_r), INV_SQRT2*(adj0000_r-adj0100_r)
                adj0000_i, adj0100_i = INV_SQRT2*(adj0000_i+adj0100_i), INV_SQRT2*(adj0000_i-adj0100_i)
                adj0001_r, adj0101_r = INV_SQRT2*(adj0001_r+adj0101_r), INV_SQRT2*(adj0001_r-adj0101_r)
                adj0001_i, adj0101_i = INV_SQRT2*(adj0001_i+adj0101_i), INV_SQRT2*(adj0001_i-adj0101_i)
                adj0010_r, adj0110_r = INV_SQRT2*(adj0010_r+adj0110_r), INV_SQRT2*(adj0010_r-adj0110_r)
                adj0010_i, adj0110_i = INV_SQRT2*(adj0010_i+adj0110_i), INV_SQRT2*(adj0010_i-adj0110_i)
                adj0011_r, adj0111_r = INV_SQRT2*(adj0011_r+adj0111_r), INV_SQRT2*(adj0011_r-adj0111_r)
                adj0011_i, adj0111_i = INV_SQRT2*(adj0011_i+adj0111_i), INV_SQRT2*(adj0011_i-adj0111_i)
                adj1000_r, adj1100_r = INV_SQRT2*(adj1000_r+adj1100_r), INV_SQRT2*(adj1000_r-adj1100_r)
                adj1000_i, adj1100_i = INV_SQRT2*(adj1000_i+adj1100_i), INV_SQRT2*(adj1000_i-adj1100_i)
                adj1001_r, adj1101_r = INV_SQRT2*(adj1001_r+adj1101_r), INV_SQRT2*(adj1001_r-adj1101_r)
                adj1001_i, adj1101_i = INV_SQRT2*(adj1001_i+adj1101_i), INV_SQRT2*(adj1001_i-adj1101_i)
                adj1010_r, adj1110_r = INV_SQRT2*(adj1010_r+adj1110_r), INV_SQRT2*(adj1010_r-adj1110_r)
                adj1010_i, adj1110_i = INV_SQRT2*(adj1010_i+adj1110_i), INV_SQRT2*(adj1010_i-adj1110_i)
                adj1011_r, adj1111_r = INV_SQRT2*(adj1011_r+adj1111_r), INV_SQRT2*(adj1011_r-adj1111_r)
                adj1011_i, adj1111_i = INV_SQRT2*(adj1011_i+adj1111_i), INV_SQRT2*(adj1011_i-adj1111_i)
            else:
                psi0000_r, psi1000_r = INV_SQRT2*(psi0000_r+psi1000_r), INV_SQRT2*(psi0000_r-psi1000_r)
                psi0000_i, psi1000_i = INV_SQRT2*(psi0000_i+psi1000_i), INV_SQRT2*(psi0000_i-psi1000_i)
                psi0001_r, psi1001_r = INV_SQRT2*(psi0001_r+psi1001_r), INV_SQRT2*(psi0001_r-psi1001_r)
                psi0001_i, psi1001_i = INV_SQRT2*(psi0001_i+psi1001_i), INV_SQRT2*(psi0001_i-psi1001_i)
                psi0010_r, psi1010_r = INV_SQRT2*(psi0010_r+psi1010_r), INV_SQRT2*(psi0010_r-psi1010_r)
                psi0010_i, psi1010_i = INV_SQRT2*(psi0010_i+psi1010_i), INV_SQRT2*(psi0010_i-psi1010_i)
                psi0011_r, psi1011_r = INV_SQRT2*(psi0011_r+psi1011_r), INV_SQRT2*(psi0011_r-psi1011_r)
                psi0011_i, psi1011_i = INV_SQRT2*(psi0011_i+psi1011_i), INV_SQRT2*(psi0011_i-psi1011_i)
                psi0100_r, psi1100_r = INV_SQRT2*(psi0100_r+psi1100_r), INV_SQRT2*(psi0100_r-psi1100_r)
                psi0100_i, psi1100_i = INV_SQRT2*(psi0100_i+psi1100_i), INV_SQRT2*(psi0100_i-psi1100_i)
                psi0101_r, psi1101_r = INV_SQRT2*(psi0101_r+psi1101_r), INV_SQRT2*(psi0101_r-psi1101_r)
                psi0101_i, psi1101_i = INV_SQRT2*(psi0101_i+psi1101_i), INV_SQRT2*(psi0101_i-psi1101_i)
                psi0110_r, psi1110_r = INV_SQRT2*(psi0110_r+psi1110_r), INV_SQRT2*(psi0110_r-psi1110_r)
                psi0110_i, psi1110_i = INV_SQRT2*(psi0110_i+psi1110_i), INV_SQRT2*(psi0110_i-psi1110_i)
                psi0111_r, psi1111_r = INV_SQRT2*(psi0111_r+psi1111_r), INV_SQRT2*(psi0111_r-psi1111_r)
                psi0111_i, psi1111_i = INV_SQRT2*(psi0111_i+psi1111_i), INV_SQRT2*(psi0111_i-psi1111_i)
                adj0000_r, adj1000_r = INV_SQRT2*(adj0000_r+adj1000_r), INV_SQRT2*(adj0000_r-adj1000_r)
                adj0000_i, adj1000_i = INV_SQRT2*(adj0000_i+adj1000_i), INV_SQRT2*(adj0000_i-adj1000_i)
                adj0001_r, adj1001_r = INV_SQRT2*(adj0001_r+adj1001_r), INV_SQRT2*(adj0001_r-adj1001_r)
                adj0001_i, adj1001_i = INV_SQRT2*(adj0001_i+adj1001_i), INV_SQRT2*(adj0001_i-adj1001_i)
                adj0010_r, adj1010_r = INV_SQRT2*(adj0010_r+adj1010_r), INV_SQRT2*(adj0010_r-adj1010_r)
                adj0010_i, adj1010_i = INV_SQRT2*(adj0010_i+adj1010_i), INV_SQRT2*(adj0010_i-adj1010_i)
                adj0011_r, adj1011_r = INV_SQRT2*(adj0011_r+adj1011_r), INV_SQRT2*(adj0011_r-adj1011_r)
                adj0011_i, adj1011_i = INV_SQRT2*(adj0011_i+adj1011_i), INV_SQRT2*(adj0011_i-adj1011_i)
                adj0100_r, adj1100_r = INV_SQRT2*(adj0100_r+adj1100_r), INV_SQRT2*(adj0100_r-adj1100_r)
                adj0100_i, adj1100_i = INV_SQRT2*(adj0100_i+adj1100_i), INV_SQRT2*(adj0100_i-adj1100_i)
                adj0101_r, adj1101_r = INV_SQRT2*(adj0101_r+adj1101_r), INV_SQRT2*(adj0101_r-adj1101_r)
                adj0101_i, adj1101_i = INV_SQRT2*(adj0101_i+adj1101_i), INV_SQRT2*(adj0101_i-adj1101_i)
                adj0110_r, adj1110_r = INV_SQRT2*(adj0110_r+adj1110_r), INV_SQRT2*(adj0110_r-adj1110_r)
                adj0110_i, adj1110_i = INV_SQRT2*(adj0110_i+adj1110_i), INV_SQRT2*(adj0110_i-adj1110_i)
                adj0111_r, adj1111_r = INV_SQRT2*(adj0111_r+adj1111_r), INV_SQRT2*(adj0111_r-adj1111_r)
                adj0111_i, adj1111_i = INV_SQRT2*(adj0111_i+adj1111_i), INV_SQRT2*(adj0111_i-adj1111_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id<=109: # sqrtX
            if current_gate_id==108: # sqrtX (applying sqrtXdag for backward)
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            else: # current_gate_id==109: # sqrtXdag (applying sqrtX for backward)
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            if local_target0_id==0:
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t0_for_4q(
                    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_1q_gate_on_t0_for_4q(
                    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            elif local_target0_id==1:
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t1_for_4q(
                    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_1q_gate_on_t1_for_4q(
                    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            elif local_target0_id==2:
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t2_for_4q(
                    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_1q_gate_on_t2_for_4q(
                    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            else:
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t3_for_4q(
                    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i, \
                adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, \
                adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i, \
                adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i  = _apply_1q_gate_on_t3_for_4q(
                    adj0000_r, adj0000_i, adj0001_r, adj0001_i, adj0010_r, adj0010_i, adj0011_r, adj0011_i,
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i, adj0110_r, adj0110_i, adj0111_r, adj0111_i, 
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i, adj1010_r, adj1010_i, adj1011_r, adj1011_i,
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i, adj1110_r, adj1110_i, adj1111_r, adj1111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==120: # cnot
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011
                if local_target0_id==0: # swap **01 and **11
                    psi0001_r, psi0001_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0001_r, psi0001_i
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                    adj0001_r, adj0001_i, adj0011_r, adj0011_i = adj0011_r, adj0011_i, adj0001_r, adj0001_i
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0101_r, adj0101_i
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1001_r, adj1001_i
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
                else: # swap **10 and **11
                    psi0010_r, psi0010_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0010_r, psi0010_i
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                    adj0010_r, adj0010_i, adj0011_r, adj0011_i = adj0011_r, adj0011_i, adj0010_r, adj0010_i
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0110_r, adj0110_i
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1010_r, adj1010_i
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
            elif flag==5: # b0101
                if local_target0_id==0: # swap *0*1 and *1*1
                    psi0001_r, psi0001_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0001_r, psi0001_i
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                    adj0001_r, adj0001_i, adj0101_r, adj0101_i = adj0101_r, adj0101_i, adj0001_r, adj0001_i
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0011_r, adj0011_i
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1001_r, adj1001_i
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
                else: # swap *1*0 and *1*1
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0100_r, psi0100_i
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                    adj0100_r, adj0100_i, adj0101_r, adj0101_i = adj0101_r, adj0101_i, adj0100_r, adj0100_i
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0110_r, adj0110_i
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1100_r, adj1100_i
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
            elif flag==6: # b0110
                if local_target0_id==1: # swap *01* and *11*
                    psi0010_r, psi0010_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0010_r, psi0010_i
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                    adj0010_r, adj0010_i, adj0110_r, adj0110_i = adj0110_r, adj0110_i, adj0010_r, adj0010_i
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0011_r, adj0011_i
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1010_r, adj1010_i
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
                else: # swap *10* and *11*
                    psi0100_r, psi0100_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0100_r, psi0100_i
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                    adj0100_r, adj0100_i, adj0110_r, adj0110_i = adj0110_r, adj0110_i, adj0100_r, adj0100_i
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0101_r, adj0101_i
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1100_r, adj1100_i
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
            elif flag==9: # b1001
                if local_target0_id==0: # swap 0**1 and 1**1
                    psi0001_r, psi0001_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0001_r, psi0001_i
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                    adj0001_r, adj0001_i, adj1001_r, adj1001_i = adj1001_r, adj1001_i, adj0001_r, adj0001_i
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj0011_r, adj0011_i
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj0101_r, adj0101_i
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
                else: # swap 1**0 and 1**1
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi1000_r, psi1000_i
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                    adj1000_r, adj1000_i, adj1001_r, adj1001_i = adj1001_r, adj1001_i, adj1000_r, adj1000_i
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1010_r, adj1010_i
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1100_r, adj1100_i
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
            elif flag==10: # b1010
                if local_target0_id==1: # swap 0*1* and 1*1*
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0010_r, psi0010_i
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                    adj0010_r, adj0010_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj0010_r, adj0010_i
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj0011_r, adj0011_i
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj0110_r, adj0110_i
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
                else: # swap 1*0* and 1*1*
                    psi1000_r, psi1000_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi1000_r, psi1000_i
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                    adj1000_r, adj1000_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj1000_r, adj1000_i
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1001_r, adj1001_i
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1100_r, adj1100_i
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
            else: # b1100
                if local_target0_id==2: # swap 01** and 11**
                    psi0100_r, psi0100_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0100_r, psi0100_i
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                    adj0100_r, adj0100_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj0100_r, adj0100_i
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj0101_r, adj0101_i
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj0110_r, adj0110_i
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
                else: # swap 10** and 11**
                    psi1000_r, psi1000_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1000_r, psi1000_i
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                    adj1000_r, adj1000_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj1000_r, adj1000_i
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1001_r, adj1001_i
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1010_r, adj1010_i
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==122: # cz(c,t) 
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011
                psi0011_r, psi0011_i = -psi0011_r, -psi0011_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj0011_r, adj0011_i = -adj0011_r, -adj0011_i
                adj0111_r, adj0111_i = -adj0111_r, -adj0111_i
                adj1011_r, adj1011_i = -adj1011_r, -adj1011_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            elif flag==5: # b0101
                psi0101_r, psi0101_i = -psi0101_r, -psi0101_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj0101_r, adj0101_i = -adj0101_r, -adj0101_i
                adj0111_r, adj0111_i = -adj0111_r, -adj0111_i
                adj1101_r, adj1101_i = -adj1101_r, -adj1101_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            elif flag==6: # b0110
                psi0110_r, psi0110_i = -psi0110_r, -psi0110_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj0110_r, adj0110_i = -adj0110_r, -adj0110_i
                adj0111_r, adj0111_i = -adj0111_r, -adj0111_i
                adj1110_r, adj1110_i = -adj1110_r, -adj1110_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            elif flag==9: # b1001
                psi1001_r, psi1001_i = -psi1001_r, -psi1001_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj1001_r, adj1001_i = -adj1001_r, -adj1001_i
                adj1011_r, adj1011_i = -adj1011_r, -adj1011_i
                adj1101_r, adj1101_i = -adj1101_r, -adj1101_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            elif flag==10: # b1010
                psi1010_r, psi1010_i = -psi1010_r, -psi1010_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj1010_r, adj1010_i = -adj1010_r, -adj1010_i
                adj1011_r, adj1011_i = -adj1011_r, -adj1011_i
                adj1110_r, adj1110_i = -adj1110_r, -adj1110_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            else: # b1100
                psi1100_r, psi1100_i = -psi1100_r, -psi1100_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
                adj1100_r, adj1100_i = -adj1100_r, -adj1100_i
                adj1101_r, adj1101_i = -adj1101_r, -adj1101_i
                adj1110_r, adj1110_i = -adj1110_r, -adj1110_i
                adj1111_r, adj1111_i = -adj1111_r, -adj1111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==123: # swap(t1,t2)
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011 swap **01 and **10
                psi0001_r, psi0001_i, psi0010_r, psi0010_i = psi0010_r, psi0010_i, psi0001_r, psi0001_i
                psi0101_r, psi0101_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0101_r, psi0101_i
                psi1001_r, psi1001_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi1001_r, psi1001_i
                psi1101_r, psi1101_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1101_r, psi1101_i
                adj0001_r, adj0001_i, adj0010_r, adj0010_i = adj0010_r, adj0010_i, adj0001_r, adj0001_i
                adj0101_r, adj0101_i, adj0110_r, adj0110_i = adj0110_r, adj0110_i, adj0101_r, adj0101_i
                adj1001_r, adj1001_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj1001_r, adj1001_i
                adj1101_r, adj1101_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1101_r, adj1101_i
            elif flag==5: # b0101 swap *0*1 and *1*0
                psi0001_r, psi0001_i, psi0100_r, psi0100_i = psi0100_r, psi0100_i, psi0001_r, psi0001_i
                psi0011_r, psi0011_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0011_r, psi0011_i
                psi1001_r, psi1001_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1001_r, psi1001_i
                psi1011_r, psi1011_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1011_r, psi1011_i
                adj0001_r, adj0001_i, adj0100_r, adj0100_i = adj0100_r, adj0100_i, adj0001_r, adj0001_i
                adj0011_r, adj0011_i, adj0110_r, adj0110_i = adj0110_r, adj0110_i, adj0011_r, adj0011_i
                adj1001_r, adj1001_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj1001_r, adj1001_i
                adj1011_r, adj1011_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1011_r, adj1011_i
            elif flag==6: # b0110 swap *01* and *10*
                psi0010_r, psi0010_i, psi0100_r, psi0100_i = psi0100_r, psi0100_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0011_r, psi0011_i
                psi1010_r, psi1010_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1010_r, psi1010_i
                psi1011_r, psi1011_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1011_r, psi1011_i
                adj0010_r, adj0010_i, adj0100_r, adj0100_i = adj0100_r, adj0100_i, adj0010_r, adj0010_i
                adj0011_r, adj0011_i, adj0101_r, adj0101_i = adj0101_r, adj0101_i, adj0011_r, adj0011_i
                adj1010_r, adj1010_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj1010_r, adj1010_i
                adj1011_r, adj1011_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1011_r, adj1011_i
            elif flag==9: # b1001 swap 0**1 and 1**0
                psi0001_r, psi0001_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0001_r, psi0001_i
                psi0011_r, psi0011_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0011_r, psi0011_i
                psi0101_r, psi0101_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0101_r, psi0101_i
                psi0111_r, psi0111_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0111_r, psi0111_i
                adj0001_r, adj0001_i, adj1000_r, adj1000_i = adj1000_r, adj1000_i, adj0001_r, adj0001_i
                adj0011_r, adj0011_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj0011_r, adj0011_i
                adj0101_r, adj0101_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj0101_r, adj0101_i
                adj0111_r, adj0111_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj0111_r, adj0111_i
            elif flag==10: # b1010 swap 0*1* and 1*0*
                psi0010_r, psi0010_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0011_r, psi0011_i
                psi0110_r, psi0110_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0110_r, psi0110_i
                psi0111_r, psi0111_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0111_r, psi0111_i
                adj0010_r, adj0010_i, adj1000_r, adj1000_i = adj1000_r, adj1000_i, adj0010_r, adj0010_i
                adj0011_r, adj0011_i, adj1001_r, adj1001_i = adj1001_r, adj1001_i, adj0011_r, adj0011_i
                adj0110_r, adj0110_i, adj1100_r, adj1100_i = adj1100_r, adj1100_i, adj0110_r, adj0110_i
                adj0111_r, adj0111_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj0111_r, adj0111_i
            else: # b1100
                psi0100_r, psi0100_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0100_r, psi0100_i
                psi0101_r, psi0101_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0101_r, psi0101_i
                psi0110_r, psi0110_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0110_r, psi0110_i
                psi0111_r, psi0111_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0111_r, psi0111_i
                adj0100_r, adj0100_i, adj1000_r, adj1000_i = adj1000_r, adj1000_i, adj0100_r, adj0100_i
                adj0101_r, adj0101_i, adj1001_r, adj1001_i = adj1001_r, adj1001_i, adj0101_r, adj0101_i
                adj0110_r, adj0110_i, adj1010_r, adj1010_i = adj1010_r, adj1010_i, adj0110_r, adj0110_i
                adj0111_r, adj0111_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj0111_r, adj0111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        else: # current_gate_id==130:  ccx(c1,c2,t)
            flag = (1<<local_target0_id)|(1<<local_target1_id)|(1<<local_target2_id)
            if flag==7: # b*111, 1+2+4
                if local_target2_id==0: # swap(*110,*111)
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                    adj0110_r, adj0110_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0110_r, adj0110_i
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
                elif local_target2_id==1: # swap(*101,*111)
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                    adj0101_r, adj0101_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0101_r, adj0101_i
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
                else: # if local_target2_id==2: # swap(*011,*111)
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                    adj0011_r, adj0011_i, adj0111_r, adj0111_i = adj0111_r, adj0111_i, adj0011_r, adj0011_i
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
            elif flag==11: # b1*11, 1+2+8=11
                if local_target2_id==0: # swap(1*10,1*11)
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                    adj1010_r, adj1010_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1010_r, adj1010_i
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
                elif local_target2_id==1: # swap(1*01,1*11)
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                    adj1001_r, adj1001_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj1001_r, adj1001_i
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
                else: # local_target2_id==3, swap(0*11,1*11)
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                    adj0011_r, adj0011_i, adj1011_r, adj1011_i = adj1011_r, adj1011_i, adj0011_r, adj0011_i
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
            elif flag==13: # b11*1, 1+4+8=13
                if local_target2_id==0: # swap(11*0,11*1)
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                    adj1100_r, adj1100_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1100_r, adj1100_i
                    adj1110_r, adj1110_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1110_r, adj1110_i
                elif local_target2_id==2: # swap(10*1,11*1)
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                    adj1001_r, adj1001_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj1001_r, adj1001_i
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
                else: # swap(01*1,11*1)
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                    adj0101_r, adj0101_i, adj1101_r, adj1101_i = adj1101_r, adj1101_i, adj0101_r, adj0101_i
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
            else: # b111*, 
                if local_target2_id==1: # swap(110*,111*)
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                    adj1100_r, adj1100_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1100_r, adj1100_i
                    adj1101_r, adj1101_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1101_r, adj1101_i
                elif local_target2_id==2: # swap(101*,111*)
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                    adj1010_r, adj1010_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj1010_r, adj1010_i
                    adj1011_r, adj1011_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj1011_r, adj1011_i
                else: # local_target2_id==3, swap(011*,111*)
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                    adj0110_r, adj0110_i, adj1110_r, adj1110_i = adj1110_r, adj1110_i, adj0110_r, adj0110_i
                    adj0111_r, adj0111_i, adj1111_r, adj1111_i = adj1111_r, adj1111_i, adj0111_r, adj0111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        
        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0000_ptr = output_adj_state_ptr + 2 * idx0000
    out0001_ptr = output_adj_state_ptr + 2 * idx0001
    out0010_ptr = output_adj_state_ptr + 2 * idx0010
    out0011_ptr = output_adj_state_ptr + 2 * idx0011
    out0100_ptr = output_adj_state_ptr + 2 * idx0100
    out0101_ptr = output_adj_state_ptr + 2 * idx0101
    out0110_ptr = output_adj_state_ptr + 2 * idx0110
    out0111_ptr = output_adj_state_ptr + 2 * idx0111
    out1000_ptr = output_adj_state_ptr + 2 * idx1000
    out1001_ptr = output_adj_state_ptr + 2 * idx1001
    out1010_ptr = output_adj_state_ptr + 2 * idx1010
    out1011_ptr = output_adj_state_ptr + 2 * idx1011
    out1100_ptr = output_adj_state_ptr + 2 * idx1100
    out1101_ptr = output_adj_state_ptr + 2 * idx1101
    out1110_ptr = output_adj_state_ptr + 2 * idx1110
    out1111_ptr = output_adj_state_ptr + 2 * idx1111

    tl.store(out0000_ptr,   adj0000_r, mask=mask)
    tl.store(out0000_ptr+1, adj0000_i, mask=mask)
    tl.store(out0001_ptr,   adj0001_r, mask=mask)
    tl.store(out0001_ptr+1, adj0001_i, mask=mask)
    tl.store(out0010_ptr,   adj0010_r, mask=mask)
    tl.store(out0010_ptr+1, adj0010_i, mask=mask)
    tl.store(out0011_ptr,   adj0011_r, mask=mask)
    tl.store(out0011_ptr+1, adj0011_i, mask=mask)
    tl.store(out0100_ptr,   adj0100_r, mask=mask)
    tl.store(out0100_ptr+1, adj0100_i, mask=mask)
    tl.store(out0101_ptr,   adj0101_r, mask=mask)
    tl.store(out0101_ptr+1, adj0101_i, mask=mask)
    tl.store(out0110_ptr,   adj0110_r, mask=mask)
    tl.store(out0110_ptr+1, adj0110_i, mask=mask)
    tl.store(out0111_ptr,   adj0111_r, mask=mask)
    tl.store(out0111_ptr+1, adj0111_i, mask=mask)
    tl.store(out1000_ptr,   adj1000_r, mask=mask)
    tl.store(out1000_ptr+1, adj1000_i, mask=mask)
    tl.store(out1001_ptr,   adj1001_r, mask=mask)
    tl.store(out1001_ptr+1, adj1001_i, mask=mask)
    tl.store(out1010_ptr,   adj1010_r, mask=mask)
    tl.store(out1010_ptr+1, adj1010_i, mask=mask)
    tl.store(out1011_ptr,   adj1011_r, mask=mask)
    tl.store(out1011_ptr+1, adj1011_i, mask=mask)
    tl.store(out1100_ptr,   adj1100_r, mask=mask)
    tl.store(out1100_ptr+1, adj1100_i, mask=mask)
    tl.store(out1101_ptr,   adj1101_r, mask=mask)
    tl.store(out1101_ptr+1, adj1101_i, mask=mask)
    tl.store(out1110_ptr,   adj1110_r, mask=mask)
    tl.store(out1110_ptr+1, adj1110_i, mask=mask)
    tl.store(out1111_ptr,   adj1111_r, mask=mask)
    tl.store(out1111_ptr+1, adj1111_i, mask=mask)

def get_fused_four_qubit_block_backward_triton(
        final_state_vec: torch.Tensor, grad_output: torch.Tensor,
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        t0: int, t1: int, t2: int, t3: int
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-4)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    gate_id_tensor = torch.tensor(gate_id_list, device=final_state_vec.device, dtype=torch.int32).contiguous()
    len_flattend_theta = len(theta_tensor)

    final_state_vec_materialized = final_state_vec.resolve_conj()
    if final_state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif final_state_vec.dtype==torch.complex128:
        dtype = torch.float64

    final_state_vec_fp = final_state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)

    output_grad_params_theta = torch.zeros( (n_gates, batch_size, ), device=final_state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)

    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    # float32(complex64)
    # block_size, warp_size = 512, 16 # Number of registers used in Backward: 128, Spill loads: 98
    # block_size, warp_size = 512, 8 # Number of registers used in Backward: 255, Spill loads: 112
    block_size, warp_size = 256, 8 
    # GTX1650 Number of registers used in Backward: 229, Spill loads: 8
    # RTX5070 Number of registers used in Backward: 224, Spill loads: 8
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_four_qubit_block_backward_kernel_v2[grid](
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, 
        theta_tensor, 
        gate_id_tensor, 
        t0, t1, t2, t3, 
        batch_size, 
        len_flattend_theta, 
        is_batched_flag, 
        n_gates,
        # constants
        n_qubits=n_qubits,           # Total number of qubits
        transforms_per_batch=transforms_per_batch, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    # print(f"Number of registers used in Backward: {triton_kernel.n_regs}, Spill loads: {triton_kernel.n_spills}")
    # with open('triton_PTX_new_v2.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, output_grad_params_theta
