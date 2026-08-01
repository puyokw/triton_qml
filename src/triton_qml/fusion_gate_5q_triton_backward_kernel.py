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
from triton_qml.fusion_gate_5q_triton_kernel import (
    _insert_zeros_5q, 
    _apply_1q_gate_on_t0_for_5q, _apply_1q_gate_on_t1_for_5q, _apply_1q_gate_on_t2_for_5q, 
    _apply_1q_gate_on_t3_for_5q, _apply_1q_gate_on_t4_for_5q, 
    _apply_1q_diag_gate_on_t0_for_5q, _apply_1q_diag_gate_on_t1_for_5q, _apply_1q_diag_gate_on_t2_for_5q, 
    _apply_1q_diag_gate_on_t3_for_5q, _apply_1q_diag_gate_on_t4_for_5q, 
    _apply_2q_pauli_rotation_on_t0t1_for_5q, _apply_2q_pauli_rotation_on_t0t2_for_5q, 
    _apply_2q_pauli_rotation_on_t0t3_for_5q, _apply_2q_pauli_rotation_on_t0t4_for_5q, 
    _apply_2q_pauli_rotation_on_t1t2_for_5q, _apply_2q_pauli_rotation_on_t1t3_for_5q, _apply_2q_pauli_rotation_on_t1t4_for_5q, 
    _apply_2q_pauli_rotation_on_t2t3_for_5q, _apply_2q_pauli_rotation_on_t2t4_for_5q, _apply_2q_pauli_rotation_on_t3t4_for_5q, 
    _apply_2q_diag_on_t0t1_for_5q, _apply_2q_diag_on_t0t2_for_5q, _apply_2q_diag_on_t0t3_for_5q, _apply_2q_diag_on_t0t4_for_5q, 
    _apply_2q_diag_on_t1t2_for_5q, _apply_2q_diag_on_t1t3_for_5q, _apply_2q_diag_on_t1t4_for_5q, 
    _apply_2q_diag_on_t2t3_for_5q, _apply_2q_diag_on_t2t4_for_5q, _apply_2q_diag_on_t3t4_for_5q 
)
from triton_qml.fusion_gate_4q_triton_kernel import (
    _apply_1q_gate_on_t0_for_4q, _apply_1q_gate_on_t1_for_4q, _apply_1q_gate_on_t2_for_4q, _apply_1q_gate_on_t3_for_4q, 
    _apply_1q_diag_gate_on_t0_for_4q, _apply_1q_diag_gate_on_t1_for_4q, _apply_1q_diag_gate_on_t2_for_4q, _apply_1q_diag_gate_on_t3_for_4q, 
    _apply_2q_pauli_rotation_on_t0t1_for_4q, _apply_2q_pauli_rotation_on_t0t2_for_4q, _apply_2q_pauli_rotation_on_t0t3_for_4q, 
    _apply_2q_pauli_rotation_on_t1t2_for_4q, _apply_2q_pauli_rotation_on_t1t3_for_4q, _apply_2q_pauli_rotation_on_t2t3_for_4q, 
    _apply_2q_diag_on_t0t1_for_4q, _apply_2q_diag_on_t0t2_for_4q, _apply_2q_diag_on_t0t3_for_4q, 
    _apply_2q_diag_on_t1t2_for_4q, _apply_2q_diag_on_t1t3_for_4q, _apply_2q_diag_on_t2t3_for_4q
)
from triton_qml.fusion_gate_4q_triton_backward_kernel import (
    _backward_1q_on_t0_for_4q, _backward_1q_on_t1_for_4q, _backward_1q_on_t2_for_4q, _backward_1q_on_t3_for_4q, 
    _backward_1q_diag_on_t0_for_4q, _backward_1q_diag_on_t1_for_4q, _backward_1q_diag_on_t2_for_4q, _backward_1q_diag_on_t3_for_4q, 
    _backward_2q_diag_on_t0t1_for_4q, _backward_2q_diag_on_t0t2_for_4q, _backward_2q_diag_on_t0t3_for_4q, 
    _backward_2q_diag_on_t1t2_for_4q, _backward_2q_diag_on_t1t3_for_4q, _backward_2q_diag_on_t2t3_for_4q, 
    _backward_2q_pauli_rotation_on_t0t1_for_4q, _backward_2q_pauli_rotation_on_t0t2_for_4q, _backward_2q_pauli_rotation_on_t0t3_for_4q, 
    _backward_2q_pauli_rotation_on_t1t2_for_4q, _backward_2q_pauli_rotation_on_t1t3_for_4q, _backward_2q_pauli_rotation_on_t2t3_for_4q
)
from triton_qml.utils_autograd import get_block_and_warp_size

########################
# GPU device functions #
########################
@triton.jit
def _backward_1q_on_t0_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_on_t0_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_on_t0_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t1_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_on_t1_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_on_t1_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t2_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_on_t2_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_on_t2_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_on_t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_on_t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, 
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi10000_r, psi10000_i = _apply_1q_gate(psi00000_r, psi00000_i, psi10000_r, psi10000_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00001_r, psi00001_i, psi10001_r, psi10001_i = _apply_1q_gate(psi00001_r, psi00001_i, psi10001_r, psi10001_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00010_r, psi00010_i, psi10010_r, psi10010_i = _apply_1q_gate(psi00010_r, psi00010_i, psi10010_r, psi10010_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00011_r, psi00011_i, psi10011_r, psi10011_i = _apply_1q_gate(psi00011_r, psi00011_i, psi10011_r, psi10011_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real00 = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                      + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                      + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                      + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                      + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                      + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                      + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                      + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i)
    psi00100_r, psi00100_i, psi10100_r, psi10100_i = _apply_1q_gate(psi00100_r, psi00100_i, psi10100_r, psi10100_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00101_r, psi00101_i, psi10101_r, psi10101_i = _apply_1q_gate(psi00101_r, psi00101_i, psi10101_r, psi10101_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00110_r, psi00110_i, psi10110_r, psi10110_i = _apply_1q_gate(psi00110_r, psi00110_i, psi10110_r, psi10110_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00111_r, psi00111_i, psi10111_r, psi10111_i = _apply_1q_gate(psi00111_r, psi00111_i, psi10111_r, psi10111_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    grad_theta_real01 = _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                      + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                      + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                      + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                      + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                      + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                      + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                      + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i)
    grad_theta_real0 = grad_theta_real00 + grad_theta_real01
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj10000_r, adj10000_i = _apply_1q_gate(adj00000_r, adj00000_i, adj10000_r, adj10000_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00001_r, adj00001_i, adj10001_r, adj10001_i = _apply_1q_gate(adj00001_r, adj00001_i, adj10001_r, adj10001_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00010_r, adj00010_i, adj10010_r, adj10010_i = _apply_1q_gate(adj00010_r, adj00010_i, adj10010_r, adj10010_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00011_r, adj00011_i, adj10011_r, adj10011_i = _apply_1q_gate(adj00011_r, adj00011_i, adj10011_r, adj10011_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00100_r, adj00100_i, adj10100_r, adj10100_i = _apply_1q_gate(adj00100_r, adj00100_i, adj10100_r, adj10100_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00101_r, adj00101_i, adj10101_r, adj10101_i = _apply_1q_gate(adj00101_r, adj00101_i, adj10101_r, adj10101_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00110_r, adj00110_i, adj10110_r, adj10110_i = _apply_1q_gate(adj00110_r, adj00110_i, adj10110_r, adj10110_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj00111_r, adj00111_i, adj10111_r, adj10111_i = _apply_1q_gate(adj00111_r, adj00111_i, adj10111_r, adj10111_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)

    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi01000_r, psi01000_i, psi11000_r, psi11000_i = _apply_1q_gate(psi01000_r, psi01000_i, psi11000_r, psi11000_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01001_r, psi01001_i, psi11001_r, psi11001_i = _apply_1q_gate(psi01001_r, psi01001_i, psi11001_r, psi11001_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01010_r, psi01010_i, psi11010_r, psi11010_i = _apply_1q_gate(psi01010_r, psi01010_i, psi11010_r, psi11010_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01011_r, psi01011_i, psi11011_r, psi11011_i = _apply_1q_gate(psi01011_r, psi01011_i, psi11011_r, psi11011_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real10 = _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                      + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                      + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                      + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                      + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                      + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                      + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                      + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i)
    psi01100_r, psi01100_i, psi11100_r, psi11100_i = _apply_1q_gate(psi01100_r, psi01100_i, psi11100_r, psi11100_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01101_r, psi01101_i, psi11101_r, psi11101_i = _apply_1q_gate(psi01101_r, psi01101_i, psi11101_r, psi11101_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01110_r, psi01110_i, psi11110_r, psi11110_i = _apply_1q_gate(psi01110_r, psi01110_i, psi11110_r, psi11110_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01111_r, psi01111_i, psi11111_r, psi11111_i = _apply_1q_gate(psi01111_r, psi01111_i, psi11111_r, psi11111_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i)
    grad_theta_real11 = _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                      + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                      + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                      + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                      + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                      + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                      + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                      + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)
    grad_theta_real1 = grad_theta_real10 + grad_theta_real11
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj01000_r, adj01000_i, adj11000_r, adj11000_i = _apply_1q_gate(adj01000_r, adj01000_i, adj11000_r, adj11000_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01001_r, adj01001_i, adj11001_r, adj11001_i = _apply_1q_gate(adj01001_r, adj01001_i, adj11001_r, adj11001_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01010_r, adj01010_i, adj11010_r, adj11010_i = _apply_1q_gate(adj01010_r, adj01010_i, adj11010_r, adj11010_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01011_r, adj01011_i, adj11011_r, adj11011_i = _apply_1q_gate(adj01011_r, adj01011_i, adj11011_r, adj11011_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01100_r, adj01100_i, adj11100_r, adj11100_i = _apply_1q_gate(adj01100_r, adj01100_i, adj11100_r, adj11100_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01101_r, adj01101_i, adj11101_r, adj11101_i = _apply_1q_gate(adj01101_r, adj01101_i, adj11101_r, adj11101_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01110_r, adj01110_i, adj11110_r, adj11110_i = _apply_1q_gate(adj01110_r, adj01110_i, adj11110_r, adj11110_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    adj01111_r, adj01111_i, adj11111_r, adj11111_i = _apply_1q_gate(adj01111_r, adj01111_i, adj11111_r, adj11111_i, U00_r, -U00_i, U10_r, -U10_i, U01_r, -U01_i, U11_r, -U11_i)
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


@triton.jit
def _backward_1q_diag_on_t0_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_diag_on_t0_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_diag_on_t0_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t1_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_diag_on_t1_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_diag_on_t1_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t2_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_diag_on_t2_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_diag_on_t2_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    U00_r, U00_i, U11_r, U11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_diag_on_t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_diag_on_t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi10000_r, psi10000_i = _apply_1q_diag_gate(psi00000_r, psi00000_i, psi10000_r, psi10000_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00001_r, psi00001_i, psi10001_r, psi10001_i = _apply_1q_diag_gate(psi00001_r, psi00001_i, psi10001_r, psi10001_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00010_r, psi00010_i, psi10010_r, psi10010_i = _apply_1q_diag_gate(psi00010_r, psi00010_i, psi10010_r, psi10010_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00011_r, psi00011_i, psi10011_r, psi10011_i = _apply_1q_diag_gate(psi00011_r, psi00011_i, psi10011_r, psi10011_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real00 = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                      + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                      + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                      + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                      + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                      + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                      + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                      + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i)
    psi00100_r, psi00100_i, psi10100_r, psi10100_i = _apply_1q_diag_gate(psi00100_r, psi00100_i, psi10100_r, psi10100_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00101_r, psi00101_i, psi10101_r, psi10101_i = _apply_1q_diag_gate(psi00101_r, psi00101_i, psi10101_r, psi10101_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00110_r, psi00110_i, psi10110_r, psi10110_i = _apply_1q_diag_gate(psi00110_r, psi00110_i, psi10110_r, psi10110_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi00111_r, psi00111_i, psi10111_r, psi10111_i = _apply_1q_diag_gate(psi00111_r, psi00111_i, psi10111_r, psi10111_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    grad_theta_real01 = _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                      + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                      + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                      + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                      + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                      + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                      + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                      + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i)
    grad_theta_real0 = grad_theta_real00 + grad_theta_real01
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj10000_r, adj10000_i = _apply_1q_diag_gate(adj00000_r, adj00000_i, adj10000_r, adj10000_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00001_r, adj00001_i, adj10001_r, adj10001_i = _apply_1q_diag_gate(adj00001_r, adj00001_i, adj10001_r, adj10001_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00010_r, adj00010_i, adj10010_r, adj10010_i = _apply_1q_diag_gate(adj00010_r, adj00010_i, adj10010_r, adj10010_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00011_r, adj00011_i, adj10011_r, adj10011_i = _apply_1q_diag_gate(adj00011_r, adj00011_i, adj10011_r, adj10011_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00100_r, adj00100_i, adj10100_r, adj10100_i = _apply_1q_diag_gate(adj00100_r, adj00100_i, adj10100_r, adj10100_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00101_r, adj00101_i, adj10101_r, adj10101_i = _apply_1q_diag_gate(adj00101_r, adj00101_i, adj10101_r, adj10101_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00110_r, adj00110_i, adj10110_r, adj10110_i = _apply_1q_diag_gate(adj00110_r, adj00110_i, adj10110_r, adj10110_i, U00_r, -U00_i, U11_r, -U11_i)
    adj00111_r, adj00111_i, adj10111_r, adj10111_i = _apply_1q_diag_gate(adj00111_r, adj00111_i, adj10111_r, adj10111_i, U00_r, -U00_i, U11_r, -U11_i)

    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi01000_r, psi01000_i, psi11000_r, psi11000_i = _apply_1q_diag_gate(psi01000_r, psi01000_i, psi11000_r, psi11000_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01001_r, psi01001_i, psi11001_r, psi11001_i = _apply_1q_diag_gate(psi01001_r, psi01001_i, psi11001_r, psi11001_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01010_r, psi01010_i, psi11010_r, psi11010_i = _apply_1q_diag_gate(psi01010_r, psi01010_i, psi11010_r, psi11010_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01011_r, psi01011_i, psi11011_r, psi11011_i = _apply_1q_diag_gate(psi01011_r, psi01011_i, psi11011_r, psi11011_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real10 = _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                      + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                      + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                      + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                      + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                      + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                      + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                      + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i)
    psi01100_r, psi01100_i, psi11100_r, psi11100_i = _apply_1q_diag_gate(psi01100_r, psi01100_i, psi11100_r, psi11100_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01101_r, psi01101_i, psi11101_r, psi11101_i = _apply_1q_diag_gate(psi01101_r, psi01101_i, psi11101_r, psi11101_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01110_r, psi01110_i, psi11110_r, psi11110_i = _apply_1q_diag_gate(psi01110_r, psi01110_i, psi11110_r, psi11110_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    psi01111_r, psi01111_i, psi11111_r, psi11111_i = _apply_1q_diag_gate(psi01111_r, psi01111_i, psi11111_r, psi11111_i, dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i)
    grad_theta_real11 = _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                      + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                      + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                      + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                      + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                      + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                      + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                      + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)
    grad_theta_real1 = grad_theta_real10 + grad_theta_real11
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj01000_r, adj01000_i, adj11000_r, adj11000_i = _apply_1q_diag_gate(adj01000_r, adj01000_i, adj11000_r, adj11000_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01001_r, adj01001_i, adj11001_r, adj11001_i = _apply_1q_diag_gate(adj01001_r, adj01001_i, adj11001_r, adj11001_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01010_r, adj01010_i, adj11010_r, adj11010_i = _apply_1q_diag_gate(adj01010_r, adj01010_i, adj11010_r, adj11010_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01011_r, adj01011_i, adj11011_r, adj11011_i = _apply_1q_diag_gate(adj01011_r, adj01011_i, adj11011_r, adj11011_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01100_r, adj01100_i, adj11100_r, adj11100_i = _apply_1q_diag_gate(adj01100_r, adj01100_i, adj11100_r, adj11100_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01101_r, adj01101_i, adj11101_r, adj11101_i = _apply_1q_diag_gate(adj01101_r, adj01101_i, adj11101_r, adj11101_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01110_r, adj01110_i, adj11110_r, adj11110_i = _apply_1q_diag_gate(adj01110_r, adj01110_i, adj11110_r, adj11110_i, U00_r, -U00_i, U11_r, -U11_i)
    adj01111_r, adj01111_i, adj11111_r, adj11111_i = _apply_1q_diag_gate(adj01111_r, adj01111_i, adj11111_r, adj11111_i, U00_r, -U00_i, U11_r, -U11_i)
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


@triton.jit
def _backward_2q_pauli_rotation_on_t0t1_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t0t1_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t0t1_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t2_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t0t2_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t0t2_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t0t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t0t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, 
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi10010_r, psi10010_i, psi10011_r, psi10011_i = _apply_2q_pauli_rotation_gate(
        psi00010_r, psi00010_i, psi00011_r, psi00011_i, 
        psi10010_r, psi10010_i, psi10011_r, psi10011_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i = _apply_2q_pauli_rotation_gate(
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, 
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi10110_r, psi10110_i, psi10111_r, psi10111_i = _apply_2q_pauli_rotation_gate(
        psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real0= _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, \
    adj10000_r, adj10000_i, adj10001_r, adj10001_i  = _apply_2q_pauli_rotation_gate(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, 
        adj10000_r, adj10000_i, adj10001_r, adj10001_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj10010_r, adj10010_i, adj10011_r, adj10011_i  = _apply_2q_pauli_rotation_gate(
        adj00010_r, adj00010_i, adj00011_r, adj00011_i, 
        adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i  = _apply_2q_pauli_rotation_gate(
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, 
        adj10100_r, adj10100_i, adj10101_r, adj10101_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj10110_r, adj10110_i, adj10111_r, adj10111_i  = _apply_2q_pauli_rotation_gate(
        adj00110_r, adj00110_i, adj00111_r, adj00111_i, 
        adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )

    # |v_prime> = dU/dtheta |psi_in> を計算
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i = _apply_2q_pauli_rotation_gate(
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi11010_r, psi11010_i, psi11011_r, psi11011_i = _apply_2q_pauli_rotation_gate(
        psi01010_r, psi01010_i, psi01011_r, psi01011_i, 
        psi11010_r, psi11010_i, psi11011_r, psi11011_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i = _apply_2q_pauli_rotation_gate(
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, 
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real1= _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i  = _apply_2q_pauli_rotation_gate(
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, 
        adj11000_r, adj11000_i, adj11001_r, adj11001_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj11010_r, adj11010_i, adj11011_r, adj11011_i  = _apply_2q_pauli_rotation_gate(
        adj01010_r, adj01010_i, adj01011_r, adj01011_i, 
        adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i  = _apply_2q_pauli_rotation_gate(
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, 
        adj11100_r, adj11100_i, adj11101_r, adj11101_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
    adj11110_r, adj11110_i, adj11111_r, adj11111_i  = _apply_2q_pauli_rotation_gate(
        adj01110_r, adj01110_i, adj01111_r, adj01111_i, 
        adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t1t2_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t1t2_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t1t2_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t1t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t1t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t1t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t1t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    # 0
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi00000_r, psi00000_i, psi00010_r, psi00010_i, \
    psi10000_r, psi10000_i, psi10010_r, psi10010_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi00010_r, psi00010_i, 
        psi10000_r, psi10000_i, psi10010_r, psi10010_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00001_r, psi00001_i, psi00011_r, psi00011_i, \
    psi10001_r, psi10001_i, psi10011_r, psi10011_i = _apply_2q_pauli_rotation_gate(
        psi00001_r, psi00001_i, psi00011_r, psi00011_i, 
        psi10001_r, psi10001_i, psi10011_r, psi10011_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00100_r, psi00100_i, psi00110_r, psi00110_i, \
    psi10100_r, psi10100_i, psi10110_r, psi10110_i = _apply_2q_pauli_rotation_gate(
        psi00100_r, psi00100_i, psi00110_r, psi00110_i, 
        psi10100_r, psi10100_i, psi10110_r, psi10110_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00101_r, psi00101_i, psi00111_r, psi00111_i, \
    psi10101_r, psi10101_i, psi10111_r, psi10111_i = _apply_2q_pauli_rotation_gate(
        psi00101_r, psi00101_i, psi00111_r, psi00111_i, 
        psi10101_r, psi10101_i, psi10111_r, psi10111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real0 = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                     + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                     + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                     + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                     + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                     + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                     + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                     + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                     + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                     + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                     + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                     + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                     + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                     + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                     + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                     + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00010_r, adj00010_i, \
    adj10000_r, adj10000_i, adj10010_r, adj10010_i  = _apply_2q_pauli_rotation_gate(
        adj00000_r, adj00000_i, adj00010_r, adj00010_i, 
        adj10000_r, adj10000_i, adj10010_r, adj10010_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00001_r, adj00001_i, adj00011_r, adj00011_i, \
    adj10001_r, adj10001_i, adj10011_r, adj10011_i  = _apply_2q_pauli_rotation_gate(
        adj00001_r, adj00001_i, adj00011_r, adj00011_i, 
        adj10001_r, adj10001_i, adj10011_r, adj10011_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00100_r, adj00100_i, adj00110_r, adj00110_i, \
    adj10100_r, adj10100_i, adj10110_r, adj10110_i  = _apply_2q_pauli_rotation_gate(
        adj00100_r, adj00100_i, adj00110_r, adj00110_i, 
        adj10100_r, adj10100_i, adj10110_r, adj10110_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00101_r, adj00101_i, adj00111_r, adj00111_i, \
    adj10101_r, adj10101_i, adj10111_r, adj10111_i  = _apply_2q_pauli_rotation_gate(
        adj00101_r, adj00101_i, adj00111_r, adj00111_i, 
        adj10101_r, adj10101_i, adj10111_r, adj10111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )

    # 1
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi01000_r, psi01000_i, psi01010_r, psi01010_i, \
    psi11000_r, psi11000_i, psi11010_r, psi11010_i = _apply_2q_pauli_rotation_gate(
        psi01000_r, psi01000_i, psi01010_r, psi01010_i, 
        psi11000_r, psi11000_i, psi11010_r, psi11010_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01001_r, psi01001_i, psi01011_r, psi01011_i, \
    psi11001_r, psi11001_i, psi11011_r, psi11011_i = _apply_2q_pauli_rotation_gate(
        psi01001_r, psi01001_i, psi01011_r, psi01011_i, 
        psi11001_r, psi11001_i, psi11011_r, psi11011_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01100_r, psi01100_i, psi01110_r, psi01110_i, \
    psi11100_r, psi11100_i, psi11110_r, psi11110_i = _apply_2q_pauli_rotation_gate(
        psi01100_r, psi01100_i, psi01110_r, psi01110_i, 
        psi11100_r, psi11100_i, psi11110_r, psi11110_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01101_r, psi01101_i, psi01111_r, psi01111_i, \
    psi11101_r, psi11101_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi01101_r, psi01101_i, psi01111_r, psi01111_i, 
        psi11101_r, psi11101_i, psi11111_r, psi11111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real1= _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj01000_r, adj01000_i, adj01010_r, adj01010_i, \
    adj11000_r, adj11000_i, adj11010_r, adj11010_i  = _apply_2q_pauli_rotation_gate(
        adj01000_r, adj01000_i, adj01010_r, adj01010_i, 
        adj11000_r, adj11000_i, adj11010_r, adj11010_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01001_r, adj01001_i, adj01011_r, adj01011_i, \
    adj11001_r, adj11001_i, adj11011_r, adj11011_i  = _apply_2q_pauli_rotation_gate(
        adj01001_r, adj01001_i, adj01011_r, adj01011_i, 
        adj11001_r, adj11001_i, adj11011_r, adj11011_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01100_r, adj01100_i, adj01110_r, adj01110_i, \
    adj11100_r, adj11100_i, adj11110_r, adj11110_i  = _apply_2q_pauli_rotation_gate(
        adj01100_r, adj01100_i, adj01110_r, adj01110_i, 
        adj11100_r, adj11100_i, adj11110_r, adj11110_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01101_r, adj01101_i, adj01111_r, adj01111_i, \
    adj11101_r, adj11101_i, adj11111_r, adj11111_i  = _apply_2q_pauli_rotation_gate(
        adj01101_r, adj01101_i, adj01111_r, adj01111_i, 
        adj11101_r, adj11101_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t2t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t2t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i,
        U30_r, U30_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t2t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t2t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi00100_r, psi00100_i, \
    psi10000_r, psi10000_i, psi10100_r, psi10100_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi00100_r, psi00100_i, 
        psi10000_r, psi10000_i, psi10100_r, psi10100_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00001_r, psi00001_i, psi00101_r, psi00101_i, \
    psi10001_r, psi10001_i, psi10101_r, psi10101_i = _apply_2q_pauli_rotation_gate(
        psi00001_r, psi00001_i, psi00101_r, psi00101_i, 
        psi10001_r, psi10001_i, psi10101_r, psi10101_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00010_r, psi00010_i, psi00110_r, psi00110_i, \
    psi10010_r, psi10010_i, psi10110_r, psi10110_i = _apply_2q_pauli_rotation_gate(
        psi00010_r, psi00010_i, psi00110_r, psi00110_i, 
        psi10010_r, psi10010_i, psi10110_r, psi10110_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00011_r, psi00011_i, psi00111_r, psi00111_i, \
    psi10011_r, psi10011_i, psi10111_r, psi10111_i = _apply_2q_pauli_rotation_gate(
        psi00011_r, psi00011_i, psi00111_r, psi00111_i, 
        psi10011_r, psi10011_i, psi10111_r, psi10111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real0= _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i)
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00100_r, adj00100_i, \
    adj10000_r, adj10000_i, adj10100_r, adj10100_i  = _apply_2q_pauli_rotation_gate(
        adj00000_r, adj00000_i, adj00100_r, adj00100_i, 
        adj10000_r, adj10000_i, adj10100_r, adj10100_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00001_r, adj00001_i, adj00101_r, adj00101_i, \
    adj10001_r, adj10001_i, adj10101_r, adj10101_i  = _apply_2q_pauli_rotation_gate(
        adj00001_r, adj00001_i, adj00101_r, adj00101_i, 
        adj10001_r, adj10001_i, adj10101_r, adj10101_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00010_r, adj00010_i, adj00110_r, adj00110_i, \
    adj10010_r, adj10010_i, adj10110_r, adj10110_i  = _apply_2q_pauli_rotation_gate(
        adj00010_r, adj00010_i, adj00110_r, adj00110_i, 
        adj10010_r, adj10010_i, adj10110_r, adj10110_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00011_r, adj00011_i, adj00111_r, adj00111_i, \
    adj10011_r, adj10011_i, adj10111_r, adj10111_i  = _apply_2q_pauli_rotation_gate(
        adj00011_r, adj00011_i, adj00111_r, adj00111_i, 
        adj10011_r, adj10011_i, adj10111_r, adj10111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    # 1
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi01000_r, psi01000_i, psi01100_r, psi01100_i, \
    psi11000_r, psi11000_i, psi11100_r, psi11100_i = _apply_2q_pauli_rotation_gate(
        psi01000_r, psi01000_i, psi01100_r, psi01100_i, 
        psi11000_r, psi11000_i, psi11100_r, psi11100_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01001_r, psi01001_i, psi01101_r, psi01101_i, \
    psi11001_r, psi11001_i, psi11101_r, psi11101_i = _apply_2q_pauli_rotation_gate(
        psi01001_r, psi01001_i, psi01101_r, psi01101_i, 
        psi11001_r, psi11001_i, psi11101_r, psi11101_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01010_r, psi01010_i, psi01110_r, psi01110_i, \
    psi11010_r, psi11010_i, psi11110_r, psi11110_i = _apply_2q_pauli_rotation_gate(
        psi01010_r, psi01010_i, psi01110_r, psi01110_i, 
        psi11010_r, psi11010_i, psi11110_r, psi11110_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi01011_r, psi01011_i, psi01111_r, psi01111_i, \
    psi11011_r, psi11011_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi01011_r, psi01011_i, psi01111_r, psi01111_i, 
        psi11011_r, psi11011_i, psi11111_r, psi11111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real1= _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj01000_r, adj01000_i, adj01100_r, adj01100_i, \
    adj11000_r, adj11000_i, adj11100_r, adj11100_i  = _apply_2q_pauli_rotation_gate(
        adj01000_r, adj01000_i, adj01100_r, adj01100_i, 
        adj11000_r, adj11000_i, adj11100_r, adj11100_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01001_r, adj01001_i, adj01101_r, adj01101_i, \
    adj11001_r, adj11001_i, adj11101_r, adj11101_i  = _apply_2q_pauli_rotation_gate(
        adj01001_r, adj01001_i, adj01101_r, adj01101_i, 
        adj11001_r, adj11001_i, adj11101_r, adj11101_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01010_r, adj01010_i, adj01110_r, adj01110_i, \
    adj11010_r, adj11010_i, adj11110_r, adj11110_i  = _apply_2q_pauli_rotation_gate(
        adj01010_r, adj01010_i, adj01110_r, adj01110_i, 
        adj11010_r, adj11010_i, adj11110_r, adj11110_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj01011_r, adj01011_i, adj01111_r, adj01111_i, \
    adj11011_r, adj11011_i, adj11111_r, adj11111_i  = _apply_2q_pauli_rotation_gate(
        adj01011_r, adj01011_i, adj01111_r, adj01111_i, 
        adj11011_r, adj11011_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t3t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi01000_r, psi01000_i, \
    psi10000_r, psi10000_i, psi11000_r, psi11000_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi01000_r, psi01000_i, 
        psi10000_r, psi10000_i, psi11000_r, psi11000_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00001_r, psi00001_i, psi01001_r, psi01001_i, \
    psi10001_r, psi10001_i, psi11001_r, psi11001_i = _apply_2q_pauli_rotation_gate(
        psi00001_r, psi00001_i, psi01001_r, psi01001_i, 
        psi10001_r, psi10001_i, psi11001_r, psi11001_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00010_r, psi00010_i, psi01010_r, psi01010_i, \
    psi10010_r, psi10010_i, psi11010_r, psi11010_i = _apply_2q_pauli_rotation_gate(
        psi00010_r, psi00010_i, psi01010_r, psi01010_i, 
        psi10010_r, psi10010_i, psi11010_r, psi11010_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00011_r, psi00011_i, psi01011_r, psi01011_i, \
    psi10011_r, psi10011_i, psi11011_r, psi11011_i = _apply_2q_pauli_rotation_gate(
        psi00011_r, psi00011_i, psi01011_r, psi01011_i, 
        psi10011_r, psi10011_i, psi11011_r, psi11011_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real0= _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i)
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj01000_r, adj01000_i, \
    adj10000_r, adj10000_i, adj11000_r, adj11000_i  = _apply_2q_pauli_rotation_gate(
        adj00000_r, adj00000_i, adj01000_r, adj01000_i, 
        adj10000_r, adj10000_i, adj11000_r, adj11000_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00001_r, adj00001_i, adj01001_r, adj01001_i, \
    adj10001_r, adj10001_i, adj11001_r, adj11001_i  = _apply_2q_pauli_rotation_gate(
        adj00001_r, adj00001_i, adj01001_r, adj01001_i, 
        adj10001_r, adj10001_i, adj11001_r, adj11001_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00010_r, adj00010_i, adj01010_r, adj01010_i, \
    adj10010_r, adj10010_i, adj11010_r, adj11010_i  = _apply_2q_pauli_rotation_gate(
        adj00010_r, adj00010_i, adj01010_r, adj01010_i, 
        adj10010_r, adj10010_i, adj11010_r, adj11010_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00011_r, adj00011_i, adj01011_r, adj01011_i, \
    adj10011_r, adj10011_i, adj11011_r, adj11011_i  = _apply_2q_pauli_rotation_gate(
        adj00011_r, adj00011_i, adj01011_r, adj01011_i, 
        adj10011_r, adj10011_i, adj11011_r, adj11011_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    # 1
    # |v_prime> = dU/dtheta |psi_in> を計算
    psi00100_r, psi00100_i, psi01100_r, psi01100_i, \
    psi10100_r, psi10100_i, psi11100_r, psi11100_i = _apply_2q_pauli_rotation_gate(
        psi00100_r, psi00100_i, psi01100_r, psi01100_i, 
        psi10100_r, psi10100_i, psi11100_r, psi11100_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00101_r, psi00101_i, psi01101_r, psi01101_i, \
    psi10101_r, psi10101_i, psi11101_r, psi11101_i = _apply_2q_pauli_rotation_gate(
        psi00101_r, psi00101_i, psi01101_r, psi01101_i, 
        psi10101_r, psi10101_i, psi11101_r, psi11101_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00110_r, psi00110_i, psi01110_r, psi01110_i, \
    psi10110_r, psi10110_i, psi11110_r, psi11110_i = _apply_2q_pauli_rotation_gate(
        psi00110_r, psi00110_i, psi01110_r, psi01110_i, 
        psi10110_r, psi10110_i, psi11110_r, psi11110_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    psi00111_r, psi00111_i, psi01111_r, psi01111_i, \
    psi10111_r, psi10111_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi00111_r, psi00111_i, psi01111_r, psi01111_i, 
        psi10111_r, psi10111_i, psi11111_r, psi11111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real1= _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)
    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00100_r, adj00100_i, adj01100_r, adj01100_i, \
    adj10100_r, adj10100_i, adj11100_r, adj11100_i  = _apply_2q_pauli_rotation_gate(
        adj00100_r, adj00100_i, adj01100_r, adj01100_i, 
        adj10100_r, adj10100_i, adj11100_r, adj11100_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00101_r, adj00101_i, adj01101_r, adj01101_i, \
    adj10101_r, adj10101_i, adj11101_r, adj11101_i  = _apply_2q_pauli_rotation_gate(
        adj00101_r, adj00101_i, adj01101_r, adj01101_i, 
        adj10101_r, adj10101_i, adj11101_r, adj11101_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00110_r, adj00110_i, adj01110_r, adj01110_i, \
    adj10110_r, adj10110_i, adj11110_r, adj11110_i  = _apply_2q_pauli_rotation_gate(
        adj00110_r, adj00110_i, adj01110_r, adj01110_i, 
        adj10110_r, adj10110_i, adj11110_r, adj11110_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    adj00111_r, adj00111_i, adj01111_r, adj01111_i, \
    adj10111_r, adj10111_i, adj11111_r, adj11111_i  = _apply_2q_pauli_rotation_gate(
        adj00111_r, adj00111_i, adj01111_r, adj01111_i, 
        adj10111_r, adj10111_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t1_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t0t1_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t0t1_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t2_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t0t2_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t0t2_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t0t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t0t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t4_for_5q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i) \
                    + _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i  = _apply_2q_diag_on_t0t4_for_5q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    # grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t1t2_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t1t2_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t1t2_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t1t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t1t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t1t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t1t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t4_for_5q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i) \
                    + _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i  = _apply_2q_diag_on_t1t4_for_5q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    # grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t2t3_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t2t3_for_4q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t2t3_for_4q(
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t2t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t2t4_for_5q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i) \
                    + _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i  = _apply_2q_diag_on_t2t4_for_5q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    # grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t3t4_for_5q(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t3t4_for_5q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj00000_r, -adj00000_i, psi00000_r, psi00000_i) \
                    + _multiply_complex_numbers_real(adj00001_r, -adj00001_i, psi00001_r, psi00001_i) \
                    + _multiply_complex_numbers_real(adj00010_r, -adj00010_i, psi00010_r, psi00010_i) \
                    + _multiply_complex_numbers_real(adj00011_r, -adj00011_i, psi00011_r, psi00011_i) \
                    + _multiply_complex_numbers_real(adj00100_r, -adj00100_i, psi00100_r, psi00100_i) \
                    + _multiply_complex_numbers_real(adj00101_r, -adj00101_i, psi00101_r, psi00101_i) \
                    + _multiply_complex_numbers_real(adj00110_r, -adj00110_i, psi00110_r, psi00110_i) \
                    + _multiply_complex_numbers_real(adj00111_r, -adj00111_i, psi00111_r, psi00111_i) \
                    + _multiply_complex_numbers_real(adj10000_r, -adj10000_i, psi10000_r, psi10000_i) \
                    + _multiply_complex_numbers_real(adj10001_r, -adj10001_i, psi10001_r, psi10001_i) \
                    + _multiply_complex_numbers_real(adj10010_r, -adj10010_i, psi10010_r, psi10010_i) \
                    + _multiply_complex_numbers_real(adj10011_r, -adj10011_i, psi10011_r, psi10011_i) \
                    + _multiply_complex_numbers_real(adj10100_r, -adj10100_i, psi10100_r, psi10100_i) \
                    + _multiply_complex_numbers_real(adj10101_r, -adj10101_i, psi10101_r, psi10101_i) \
                    + _multiply_complex_numbers_real(adj10110_r, -adj10110_i, psi10110_r, psi10110_i) \
                    + _multiply_complex_numbers_real(adj10111_r, -adj10111_i, psi10111_r, psi10111_i) \
                    + _multiply_complex_numbers_real(adj01000_r, -adj01000_i, psi01000_r, psi01000_i) \
                    + _multiply_complex_numbers_real(adj01001_r, -adj01001_i, psi01001_r, psi01001_i) \
                    + _multiply_complex_numbers_real(adj01010_r, -adj01010_i, psi01010_r, psi01010_i) \
                    + _multiply_complex_numbers_real(adj01011_r, -adj01011_i, psi01011_r, psi01011_i) \
                    + _multiply_complex_numbers_real(adj01100_r, -adj01100_i, psi01100_r, psi01100_i) \
                    + _multiply_complex_numbers_real(adj01101_r, -adj01101_i, psi01101_r, psi01101_i) \
                    + _multiply_complex_numbers_real(adj01110_r, -adj01110_i, psi01110_r, psi01110_i) \
                    + _multiply_complex_numbers_real(adj01111_r, -adj01111_i, psi01111_r, psi01111_i) \
                    + _multiply_complex_numbers_real(adj11000_r, -adj11000_i, psi11000_r, psi11000_i) \
                    + _multiply_complex_numbers_real(adj11001_r, -adj11001_i, psi11001_r, psi11001_i) \
                    + _multiply_complex_numbers_real(adj11010_r, -adj11010_i, psi11010_r, psi11010_i) \
                    + _multiply_complex_numbers_real(adj11011_r, -adj11011_i, psi11011_r, psi11011_i) \
                    + _multiply_complex_numbers_real(adj11100_r, -adj11100_i, psi11100_r, psi11100_i) \
                    + _multiply_complex_numbers_real(adj11101_r, -adj11101_i, psi11101_r, psi11101_i) \
                    + _multiply_complex_numbers_real(adj11110_r, -adj11110_i, psi11110_r, psi11110_i) \
                    + _multiply_complex_numbers_real(adj11111_r, -adj11111_i, psi11111_r, psi11111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i  = _apply_2q_diag_on_t3t4_for_5q(
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    # grad_theta_real = grad_theta_real0 + grad_theta_real1
    return adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_5q_backward_device(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    current_theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx, Ry
        if current_gate_id==0:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        else: # current_gate_id==1
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
        if local_target1_id==0: # acting on t0
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_gate_on_t0_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_on_t0_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_gate_on_t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_on_t1_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==2:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_gate_on_t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_on_t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==3:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_gate_on_t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_on_t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # local_target1_id==4: 
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_gate_on_t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_on_t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
    elif current_gate_id==2: # rz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        if local_target1_id==0:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t0_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_diag_on_t0_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_diag_on_t1_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==2:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_diag_on_t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==3:
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_diag_on_t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # local_target1_id==4: 
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_1q_diag_on_t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag = _calculate_dU_dtheta_rxx(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(current_theta)
        else: # current_gate_id==7
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_ryy(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(current_theta)
        if flag==3: # on t1t2, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t1_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==5: # on t0t2, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==9: # on t0t3, b1001=9
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==17:# on t0t4, b10001=17
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t1t2, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t1t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==10: # on t1t3, b1010=10
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t1t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==18: # on t1t4, b10010=18
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t1t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==12: # on t2t3, b01100=12
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t2t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t2t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==20: # on t2t4, b10100=20
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t2t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t2t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t4, b11000=24
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t3t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t3t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
        if flag==3: # on t0t1, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t1_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==5: # on t0t2, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==9: # on t0t3, b1001=9
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==17:# on t0t4, b10001=17
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t1t2, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t1t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==10: # on t1t3, b1010=10
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t1t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==18: # on t1t4, b10010=18
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t1t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==12: # on t2t3, b01100=12
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t2t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t2t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==20: # on t2t4, b10100=20
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t2t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t2t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t4, b11000=24
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t3t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t3t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, \
           adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_5q_backward_device_v2(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    current_theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx, Ry
        if current_gate_id==0:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        else: # current_gate_id==1
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
        if local_target1_id==1:
            # swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
        elif local_target1_id==2:
            # swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
        elif local_target1_id==3:
            # swap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_gate_on_t0_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, -U00_i, U10_r, -U10_i, 
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_on_t0_for_4q(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        if local_target1_id==1:
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
            # swap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
            # swap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t0_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, -U00_i, U10_r, -U10_i, 
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_on_t0_for_4q(
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real0 + grad_theta_real1
        if local_target1_id==1:
            # reswap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        elif local_target1_id==4:
            # re-swap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
    elif current_gate_id==2: # rz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        if local_target1_id==1:
            # swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
        elif local_target1_id==2:
            # swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
        elif local_target1_id==3:
            # swap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_diag_gate_on_t0_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_diag_on_t0_for_4q(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            U00_r, U00_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        if local_target1_id==1:
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
            # swap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
            # swap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t0_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_diag_on_t0_for_4q(
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            U00_r, U00_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real0 + grad_theta_real1
        if local_target1_id==1:
            # reswap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        elif local_target1_id==4:
            # re-swap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag = _calculate_dU_dtheta_rxx(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(current_theta)
        else: # current_gate_id==7
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_ryy(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(current_theta)
        if flag==3: # on t1t2, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t1_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==5: # on t0t2, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==9: # on t0t3, b1001=9
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==17:# on t0t4, b10001=17
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t0t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t1t2, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t1t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==10: # on t1t3, b1010=10
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t1t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==18: # on t1t4, b10010=18
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t1t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==12: # on t2t3, b01100=12
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t2t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t2t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==20: # on t2t4, b10100=20
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t2t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t2t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t4, b11000=24
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_on_t3t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t3t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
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
        if flag==3: # on t0t1, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t1_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==5: # on t0t2, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==9: # on t0t3, b1001=9
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==17:# on t0t4, b10001=17
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t0t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t1t2, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t1t2_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==10: # on t1t3, b1010=10
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t1t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==18: # on t1t4, b10010=18
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t1t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==12: # on t2t3, b01100=12
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t2t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t2t3_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==20: # on t2t4, b10100=20
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t2t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t2t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t4, b11000=24
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t3t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _backward_2q_diag_on_t3t4_for_5q(
                adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
                adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
                adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
                adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
                adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
                adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
                adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
                adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, \
           adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


@triton.jit
def _n_1q_pauli_rotation_sequence_on_5q_backward_device_faster_compile(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    current_theta, current_gate_id, local_target1_id
):
    if (current_gate_id>>1)==0: # Rx or Ry
        if current_gate_id==0:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        else:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)

        if local_target1_id==1:
            # swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
        elif local_target1_id==2:
            # swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
        elif local_target1_id==3:
            # swap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_gate_on_t0_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, -U00_i, U10_r, -U10_i, 
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_on_t0_for_4q(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        if local_target1_id==1:
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
            # swap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
            # swap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t0_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, -U00_i, U10_r, -U10_i, 
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_on_t0_for_4q(
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real0 + grad_theta_real1
        if local_target1_id==1:
            # reswap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        elif local_target1_id==4:
            # re-swap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
    else: # if current_gate_id==2: # rz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        if local_target1_id==1:
            # swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
        elif local_target1_id==2:
            # swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
        elif local_target1_id==3:
            # swap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_diag_gate_on_t0_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_1q_diag_on_t0_for_4q(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            U00_r, U00_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        if local_target1_id==1:
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj00001_r, adj00001_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00101_r, adj00101_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01101_r, adj01101_i
            # swap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj00111_r, adj00111_i
            # swap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t0_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_1q_diag_on_t0_for_4q(
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            U00_r, U00_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real0 + grad_theta_real1
        if local_target1_id==1:
            # reswap
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11101_r, adj11101_i
        elif local_target1_id==2:
            # reswap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11001_r, adj11001_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif local_target1_id==3:
            # reswap
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10101_r, adj10101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        elif local_target1_id==4:
            # re-swap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i
            adj00011_r, adj00011_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00101_r, adj00101_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i
            adj00111_r, adj00111_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01001_r, adj01001_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i
            adj01011_r, adj01011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01101_r, adj01101_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i
            adj01111_r, adj01111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj01111_r, adj01111_i
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, \
           adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_5q_backward_device_faster_compile(
    adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
    adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
    adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
    adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
    adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
    adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
    adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
    adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
    current_theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=2:
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, \
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _n_1q_pauli_rotation_sequence_on_5q_backward_device_faster_compile(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            current_theta, current_gate_id, local_target1_id
        )
    elif current_gate_id<=7: # current_gate_id==6 | current_gate_id==7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag = _calculate_dU_dtheta_rxx(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(current_theta)
        else:
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_ryy(current_theta)
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(current_theta)
        if flag==5: # on t0t2, b00101=5
            # swap between t1 and t2
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            adj00010_r, adj00010_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00010_r, adj00010_i
            adj01010_r, adj01010_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01010_r, adj01010_i
            adj00101_r, adj00101_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj00101_r, adj00101_i
            adj01101_r, adj01101_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj01101_r, adj01101_i
        elif flag==9: # on t0t3, b01001=9
            # swap between t1 and t3
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            adj01000_r, adj01000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj01000_r, adj01000_i
            adj01100_r, adj01100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj01100_r, adj01100_i
            adj01001_r, adj01001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj01101_r, adj01101_i
        elif flag==6: # on t1t2, b00110=6
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i
            psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            adj00100_r, adj00100_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00100_r, adj00100_i
            adj01100_r, adj01100_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01100_r, adj01100_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i
        elif flag==10: # on t1t3, b01010=10
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            adj01000_r, adj01000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj01000_r, adj01000_i
            adj01100_r, adj01100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj01100_r, adj01100_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i
        elif flag==12: # on t2t3, b01100=12
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj01001_r, adj01001_i = adj01001_r, adj01001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj01101_r, adj01101_i = adj01101_r, adj01101_i, adj00111_r, adj00111_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
        elif flag==17:
            # 1**01 -> 0**11, 1**00 -> 0**10
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
            adj10000_r, adj10000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj10000_r, adj10000_i
            adj10100_r, adj10100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj10100_r, adj10100_i
            adj11000_r, adj11000_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj11100_r, adj11100_i
            adj10001_r, adj10001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj01111_r, adj01111_i = adj01111_r, adj01111_i, adj11101_r, adj11101_i
        elif flag==18:
            # 0**01, 0**10, 1**00, | 0**11, 1**01, 1**10
            # 1**00, 0**01, 0**10, | 1**01, 1**10, 0**11
            psi10000_r, psi10000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            adj10000_r, adj10000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj10000_r, adj10000_i
            adj10100_r, adj10100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj10100_r, adj10100_i
            adj11000_r, adj11000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj11100_r, adj11100_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj01111_r, adj01111_i = adj01111_r, adj01111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i
        elif flag==20:
            # 0*001, 0*100, | 0*010, 1*000, | 0*011, 1*100, | 0*110, 1*001, | 0*111, 1*101, | 1*011, 1*110
            # 0*100, 0*001, | 1*000, 0*010, | 1*100, 0*011, | 1*001, 0*110, | 1*101, 0*111, | 1*110, 1*011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi00111_r, psi00111_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01011_r, psi01011_i
            psi01110_r, psi01110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj00111_r, adj00111_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01010_r, adj01010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01011_r, adj01011_i
            adj01110_r, adj01110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==24:
            # 00*01, 01*00, | 00*10, 10*00, | 00*11, 11*00, | 01*10, 10*01, | 01*11, 11*01, | 10*11, 11*10
            # 01*00, 00*01, | 10*00, 00*10, | 11*00, 00*11, | 10*01, 01*10, | 11*01, 01*11, | 11*10, 10*11
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi00011_r, psi00011_i
            psi01010_r, psi01010_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01011_r, psi01011_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi00111_r, psi00111_i
            psi01110_r, psi01110_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj00011_r, adj00011_i
            adj01010_r, adj01010_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01011_r, adj01011_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00110_r, adj00110_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj00111_r, adj00111_i
            adj01110_r, adj01110_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t0t1_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, -U00_i, U30_r, -U30_i,
            U11_r, -U11_i, U21_r, -U21_i, 
            U12_r, -U12_i, U22_r, -U22_i, 
            U03_r, -U03_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_pauli_rotation_on_t0t1_for_4q(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            U00_r, U00_i, U03_r, U03_i,
            U11_r, U11_i, U12_r, U12_i, 
            U21_r, U21_i, U22_r, U22_i,
            U30_r, U30_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
        if flag==5: # on t0t2, b00101=5
            # reswap between t1 and t2
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            adj00010_r, adj00010_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00010_r, adj00010_i
            adj01010_r, adj01010_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01010_r, adj01010_i
            adj00101_r, adj00101_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj00101_r, adj00101_i
            adj01101_r, adj01101_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj01101_r, adj01101_i
            # swap between t1 and t2
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            adj10010_r, adj10010_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10010_r, adj10010_i
            adj11010_r, adj11010_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11010_r, adj11010_i
            adj10101_r, adj10101_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj10101_r, adj10101_i
            adj11101_r, adj11101_i, adj11011_r, adj11011_i = adj11011_r, adj11011_i, adj11101_r, adj11101_i
        elif flag==9: # on t0t3, b01001=9
            # reswap between t0 and t3
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            adj01000_r, adj01000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj01000_r, adj01000_i
            adj01100_r, adj01100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj01100_r, adj01100_i
            adj01001_r, adj01001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj01101_r, adj01101_i
            # swap between t1 and t3
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            adj11000_r, adj11000_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj11100_r, adj11100_i
            adj11001_r, adj11001_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj10111_r, adj10111_i = adj10111_r, adj10111_i, adj11101_r, adj11101_i
        elif flag==6: # on t1t2, b00110=6
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i
            adj00011_r, adj00011_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01011_r, adj01011_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap
            psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
            psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            adj10100_r, adj10100_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10100_r, adj10100_i
            adj11100_r, adj11100_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11100_r, adj11100_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11011_r, adj11011_i = adj11011_r, adj11011_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i
        elif flag==10: # on t1t3, b01010=10
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i
            adj00011_r, adj00011_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00111_r, adj00111_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj00111_r, adj00111_i
            # swap 
            psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            adj11000_r, adj11000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj11100_r, adj11100_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj10111_r, adj10111_i = adj10111_r, adj10111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i
        elif flag==12: # on t2t3, b01100=12
            # reswap (t3,t2,t1,t0)
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj01001_r, adj01001_i = adj01001_r, adj01001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj01101_r, adj01101_i = adj01101_r, adj01101_i, adj00111_r, adj00111_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap (t3,t2,t1,t0)
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10010_r, adj10010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10010_r, adj10010_i
            adj10011_r, adj10011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10011_r, adj10011_i
            adj10110_r, adj10110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj10110_r, adj10110_i
            adj10111_r, adj10111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj10111_r, adj10111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t1_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, -U00_i, U30_r, -U30_i,
            U11_r, -U11_i, U21_r, -U21_i, 
            U12_r, -U12_i, U22_r, -U22_i, 
            U03_r, -U03_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_pauli_rotation_on_t0t1_for_4q(
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            U00_r, U00_i, U03_r, U03_i,
            U11_r, U11_i, U12_r, U12_i, 
            U21_r, U21_i, U22_r, U22_i,
            U30_r, U30_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
        grad_theta_real = grad_theta_real0 + grad_theta_real1
        # re-swap
        if flag==5: # on t0t2, b101=5
            # reswap between t1 and t2
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            adj10010_r, adj10010_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10010_r, adj10010_i
            adj11010_r, adj11010_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11010_r, adj11010_i
            adj10101_r, adj10101_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj10101_r, adj10101_i
            adj11101_r, adj11101_i, adj11011_r, adj11011_i = adj11011_r, adj11011_i, adj11101_r, adj11101_i
        elif flag==9: # on t0t3, b1001=9
            # reswap between t0 and t3
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            adj11000_r, adj11000_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj11100_r, adj11100_i
            adj11001_r, adj11001_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj10111_r, adj10111_i = adj10111_r, adj10111_i, adj11101_r, adj11101_i
        elif flag==6: # on t1t2, b00110=6
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i
            adj10011_r, adj10011_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11011_r, adj11011_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==10: # on t1t3, b1010=10
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i
            adj10011_r, adj10011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10111_r, adj10111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj10111_r, adj10111_i
        elif flag==12: # on t2t3, b01100=12
            # reswap (t3,t2,t1,t0)
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10010_r, adj10010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10010_r, adj10010_i
            adj10011_r, adj10011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10011_r, adj10011_i
            adj10110_r, adj10110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj10110_r, adj10110_i
            adj10111_r, adj10111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj10111_r, adj10111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==17:# on t0t4, b10001=17
            # reswap
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
            adj10000_r, adj10000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj10000_r, adj10000_i
            adj10100_r, adj10100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj10100_r, adj10100_i
            adj11000_r, adj11000_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj11100_r, adj11100_i
            adj10001_r, adj10001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj01111_r, adj01111_i = adj01111_r, adj01111_i, adj11101_r, adj11101_i
        elif flag==18:
            # 0**01, 0**10, 1**00, | 0**11, 1**01, 1**10
            # 1**00, 0**01, 0**10, | 1**01, 1**10, 0**11
            # re-swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            psi00011_r, psi00011_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i
            adj00011_r, adj00011_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00111_r, adj00111_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01011_r, adj01011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj01111_r, adj01111_i
        elif flag==20:
            # re-swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi00111_r, psi00111_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01011_r, psi01011_i
            psi01110_r, psi01110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj00111_r, adj00111_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01010_r, adj01010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01011_r, adj01011_i
            adj01110_r, adj01110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==24:
            # re-swap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi00011_r, psi00011_i
            psi01010_r, psi01010_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01011_r, psi01011_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi00111_r, psi00111_i
            psi01110_r, psi01110_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj00011_r, adj00011_i
            adj01010_r, adj01010_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01011_r, adj01011_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00110_r, adj00110_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj00111_r, adj00111_i
            adj01110_r, adj01110_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
    else: # if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, \
        dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_rzz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(current_theta)
        if flag==5: # on t0t2, b00101=5
            # swap between t1 and t2
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            adj00010_r, adj00010_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00010_r, adj00010_i
            adj01010_r, adj01010_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01010_r, adj01010_i
            adj00101_r, adj00101_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj00101_r, adj00101_i
            adj01101_r, adj01101_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj01101_r, adj01101_i
        elif flag==9: # on t0t3, b01001=9
            # swap between t1 and t3
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            adj01000_r, adj01000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj01000_r, adj01000_i
            adj01100_r, adj01100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj01100_r, adj01100_i
            adj01001_r, adj01001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj01101_r, adj01101_i
        elif flag==6: # on t1t2, b00110=6
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i
            psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            adj00100_r, adj00100_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00100_r, adj00100_i
            adj01100_r, adj01100_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01100_r, adj01100_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i
        elif flag==10: # on t1t3, b01010=10
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            adj01000_r, adj01000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj01000_r, adj01000_i
            adj01100_r, adj01100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj01100_r, adj01100_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i
        elif flag==12: # on t2t3, b01100=12
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj01001_r, adj01001_i = adj01001_r, adj01001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj01101_r, adj01101_i = adj01101_r, adj01101_i, adj00111_r, adj00111_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
        elif flag==17:
            # 1**01 -> 0**11, 1**00 -> 0**10
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
            adj10000_r, adj10000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj10000_r, adj10000_i
            adj10100_r, adj10100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj10100_r, adj10100_i
            adj11000_r, adj11000_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj11100_r, adj11100_i
            adj10001_r, adj10001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj01111_r, adj01111_i = adj01111_r, adj01111_i, adj11101_r, adj11101_i
        elif flag==18:
            # 0**01, 0**10, 1**00, | 0**11, 1**01, 1**10
            # 1**00, 0**01, 0**10, | 1**01, 1**10, 0**11
            psi10000_r, psi10000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            adj10000_r, adj10000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i = adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj10000_r, adj10000_i
            adj10100_r, adj10100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj10100_r, adj10100_i
            adj11000_r, adj11000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj11100_r, adj11100_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj01111_r, adj01111_i = adj01111_r, adj01111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i
        elif flag==20:
            # 0*001, 0*100, | 0*010, 1*000, | 0*011, 1*100, | 0*110, 1*001, | 0*111, 1*101, | 1*011, 1*110
            # 0*100, 0*001, | 1*000, 0*010, | 1*100, 0*011, | 1*001, 0*110, | 1*101, 0*111, | 1*110, 1*011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi00111_r, psi00111_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01011_r, psi01011_i
            psi01110_r, psi01110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj00111_r, adj00111_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01010_r, adj01010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01011_r, adj01011_i
            adj01110_r, adj01110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==24:
            # 00*01, 01*00, | 00*10, 10*00, | 00*11, 11*00, | 01*10, 10*01, | 01*11, 11*01, | 10*11, 11*10
            # 01*00, 00*01, | 10*00, 00*10, | 11*00, 00*11, | 10*01, 01*10, | 11*01, 01*11, | 11*10, 10*11
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi00011_r, psi00011_i
            psi01010_r, psi01010_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01011_r, psi01011_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi00111_r, psi00111_i
            psi01110_r, psi01110_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj00011_r, adj00011_i
            adj01010_r, adj01010_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01011_r, adj01011_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00110_r, adj00110_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj00111_r, adj00111_i
            adj01110_r, adj01110_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t0t1_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, -U00_i, U11_r, -U11_i, U22_r, -U22_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, grad_theta_real0 = _backward_2q_diag_on_t0t1_for_4q(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
            dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
        
        if flag==5: # on t0t2, b00101=5
            # reswap between t1 and t2
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            adj00010_r, adj00010_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00010_r, adj00010_i
            adj01010_r, adj01010_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01010_r, adj01010_i
            adj00101_r, adj00101_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj00101_r, adj00101_i
            adj01101_r, adj01101_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj01101_r, adj01101_i
            # swap between t1 and t2
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            adj10010_r, adj10010_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10010_r, adj10010_i
            adj11010_r, adj11010_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11010_r, adj11010_i
            adj10101_r, adj10101_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj10101_r, adj10101_i
            adj11101_r, adj11101_i, adj11011_r, adj11011_i = adj11011_r, adj11011_i, adj11101_r, adj11101_i
        elif flag==9: # on t0t3, b01001=9
            # reswap between t0 and t3
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            adj01000_r, adj01000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj01000_r, adj01000_i
            adj01100_r, adj01100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj01100_r, adj01100_i
            adj01001_r, adj01001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj01001_r, adj01001_i
            adj01101_r, adj01101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj01101_r, adj01101_i
            # swap between t1 and t3
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            adj11000_r, adj11000_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj11100_r, adj11100_i
            adj11001_r, adj11001_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj10111_r, adj10111_i = adj10111_r, adj10111_i, adj11101_r, adj11101_i
        elif flag==6: # on t1t2, b00110=6
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            # reswap 
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i
            adj00011_r, adj00011_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i = adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00011_r, adj00011_i
            adj01011_r, adj01011_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap
            psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
            psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            adj10100_r, adj10100_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10100_r, adj10100_i
            adj11100_r, adj11100_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11100_r, adj11100_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11011_r, adj11011_i = adj11011_r, adj11011_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i
        elif flag==10: # on t1t3, b01010=10
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i
            adj00011_r, adj00011_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i = adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj00011_r, adj00011_i
            adj00111_r, adj00111_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i = adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj00111_r, adj00111_i
            # swap 
            psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            adj11000_r, adj11000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj11100_r, adj11100_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i
            adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj10111_r, adj10111_i = adj10111_r, adj10111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i
        elif flag==12: # on t2t3, b01100=12
            # reswap (t3,t2,t1,t0)
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj01001_r, adj01001_i = adj01001_r, adj01001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj01101_r, adj01101_i = adj01101_r, adj01101_i, adj00111_r, adj00111_i
            adj01011_r, adj01011_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj01011_r, adj01011_i
            # swap (t3,t2,t1,t0)
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10010_r, adj10010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10010_r, adj10010_i
            adj10011_r, adj10011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10011_r, adj10011_i
            adj10110_r, adj10110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj10110_r, adj10110_i
            adj10111_r, adj10111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj10111_r, adj10111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t1_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, -U00_i, U11_r, -U11_i, U22_r, -U22_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real1 = _backward_2q_diag_on_t0t1_for_4q(
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
            dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
        grad_theta_real = grad_theta_real0 + grad_theta_real1
        if flag==5: # on t0t2, b101=5
            # reswap between t1 and t2
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            adj10010_r, adj10010_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10010_r, adj10010_i
            adj11010_r, adj11010_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11010_r, adj11010_i
            adj10101_r, adj10101_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj10101_r, adj10101_i
            adj11101_r, adj11101_i, adj11011_r, adj11011_i = adj11011_r, adj11011_i, adj11101_r, adj11101_i
        elif flag==9: # on t0t3, b1001=9
            # reswap between t0 and t3
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            adj11000_r, adj11000_i, adj10010_r, adj10010_i = adj10010_r, adj10010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj11100_r, adj11100_i
            adj11001_r, adj11001_i, adj10011_r, adj10011_i = adj10011_r, adj10011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj10111_r, adj10111_i = adj10111_r, adj10111_i, adj11101_r, adj11101_i
        elif flag==6: # on t1t2, b00110=6
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            # reswap 
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i
            adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i
            adj10011_r, adj10011_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj11011_r, adj11011_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==10: # on t1t3, b1010=10
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            # reswap 
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i
            adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i
            adj10011_r, adj10011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj10111_r, adj10111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj10111_r, adj10111_i
        elif flag==12: # on t2t3, b01100=12
            # reswap (t3,t2,t1,t0)
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj10001_r, adj10001_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj10001_r, adj10001_i
            adj10010_r, adj10010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj10010_r, adj10010_i
            adj10011_r, adj10011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj10011_r, adj10011_i
            adj10110_r, adj10110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj10110_r, adj10110_i
            adj10111_r, adj10111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj10111_r, adj10111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==17:# on t0t4, b10001=17
            # reswap
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
            adj10000_r, adj10000_i, adj00010_r, adj00010_i = adj00010_r, adj00010_i, adj10000_r, adj10000_i
            adj10100_r, adj10100_i, adj00110_r, adj00110_i = adj00110_r, adj00110_i, adj10100_r, adj10100_i
            adj11000_r, adj11000_i, adj01010_r, adj01010_i = adj01010_r, adj01010_i, adj11000_r, adj11000_i
            adj11100_r, adj11100_i, adj01110_r, adj01110_i = adj01110_r, adj01110_i, adj11100_r, adj11100_i
            adj10001_r, adj10001_i, adj00011_r, adj00011_i = adj00011_r, adj00011_i, adj10001_r, adj10001_i
            adj10101_r, adj10101_i, adj00111_r, adj00111_i = adj00111_r, adj00111_i, adj10101_r, adj10101_i
            adj11001_r, adj11001_i, adj01011_r, adj01011_i = adj01011_r, adj01011_i, adj11001_r, adj11001_i
            adj11101_r, adj11101_i, adj01111_r, adj01111_i = adj01111_r, adj01111_i, adj11101_r, adj11101_i
        elif flag==18:
            # 0**01, 0**10, 1**00, | 0**11, 1**01, 1**10
            # 1**00, 0**01, 0**10, | 1**01, 1**10, 0**11
            # re-swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            psi00011_r, psi00011_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi01111_r, psi01111_i
            adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i
            adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i
            adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i
            adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i
            adj00011_r, adj00011_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i = adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj00011_r, adj00011_i
            adj00111_r, adj00111_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i = adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj00111_r, adj00111_i
            adj01011_r, adj01011_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i = adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj01011_r, adj01011_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i = adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj01111_r, adj01111_i
        elif flag==20:
            # re-swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi00111_r, psi00111_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01011_r, psi01011_i
            psi01110_r, psi01110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            adj00001_r, adj00001_i, adj00100_r, adj00100_i = adj00100_r, adj00100_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00011_r, adj00011_i
            adj00110_r, adj00110_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj00111_r, adj00111_i
            adj10011_r, adj10011_i, adj10110_r, adj10110_i = adj10110_r, adj10110_i, adj10011_r, adj10011_i
            adj01001_r, adj01001_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj01001_r, adj01001_i
            adj01010_r, adj01010_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj01011_r, adj01011_i
            adj01110_r, adj01110_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj11011_r, adj11011_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj11011_r, adj11011_i
        elif flag==24:
            # re-swap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi00011_r, psi00011_i
            psi01010_r, psi01010_i, psi10001_r, psi10001_i = psi10001_r, psi10001_i, psi01010_r, psi01010_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi01011_r, psi01011_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi00111_r, psi00111_i
            psi01110_r, psi01110_i, psi10101_r, psi10101_i = psi10101_r, psi10101_i, psi01110_r, psi01110_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi01111_r, psi01111_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
            adj00001_r, adj00001_i, adj01000_r, adj01000_i = adj01000_r, adj01000_i, adj00001_r, adj00001_i
            adj00010_r, adj00010_i, adj10000_r, adj10000_i = adj10000_r, adj10000_i, adj00010_r, adj00010_i
            adj00011_r, adj00011_i, adj11000_r, adj11000_i = adj11000_r, adj11000_i, adj00011_r, adj00011_i
            adj01010_r, adj01010_i, adj10001_r, adj10001_i = adj10001_r, adj10001_i, adj01010_r, adj01010_i
            adj01011_r, adj01011_i, adj11001_r, adj11001_i = adj11001_r, adj11001_i, adj01011_r, adj01011_i
            adj10011_r, adj10011_i, adj11010_r, adj11010_i = adj11010_r, adj11010_i, adj10011_r, adj10011_i
            adj00101_r, adj00101_i, adj01100_r, adj01100_i = adj01100_r, adj01100_i, adj00101_r, adj00101_i
            adj00110_r, adj00110_i, adj10100_r, adj10100_i = adj10100_r, adj10100_i, adj00110_r, adj00110_i
            adj00111_r, adj00111_i, adj11100_r, adj11100_i = adj11100_r, adj11100_i, adj00111_r, adj00111_i
            adj01110_r, adj01110_i, adj10101_r, adj10101_i = adj10101_r, adj10101_i, adj01110_r, adj01110_i
            adj01111_r, adj01111_i, adj11101_r, adj11101_i = adj11101_r, adj11101_i, adj01111_r, adj01111_i
            adj10111_r, adj10111_i, adj11110_r, adj11110_i = adj11110_r, adj11110_i, adj10111_r, adj10111_i

    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, \
           adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
           adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
           adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
           adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
           adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
           adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
           adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
           adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real


################
# main kernels #
################

@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_5q_backward_kernel(
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    out_adj_state_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    raw_gate_id_ptr, 
    t0, t1, t2, t3, t4, 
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
    idx00000_in_batch = _insert_zeros_5q(in_batch_idx, t0, t1, t2, t3, t4)
    state_vec_dim = 1 << n_qubits
    idx00000 = batch_idx * state_vec_dim + idx00000_in_batch; idx00001 = idx00000 | (1 << t0)
    idx00010 = idx00000 | (1 << t1); idx00011 = idx00001 | (1 << t1)
    idx00100 = idx00000 | (1 << t2); idx00101 = idx00100 | (1 << t0)
    idx00110 = idx00100 | (1 << t1); idx00111 = idx00101 | (1 << t1)
    idx01000 = idx00000 | (1 << t3); idx01001 = idx01000 | (1 << t0)
    idx01010 = idx01000 | (1 << t1); idx01011 = idx01001 | (1 << t1)
    idx01100 = idx01000 | (1 << t2); idx01101 = idx01100 | (1 << t0)
    idx01110 = idx01100 | (1 << t1); idx01111 = idx01101 | (1 << t1)

    idx10000 = idx00000 | (1 << t4); idx10001 = idx10000 | (1 << t0)
    idx10010 = idx10000 | (1 << t1); idx10011 = idx10001 | (1 << t1)
    idx10100 = idx10000 | (1 << t2); idx10101 = idx10100 | (1 << t0)
    idx10110 = idx10100 | (1 << t1); idx10111 = idx10101 | (1 << t1)
    idx11000 = idx10000 | (1 << t3); idx11001 = idx11000 | (1 << t0)
    idx11010 = idx11000 | (1 << t1); idx11011 = idx11001 | (1 << t1)
    idx11100 = idx11000 | (1 << t2); idx11101 = idx11100 | (1 << t0)
    idx11110 = idx11100 | (1 << t1); idx11111 = idx11101 | (1 << t1)

    psi00000_ptr = final_state_vec_ptr + 2 * idx00000; psi00001_ptr = final_state_vec_ptr + 2 * idx00001
    psi00010_ptr = final_state_vec_ptr + 2 * idx00010; psi00011_ptr = final_state_vec_ptr + 2 * idx00011
    psi00100_ptr = final_state_vec_ptr + 2 * idx00100; psi00101_ptr = final_state_vec_ptr + 2 * idx00101
    psi00110_ptr = final_state_vec_ptr + 2 * idx00110; psi00111_ptr = final_state_vec_ptr + 2 * idx00111
    psi01000_ptr = final_state_vec_ptr + 2 * idx01000; psi01001_ptr = final_state_vec_ptr + 2 * idx01001
    psi01010_ptr = final_state_vec_ptr + 2 * idx01010; psi01011_ptr = final_state_vec_ptr + 2 * idx01011
    psi01100_ptr = final_state_vec_ptr + 2 * idx01100; psi01101_ptr = final_state_vec_ptr + 2 * idx01101
    psi01110_ptr = final_state_vec_ptr + 2 * idx01110; psi01111_ptr = final_state_vec_ptr + 2 * idx01111

    psi10000_ptr = final_state_vec_ptr + 2 * idx10000; psi10001_ptr = final_state_vec_ptr + 2 * idx10001
    psi10010_ptr = final_state_vec_ptr + 2 * idx10010; psi10011_ptr = final_state_vec_ptr + 2 * idx10011
    psi10100_ptr = final_state_vec_ptr + 2 * idx10100; psi10101_ptr = final_state_vec_ptr + 2 * idx10101
    psi10110_ptr = final_state_vec_ptr + 2 * idx10110; psi10111_ptr = final_state_vec_ptr + 2 * idx10111
    psi11000_ptr = final_state_vec_ptr + 2 * idx11000; psi11001_ptr = final_state_vec_ptr + 2 * idx11001
    psi11010_ptr = final_state_vec_ptr + 2 * idx11010; psi11011_ptr = final_state_vec_ptr + 2 * idx11011
    psi11100_ptr = final_state_vec_ptr + 2 * idx11100; psi11101_ptr = final_state_vec_ptr + 2 * idx11101
    psi11110_ptr = final_state_vec_ptr + 2 * idx11110; psi11111_ptr = final_state_vec_ptr + 2 * idx11111

    psi00000_r, psi00000_i = tl.load(psi00000_ptr, mask=mask, other=0.0), tl.load(psi00000_ptr+1, mask=mask, other=0.0)
    psi00001_r, psi00001_i = tl.load(psi00001_ptr, mask=mask, other=0.0), tl.load(psi00001_ptr+1, mask=mask, other=0.0)
    psi00010_r, psi00010_i = tl.load(psi00010_ptr, mask=mask, other=0.0), tl.load(psi00010_ptr+1, mask=mask, other=0.0)
    psi00011_r, psi00011_i = tl.load(psi00011_ptr, mask=mask, other=0.0), tl.load(psi00011_ptr+1, mask=mask, other=0.0)
    psi00100_r, psi00100_i = tl.load(psi00100_ptr, mask=mask, other=0.0), tl.load(psi00100_ptr+1, mask=mask, other=0.0)
    psi00101_r, psi00101_i = tl.load(psi00101_ptr, mask=mask, other=0.0), tl.load(psi00101_ptr+1, mask=mask, other=0.0)
    psi00110_r, psi00110_i = tl.load(psi00110_ptr, mask=mask, other=0.0), tl.load(psi00110_ptr+1, mask=mask, other=0.0)
    psi00111_r, psi00111_i = tl.load(psi00111_ptr, mask=mask, other=0.0), tl.load(psi00111_ptr+1, mask=mask, other=0.0)
    psi01000_r, psi01000_i = tl.load(psi01000_ptr, mask=mask, other=0.0), tl.load(psi01000_ptr+1, mask=mask, other=0.0)
    psi01001_r, psi01001_i = tl.load(psi01001_ptr, mask=mask, other=0.0), tl.load(psi01001_ptr+1, mask=mask, other=0.0)
    psi01010_r, psi01010_i = tl.load(psi01010_ptr, mask=mask, other=0.0), tl.load(psi01010_ptr+1, mask=mask, other=0.0)
    psi01011_r, psi01011_i = tl.load(psi01011_ptr, mask=mask, other=0.0), tl.load(psi01011_ptr+1, mask=mask, other=0.0)
    psi01100_r, psi01100_i = tl.load(psi01100_ptr, mask=mask, other=0.0), tl.load(psi01100_ptr+1, mask=mask, other=0.0)
    psi01101_r, psi01101_i = tl.load(psi01101_ptr, mask=mask, other=0.0), tl.load(psi01101_ptr+1, mask=mask, other=0.0)
    psi01110_r, psi01110_i = tl.load(psi01110_ptr, mask=mask, other=0.0), tl.load(psi01110_ptr+1, mask=mask, other=0.0)
    psi01111_r, psi01111_i = tl.load(psi01111_ptr, mask=mask, other=0.0), tl.load(psi01111_ptr+1, mask=mask, other=0.0)

    psi10000_r, psi10000_i = tl.load(psi10000_ptr, mask=mask, other=0.0), tl.load(psi10000_ptr+1, mask=mask, other=0.0)
    psi10001_r, psi10001_i = tl.load(psi10001_ptr, mask=mask, other=0.0), tl.load(psi10001_ptr+1, mask=mask, other=0.0)
    psi10010_r, psi10010_i = tl.load(psi10010_ptr, mask=mask, other=0.0), tl.load(psi10010_ptr+1, mask=mask, other=0.0)
    psi10011_r, psi10011_i = tl.load(psi10011_ptr, mask=mask, other=0.0), tl.load(psi10011_ptr+1, mask=mask, other=0.0)
    psi10100_r, psi10100_i = tl.load(psi10100_ptr, mask=mask, other=0.0), tl.load(psi10100_ptr+1, mask=mask, other=0.0)
    psi10101_r, psi10101_i = tl.load(psi10101_ptr, mask=mask, other=0.0), tl.load(psi10101_ptr+1, mask=mask, other=0.0)
    psi10110_r, psi10110_i = tl.load(psi10110_ptr, mask=mask, other=0.0), tl.load(psi10110_ptr+1, mask=mask, other=0.0)
    psi10111_r, psi10111_i = tl.load(psi10111_ptr, mask=mask, other=0.0), tl.load(psi10111_ptr+1, mask=mask, other=0.0)
    psi11000_r, psi11000_i = tl.load(psi11000_ptr, mask=mask, other=0.0), tl.load(psi11000_ptr+1, mask=mask, other=0.0)
    psi11001_r, psi11001_i = tl.load(psi11001_ptr, mask=mask, other=0.0), tl.load(psi11001_ptr+1, mask=mask, other=0.0)
    psi11010_r, psi11010_i = tl.load(psi11010_ptr, mask=mask, other=0.0), tl.load(psi11010_ptr+1, mask=mask, other=0.0)
    psi11011_r, psi11011_i = tl.load(psi11011_ptr, mask=mask, other=0.0), tl.load(psi11011_ptr+1, mask=mask, other=0.0)
    psi11100_r, psi11100_i = tl.load(psi11100_ptr, mask=mask, other=0.0), tl.load(psi11100_ptr+1, mask=mask, other=0.0)
    psi11101_r, psi11101_i = tl.load(psi11101_ptr, mask=mask, other=0.0), tl.load(psi11101_ptr+1, mask=mask, other=0.0)
    psi11110_r, psi11110_i = tl.load(psi11110_ptr, mask=mask, other=0.0), tl.load(psi11110_ptr+1, mask=mask, other=0.0)
    psi11111_r, psi11111_i = tl.load(psi11111_ptr, mask=mask, other=0.0), tl.load(psi11111_ptr+1, mask=mask, other=0.0)

    final_adj_state00000_ptr = final_adj_state_ptr + 2* idx00000; final_adj_state00001_ptr = final_adj_state_ptr + 2* idx00001
    final_adj_state00010_ptr = final_adj_state_ptr + 2* idx00010; final_adj_state00011_ptr = final_adj_state_ptr + 2* idx00011
    final_adj_state00100_ptr = final_adj_state_ptr + 2* idx00100; final_adj_state00101_ptr = final_adj_state_ptr + 2* idx00101
    final_adj_state00110_ptr = final_adj_state_ptr + 2* idx00110; final_adj_state00111_ptr = final_adj_state_ptr + 2* idx00111
    final_adj_state01000_ptr = final_adj_state_ptr + 2* idx01000; final_adj_state01001_ptr = final_adj_state_ptr + 2* idx01001
    final_adj_state01010_ptr = final_adj_state_ptr + 2* idx01010; final_adj_state01011_ptr = final_adj_state_ptr + 2* idx01011
    final_adj_state01100_ptr = final_adj_state_ptr + 2* idx01100; final_adj_state01101_ptr = final_adj_state_ptr + 2* idx01101
    final_adj_state01110_ptr = final_adj_state_ptr + 2* idx01110; final_adj_state01111_ptr = final_adj_state_ptr + 2* idx01111

    final_adj_state10000_ptr = final_adj_state_ptr + 2* idx10000; final_adj_state10001_ptr = final_adj_state_ptr + 2* idx10001
    final_adj_state10010_ptr = final_adj_state_ptr + 2* idx10010; final_adj_state10011_ptr = final_adj_state_ptr + 2* idx10011
    final_adj_state10100_ptr = final_adj_state_ptr + 2* idx10100; final_adj_state10101_ptr = final_adj_state_ptr + 2* idx10101
    final_adj_state10110_ptr = final_adj_state_ptr + 2* idx10110; final_adj_state10111_ptr = final_adj_state_ptr + 2* idx10111
    final_adj_state11000_ptr = final_adj_state_ptr + 2* idx11000; final_adj_state11001_ptr = final_adj_state_ptr + 2* idx11001
    final_adj_state11010_ptr = final_adj_state_ptr + 2* idx11010; final_adj_state11011_ptr = final_adj_state_ptr + 2* idx11011
    final_adj_state11100_ptr = final_adj_state_ptr + 2* idx11100; final_adj_state11101_ptr = final_adj_state_ptr + 2* idx11101
    final_adj_state11110_ptr = final_adj_state_ptr + 2* idx11110; final_adj_state11111_ptr = final_adj_state_ptr + 2* idx11111

    adj00000_r, adj00000_i = tl.load(final_adj_state00000_ptr, mask=mask, other=0.0), tl.load(final_adj_state00000_ptr + 1, mask=mask, other=0.0)
    adj00001_r, adj00001_i = tl.load(final_adj_state00001_ptr, mask=mask, other=0.0), tl.load(final_adj_state00001_ptr + 1, mask=mask, other=0.0)
    adj00010_r, adj00010_i = tl.load(final_adj_state00010_ptr, mask=mask, other=0.0), tl.load(final_adj_state00010_ptr + 1, mask=mask, other=0.0)
    adj00011_r, adj00011_i = tl.load(final_adj_state00011_ptr, mask=mask, other=0.0), tl.load(final_adj_state00011_ptr + 1, mask=mask, other=0.0)
    adj00100_r, adj00100_i = tl.load(final_adj_state00100_ptr, mask=mask, other=0.0), tl.load(final_adj_state00100_ptr + 1, mask=mask, other=0.0)
    adj00101_r, adj00101_i = tl.load(final_adj_state00101_ptr, mask=mask, other=0.0), tl.load(final_adj_state00101_ptr + 1, mask=mask, other=0.0)
    adj00110_r, adj00110_i = tl.load(final_adj_state00110_ptr, mask=mask, other=0.0), tl.load(final_adj_state00110_ptr + 1, mask=mask, other=0.0)
    adj00111_r, adj00111_i = tl.load(final_adj_state00111_ptr, mask=mask, other=0.0), tl.load(final_adj_state00111_ptr + 1, mask=mask, other=0.0)
    adj01000_r, adj01000_i = tl.load(final_adj_state01000_ptr, mask=mask, other=0.0), tl.load(final_adj_state01000_ptr + 1, mask=mask, other=0.0)
    adj01001_r, adj01001_i = tl.load(final_adj_state01001_ptr, mask=mask, other=0.0), tl.load(final_adj_state01001_ptr + 1, mask=mask, other=0.0)
    adj01010_r, adj01010_i = tl.load(final_adj_state01010_ptr, mask=mask, other=0.0), tl.load(final_adj_state01010_ptr + 1, mask=mask, other=0.0)
    adj01011_r, adj01011_i = tl.load(final_adj_state01011_ptr, mask=mask, other=0.0), tl.load(final_adj_state01011_ptr + 1, mask=mask, other=0.0)
    adj01100_r, adj01100_i = tl.load(final_adj_state01100_ptr, mask=mask, other=0.0), tl.load(final_adj_state01100_ptr + 1, mask=mask, other=0.0)
    adj01101_r, adj01101_i = tl.load(final_adj_state01101_ptr, mask=mask, other=0.0), tl.load(final_adj_state01101_ptr + 1, mask=mask, other=0.0)
    adj01110_r, adj01110_i = tl.load(final_adj_state01110_ptr, mask=mask, other=0.0), tl.load(final_adj_state01110_ptr + 1, mask=mask, other=0.0)
    adj01111_r, adj01111_i = tl.load(final_adj_state01111_ptr, mask=mask, other=0.0), tl.load(final_adj_state01111_ptr + 1, mask=mask, other=0.0)

    adj10000_r, adj10000_i = tl.load(final_adj_state10000_ptr, mask=mask, other=0.0), tl.load(final_adj_state10000_ptr + 1, mask=mask, other=0.0)
    adj10001_r, adj10001_i = tl.load(final_adj_state10001_ptr, mask=mask, other=0.0), tl.load(final_adj_state10001_ptr + 1, mask=mask, other=0.0)
    adj10010_r, adj10010_i = tl.load(final_adj_state10010_ptr, mask=mask, other=0.0), tl.load(final_adj_state10010_ptr + 1, mask=mask, other=0.0)
    adj10011_r, adj10011_i = tl.load(final_adj_state10011_ptr, mask=mask, other=0.0), tl.load(final_adj_state10011_ptr + 1, mask=mask, other=0.0)
    adj10100_r, adj10100_i = tl.load(final_adj_state10100_ptr, mask=mask, other=0.0), tl.load(final_adj_state10100_ptr + 1, mask=mask, other=0.0)
    adj10101_r, adj10101_i = tl.load(final_adj_state10101_ptr, mask=mask, other=0.0), tl.load(final_adj_state10101_ptr + 1, mask=mask, other=0.0)
    adj10110_r, adj10110_i = tl.load(final_adj_state10110_ptr, mask=mask, other=0.0), tl.load(final_adj_state10110_ptr + 1, mask=mask, other=0.0)
    adj10111_r, adj10111_i = tl.load(final_adj_state10111_ptr, mask=mask, other=0.0), tl.load(final_adj_state10111_ptr + 1, mask=mask, other=0.0)
    adj11000_r, adj11000_i = tl.load(final_adj_state11000_ptr, mask=mask, other=0.0), tl.load(final_adj_state11000_ptr + 1, mask=mask, other=0.0)
    adj11001_r, adj11001_i = tl.load(final_adj_state11001_ptr, mask=mask, other=0.0), tl.load(final_adj_state11001_ptr + 1, mask=mask, other=0.0)
    adj11010_r, adj11010_i = tl.load(final_adj_state11010_ptr, mask=mask, other=0.0), tl.load(final_adj_state11010_ptr + 1, mask=mask, other=0.0)
    adj11011_r, adj11011_i = tl.load(final_adj_state11011_ptr, mask=mask, other=0.0), tl.load(final_adj_state11011_ptr + 1, mask=mask, other=0.0)
    adj11100_r, adj11100_i = tl.load(final_adj_state11100_ptr, mask=mask, other=0.0), tl.load(final_adj_state11100_ptr + 1, mask=mask, other=0.0)
    adj11101_r, adj11101_i = tl.load(final_adj_state11101_ptr, mask=mask, other=0.0), tl.load(final_adj_state11101_ptr + 1, mask=mask, other=0.0)
    adj11110_r, adj11110_i = tl.load(final_adj_state11110_ptr, mask=mask, other=0.0), tl.load(final_adj_state11110_ptr + 1, mask=mask, other=0.0)
    adj11111_r, adj11111_i = tl.load(final_adj_state11111_ptr, mask=mask, other=0.0), tl.load(final_adj_state11111_ptr + 1, mask=mask, other=0.0)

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
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, \
        adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i, \
        adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i, \
        adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i, \
        adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i, \
        adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i, \
        adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i, \
        adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i, \
        adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i, grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_5q_backward_device_faster_compile( #_n_1q2q_pauli_rotation_sequence_on_5q_backward_device(
            adj00000_r, adj00000_i, adj00001_r, adj00001_i, adj00010_r, adj00010_i, adj00011_r, adj00011_i,
            adj00100_r, adj00100_i, adj00101_r, adj00101_i, adj00110_r, adj00110_i, adj00111_r, adj00111_i,
            adj01000_r, adj01000_i, adj01001_r, adj01001_i, adj01010_r, adj01010_i, adj01011_r, adj01011_i,
            adj01100_r, adj01100_i, adj01101_r, adj01101_i, adj01110_r, adj01110_i, adj01111_r, adj01111_i,
            adj10000_r, adj10000_i, adj10001_r, adj10001_i, adj10010_r, adj10010_i, adj10011_r, adj10011_i,
            adj10100_r, adj10100_i, adj10101_r, adj10101_i, adj10110_r, adj10110_i, adj10111_r, adj10111_i,
            adj11000_r, adj11000_i, adj11001_r, adj11001_i, adj11010_r, adj11010_i, adj11011_r, adj11011_i,
            adj11100_r, adj11100_i, adj11101_r, adj11101_i, adj11110_r, adj11110_i, adj11111_r, adj11111_i,
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i,
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i,
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i,
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i,
            current_theta, current_gate_id, local_target1_id, local_target2_id
        )
        # current_grad_params_theta_ptr = grad_params_theta_ptr + theta_offset + is_batched_int * batch_idx
        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
        
    out00000_ptr = out_adj_state_ptr + 2 * idx00000; out00001_ptr = out_adj_state_ptr + 2 * idx00001
    out00010_ptr = out_adj_state_ptr + 2 * idx00010; out00011_ptr = out_adj_state_ptr + 2 * idx00011
    out00100_ptr = out_adj_state_ptr + 2 * idx00100; out00101_ptr = out_adj_state_ptr + 2 * idx00101
    out00110_ptr = out_adj_state_ptr + 2 * idx00110; out00111_ptr = out_adj_state_ptr + 2 * idx00111
    out01000_ptr = out_adj_state_ptr + 2 * idx01000; out01001_ptr = out_adj_state_ptr + 2 * idx01001
    out01010_ptr = out_adj_state_ptr + 2 * idx01010; out01011_ptr = out_adj_state_ptr + 2 * idx01011
    out01100_ptr = out_adj_state_ptr + 2 * idx01100; out01101_ptr = out_adj_state_ptr + 2 * idx01101
    out01110_ptr = out_adj_state_ptr + 2 * idx01110; out01111_ptr = out_adj_state_ptr + 2 * idx01111

    out10000_ptr = out_adj_state_ptr + 2 * idx10000; out10001_ptr = out_adj_state_ptr + 2 * idx10001
    out10010_ptr = out_adj_state_ptr + 2 * idx10010; out10011_ptr = out_adj_state_ptr + 2 * idx10011
    out10100_ptr = out_adj_state_ptr + 2 * idx10100; out10101_ptr = out_adj_state_ptr + 2 * idx10101
    out10110_ptr = out_adj_state_ptr + 2 * idx10110; out10111_ptr = out_adj_state_ptr + 2 * idx10111
    out11000_ptr = out_adj_state_ptr + 2 * idx11000; out11001_ptr = out_adj_state_ptr + 2 * idx11001
    out11010_ptr = out_adj_state_ptr + 2 * idx11010; out11011_ptr = out_adj_state_ptr + 2 * idx11011
    out11100_ptr = out_adj_state_ptr + 2 * idx11100; out11101_ptr = out_adj_state_ptr + 2 * idx11101
    out11110_ptr = out_adj_state_ptr + 2 * idx11110; out11111_ptr = out_adj_state_ptr + 2 * idx11111

    tl.store(out00000_ptr, adj00000_r, mask=mask); tl.store(out00000_ptr + 1, adj00000_i, mask=mask)
    tl.store(out00001_ptr, adj00001_r, mask=mask); tl.store(out00001_ptr + 1, adj00001_i, mask=mask)
    tl.store(out00010_ptr, adj00010_r, mask=mask); tl.store(out00010_ptr + 1, adj00010_i, mask=mask)
    tl.store(out00011_ptr, adj00011_r, mask=mask); tl.store(out00011_ptr + 1, adj00011_i, mask=mask)
    tl.store(out00100_ptr, adj00100_r, mask=mask); tl.store(out00100_ptr + 1, adj00100_i, mask=mask)
    tl.store(out00101_ptr, adj00101_r, mask=mask); tl.store(out00101_ptr + 1, adj00101_i, mask=mask)
    tl.store(out00110_ptr, adj00110_r, mask=mask); tl.store(out00110_ptr + 1, adj00110_i, mask=mask)
    tl.store(out00111_ptr, adj00111_r, mask=mask); tl.store(out00111_ptr + 1, adj00111_i, mask=mask)
    tl.store(out01000_ptr, adj01000_r, mask=mask); tl.store(out01000_ptr + 1, adj01000_i, mask=mask)
    tl.store(out01001_ptr, adj01001_r, mask=mask); tl.store(out01001_ptr + 1, adj01001_i, mask=mask)
    tl.store(out01010_ptr, adj01010_r, mask=mask); tl.store(out01010_ptr + 1, adj01010_i, mask=mask)
    tl.store(out01011_ptr, adj01011_r, mask=mask); tl.store(out01011_ptr + 1, adj01011_i, mask=mask)
    tl.store(out01100_ptr, adj01100_r, mask=mask); tl.store(out01100_ptr + 1, adj01100_i, mask=mask)
    tl.store(out01101_ptr, adj01101_r, mask=mask); tl.store(out01101_ptr + 1, adj01101_i, mask=mask)
    tl.store(out01110_ptr, adj01110_r, mask=mask); tl.store(out01110_ptr + 1, adj01110_i, mask=mask)
    tl.store(out01111_ptr, adj01111_r, mask=mask); tl.store(out01111_ptr + 1, adj01111_i, mask=mask)

    tl.store(out10000_ptr, adj10000_r, mask=mask); tl.store(out10000_ptr + 1, adj10000_i, mask=mask)
    tl.store(out10001_ptr, adj10001_r, mask=mask); tl.store(out10001_ptr + 1, adj10001_i, mask=mask)
    tl.store(out10010_ptr, adj10010_r, mask=mask); tl.store(out10010_ptr + 1, adj10010_i, mask=mask)
    tl.store(out10011_ptr, adj10011_r, mask=mask); tl.store(out10011_ptr + 1, adj10011_i, mask=mask)
    tl.store(out10100_ptr, adj10100_r, mask=mask); tl.store(out10100_ptr + 1, adj10100_i, mask=mask)
    tl.store(out10101_ptr, adj10101_r, mask=mask); tl.store(out10101_ptr + 1, adj10101_i, mask=mask)
    tl.store(out10110_ptr, adj10110_r, mask=mask); tl.store(out10110_ptr + 1, adj10110_i, mask=mask)
    tl.store(out10111_ptr, adj10111_r, mask=mask); tl.store(out10111_ptr + 1, adj10111_i, mask=mask)
    tl.store(out11000_ptr, adj11000_r, mask=mask); tl.store(out11000_ptr + 1, adj11000_i, mask=mask)
    tl.store(out11001_ptr, adj11001_r, mask=mask); tl.store(out11001_ptr + 1, adj11001_i, mask=mask)
    tl.store(out11010_ptr, adj11010_r, mask=mask); tl.store(out11010_ptr + 1, adj11010_i, mask=mask)
    tl.store(out11011_ptr, adj11011_r, mask=mask); tl.store(out11011_ptr + 1, adj11011_i, mask=mask)
    tl.store(out11100_ptr, adj11100_r, mask=mask); tl.store(out11100_ptr + 1, adj11100_i, mask=mask)
    tl.store(out11101_ptr, adj11101_r, mask=mask); tl.store(out11101_ptr + 1, adj11101_i, mask=mask)
    tl.store(out11110_ptr, adj11110_r, mask=mask); tl.store(out11110_ptr + 1, adj11110_i, mask=mask)
    tl.store(out11111_ptr, adj11111_r, mask=mask); tl.store(out11111_ptr + 1, adj11111_i, mask=mask)


def get_n_1q2q_pauli_rotation_gate_sequence_on_5q_backward(
        final_state_vec: torch.Tensor, 
        final_adj_state: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        t0: int, t1: int, t2: int, t3: int, t4: int # t0 < t1 < t2 < t3 < t4
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_adj_state = torch.empty_like(final_adj_state)
    transforms_per_batch = 1<<(n_qubits-5)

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
        
    # block_size, warp_size = 256, 16 # Number of registers used in Backward: 128, Spill loads: 400
    # block_size, warp_size = 256, 8 # Number of registers used in Backward: 255, Spill loads: 44
    # block_size, warp_size = 128, 16 # Number of registers used in Backward: 128, Spill loads: 400
    # block_size, warp_size = 128, 8 # Number of registers used in Backward: 255, Spill loads: 46
    block_size, warp_size = 64, 8 # Number of registers used in Backward: 255, Spill loads: 46

    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _n_1q2q_pauli_rotation_sequence_on_5q_backward_kernel[grid](
        final_state_vec_fp, # input, state_vec
        final_adj_state_fp, # input, adjoint state
        output_adj_state_fp, # output, adjoint state
        output_grad_params_theta_fp, # output, params
        theta_tensor, 
        gate_id_tensor, 
        t0, t1, t2, t3, t4, 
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
    # from triton.tools.disasm import get_sass
    # sass_code = get_sass(triton_kernel.asm['cubin'])
    # with open(f'triton_SASS_{n_gates}gates_backward.sass', 'w') as f:
    #     f.write(sass_code)

    return output_adj_state, output_grad_params_theta
