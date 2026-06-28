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
from triton_qml.fusion_gate_3q_triton_kernel import (
    _insert_zeros_3q, 
    _apply_1q_gate_on_t0_for_3q, _apply_1q_gate_on_t1_for_3q, _apply_1q_gate_on_t2_for_3q, 
    _apply_1q_diag_gate_on_t0_for_3q, _apply_1q_diag_gate_on_t1_for_3q, _apply_1q_diag_gate_on_t2_for_3q, 
    _apply_2q_pauli_rotation_on_t0t1_for_3q, _apply_2q_pauli_rotation_on_t1t2_for_3q, _apply_2q_pauli_rotation_on_t0t2_for_3q, 
    _apply_2q_diag_on_t0t1_for_3q, _apply_2q_diag_on_t1t2_for_3q, _apply_2q_diag_on_t0t2_for_3q
)
from triton_qml.fusion_gate_2q_triton_backward_kernel import (
    _backward_1q_on_t0, _backward_1q_diag_on_t0, _backward_1q_on_t1, _backward_1q_diag_on_t1, 
    _backward_controlled_1q_on_c1t0_for_2q, _backward_controlled_1q_diag_on_c1t0_for_2q, 
    _backward_controlled_1q_on_c0t1_for_2q, _backward_controlled_1q_diag_on_c0t1_for_2q
)
from triton_qml.utils_autograd import get_block_and_warp_size

########################
# GPU device functions #
########################
@triton.jit
def _backward_1q_on_t0_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi000_r, psi000_i, psi001_r, psi001_i, \
    psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, \
    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t0_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U10_r, -U10_i,
        U01_r, -U01_i, U11_r, -U11_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t1_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t1_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U10_r, -U10_i,
        U01_r, -U01_i, U11_r, -U11_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_1q_on_t2_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t2_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U10_r, -U10_i,
        U01_r, -U01_i, U11_r, -U11_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t0_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_diag_gate_on_t0_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i, 
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_diag_gate_on_t0_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U11_r, -U11_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real


@triton.jit
def _backward_1q_diag_on_t1_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_diag_gate_on_t1_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i, 
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_diag_gate_on_t1_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U11_r, -U11_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t2_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_diag_gate_on_t2_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i, 
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_diag_gate_on_t2_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U11_r, -U11_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t1_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_pauli_rotation_on_t0t1_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_2q_pauli_rotation_on_t0t1_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t1t2_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_pauli_rotation_on_t1t2_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_2q_pauli_rotation_on_t1t2_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_2q_pauli_rotation_on_t0t2_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_pauli_rotation_on_t0t2_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_2q_pauli_rotation_on_t0t2_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real


@triton.jit
def _backward_2q_diag_on_t0t1_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_on_t0t1_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_2q_diag_on_t0t1_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t1t2_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_on_t1t2_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_2q_diag_on_t1t2_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _backward_2q_diag_on_t0t2_for_3q(
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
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
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_on_t0t2_for_3q(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i,
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(adj000_r, -adj000_i, psi000_r, psi000_i) \
                    + _multiply_complex_numbers_real(adj001_r, -adj001_i, psi001_r, psi001_i) \
                    + _multiply_complex_numbers_real(adj010_r, -adj010_i, psi010_r, psi010_i) \
                    + _multiply_complex_numbers_real(adj011_r, -adj011_i, psi011_r, psi011_i) \
                    + _multiply_complex_numbers_real(adj100_r, -adj100_i, psi100_r, psi100_i) \
                    + _multiply_complex_numbers_real(adj101_r, -adj101_i, psi101_r, psi101_i) \
                    + _multiply_complex_numbers_real(adj110_r, -adj110_i, psi110_r, psi110_i) \
                    + _multiply_complex_numbers_real(adj111_r, -adj111_i, psi111_r, psi111_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_2q_diag_on_t0t2_for_3q(
        adj000_r, adj000_i, adj001_r, adj001_i,
        adj010_r, adj010_i, adj011_r, adj011_i,
        adj100_r, adj100_i, adj101_r, adj101_i,
        adj110_r, adj110_i, adj111_r, adj111_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_3q_backward_device(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
    adj000_r, adj000_i, adj001_r, adj001_i,
    adj010_r, adj010_i, adj011_r, adj011_i,
    adj100_r, adj100_i, adj101_r, adj101_i,
    adj110_r, adj110_i, adj111_r, adj111_i,
    current_theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id==0: # Rx
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        if local_target1_id==0: # acting on t1
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_on_t0_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i,
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1: # acting on t2
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_on_t1_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i,
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # elif local_target1_id==2: # acting on t3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_on_t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i,
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
    elif current_gate_id==1: # ry on t1
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)                
        if local_target1_id==0: # acting on t1
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_on_t0_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1: # acting on t2
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_on_t1_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # elif local_target1_id==3: # acting on t3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_on_t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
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
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate_on_t0_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_diag_on_t0_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif local_target1_id==1: # acting on t2
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate_on_t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_diag_on_t1_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # elif local_target1_id==2: # acting on t3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate_on_t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_1q_diag_on_t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
    elif current_gate_id==6: # rxx
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
        dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
        dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
        dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag = _calculate_dU_dtheta_rxx(current_theta)
        # reload  U
        U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
        U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(current_theta)
        if flag==3: # on t1t2, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t1_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t2t3, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t1t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t1, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
    elif current_gate_id==7: # ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
        dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
        dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
        dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_ryy(current_theta)
        # reload  U
        U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
        U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(current_theta)
        if flag==3: # on t1t2, b011=3
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t1_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i,
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t2t3, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t1t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t1t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i,
                U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
                dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
                dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
                dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t1, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U30_r, -U30_i,
                U11_r, -U11_i, U21_r, -U21_i, 
                U12_r, -U12_i, U22_r, -U22_i, 
                U03_r, -U03_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_pauli_rotation_on_t0t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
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
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_diag_on_t0t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_diag_on_t0t1_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        elif flag==6: # on t2t3, b110=6
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_diag_on_t1t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_diag_on_t1t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
        else: # on t3t1, b101=5
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_diag_on_t0t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, -U00_i, U11_r, -U11_i, 
                U22_r, -U22_i, U33_r, -U33_i
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _backward_2q_diag_on_t0t2_for_3q(
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
                dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
            )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, \
           adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
           adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real

################
# main kernels #
################

@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_3q_backward_kernel(
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    raw_gate_id_ptr, 
    smaller_target_qubit_t1, 
    mid_target_qubit_t2, 
    larger_target_qubit_t3, 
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
    idx000_in_batch = _insert_zeros_3q(in_batch_idx, smaller_target_qubit_t1, mid_target_qubit_t2, larger_target_qubit_t3)

    state_vec_dim = 1 << n_qubits
    idx000 = batch_idx * state_vec_dim + idx000_in_batch
    idx001 = idx000 | (1 << smaller_target_qubit_t1)
    idx010 = idx000 | (1 << mid_target_qubit_t2)
    idx011 = idx001 | (1 << mid_target_qubit_t2)
    idx100 = idx000 | (1 << larger_target_qubit_t3)
    idx101 = idx100 | (1 << smaller_target_qubit_t1)
    idx110 = idx100 | (1 << mid_target_qubit_t2)
    idx111 = idx101 | (1 << mid_target_qubit_t2)

    psi000_ptr = final_state_vec_ptr + 2 * idx000
    psi001_ptr = final_state_vec_ptr + 2 * idx001
    psi010_ptr = final_state_vec_ptr + 2 * idx010
    psi011_ptr = final_state_vec_ptr + 2 * idx011
    psi100_ptr = final_state_vec_ptr + 2 * idx100
    psi101_ptr = final_state_vec_ptr + 2 * idx101
    psi110_ptr = final_state_vec_ptr + 2 * idx110
    psi111_ptr = final_state_vec_ptr + 2 * idx111

    psi000_r, psi000_i = tl.load(psi000_ptr, mask=mask, other=0.0), tl.load(psi000_ptr+1, mask=mask, other=0.0)
    psi001_r, psi001_i = tl.load(psi001_ptr, mask=mask, other=0.0), tl.load(psi001_ptr+1, mask=mask, other=0.0)
    psi010_r, psi010_i = tl.load(psi010_ptr, mask=mask, other=0.0), tl.load(psi010_ptr+1, mask=mask, other=0.0)
    psi011_r, psi011_i = tl.load(psi011_ptr, mask=mask, other=0.0), tl.load(psi011_ptr+1, mask=mask, other=0.0)
    psi100_r, psi100_i = tl.load(psi100_ptr, mask=mask, other=0.0), tl.load(psi100_ptr+1, mask=mask, other=0.0)
    psi101_r, psi101_i = tl.load(psi101_ptr, mask=mask, other=0.0), tl.load(psi101_ptr+1, mask=mask, other=0.0)
    psi110_r, psi110_i = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
    psi111_r, psi111_i = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)

    final_adj_state000_ptr = final_adj_state_ptr + 2* idx000
    final_adj_state001_ptr = final_adj_state_ptr + 2* idx001
    final_adj_state010_ptr = final_adj_state_ptr + 2* idx010
    final_adj_state011_ptr = final_adj_state_ptr + 2* idx011
    final_adj_state100_ptr = final_adj_state_ptr + 2* idx100
    final_adj_state101_ptr = final_adj_state_ptr + 2* idx101
    final_adj_state110_ptr = final_adj_state_ptr + 2* idx110
    final_adj_state111_ptr = final_adj_state_ptr + 2* idx111

    adj000_r, adj000_i = tl.load(final_adj_state000_ptr, mask=mask, other=0.0), tl.load(final_adj_state000_ptr + 1, mask=mask, other=0.0)
    adj001_r, adj001_i = tl.load(final_adj_state001_ptr, mask=mask, other=0.0), tl.load(final_adj_state001_ptr + 1, mask=mask, other=0.0)
    adj010_r, adj010_i = tl.load(final_adj_state010_ptr, mask=mask, other=0.0), tl.load(final_adj_state010_ptr + 1, mask=mask, other=0.0)
    adj011_r, adj011_i = tl.load(final_adj_state011_ptr, mask=mask, other=0.0), tl.load(final_adj_state011_ptr + 1, mask=mask, other=0.0)
    adj100_r, adj100_i = tl.load(final_adj_state100_ptr, mask=mask, other=0.0), tl.load(final_adj_state100_ptr + 1, mask=mask, other=0.0)
    adj101_r, adj101_i = tl.load(final_adj_state101_ptr, mask=mask, other=0.0), tl.load(final_adj_state101_ptr + 1, mask=mask, other=0.0)
    adj110_r, adj110_i = tl.load(final_adj_state110_ptr, mask=mask, other=0.0), tl.load(final_adj_state110_ptr + 1, mask=mask, other=0.0)
    adj111_r, adj111_i = tl.load(final_adj_state111_ptr, mask=mask, other=0.0), tl.load(final_adj_state111_ptr + 1, mask=mask, other=0.0)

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
        psi000_r, psi000_i, psi001_r, psi001_i, \
        psi010_r, psi010_i, psi011_r, psi011_i, \
        psi100_r, psi100_i, psi101_r, psi101_i, \
        psi110_r, psi110_i, psi111_r, psi111_i, \
        adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
        adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_3q_backward_device(
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
            current_theta, current_gate_id, local_target1_id, local_target2_id
        )
        # current_grad_params_theta_ptr = grad_params_theta_ptr + theta_offset + is_batched_int * batch_idx
        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out000_ptr = grad_state_vec_ptr + 2 * idx000
    out001_ptr = grad_state_vec_ptr + 2 * idx001
    out010_ptr = grad_state_vec_ptr + 2 * idx010
    out011_ptr = grad_state_vec_ptr + 2 * idx011
    out100_ptr = grad_state_vec_ptr + 2 * idx100
    out101_ptr = grad_state_vec_ptr + 2 * idx101
    out110_ptr = grad_state_vec_ptr + 2 * idx110
    out111_ptr = grad_state_vec_ptr + 2 * idx111

    tl.store(out000_ptr,     adj000_r, mask=mask)
    tl.store(out000_ptr + 1, adj000_i, mask=mask)
    tl.store(out001_ptr,     adj001_r, mask=mask)
    tl.store(out001_ptr + 1, adj001_i, mask=mask)
    tl.store(out010_ptr,     adj010_r, mask=mask)
    tl.store(out010_ptr + 1, adj010_i, mask=mask)
    tl.store(out011_ptr,     adj011_r, mask=mask)
    tl.store(out011_ptr + 1, adj011_i, mask=mask)

    tl.store(out100_ptr,     adj100_r, mask=mask)
    tl.store(out100_ptr + 1, adj100_i, mask=mask)
    tl.store(out101_ptr,     adj101_r, mask=mask)
    tl.store(out101_ptr + 1, adj101_i, mask=mask)
    tl.store(out110_ptr,     adj110_r, mask=mask)
    tl.store(out110_ptr + 1, adj110_i, mask=mask)
    tl.store(out111_ptr,     adj111_r, mask=mask)
    tl.store(out111_ptr + 1, adj111_i, mask=mask)


def get_n_1q2q_pauli_rotation_gate_sequence_on_3q_backward(
        final_state_vec: torch.Tensor, 
        final_adj_state: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        mid_target_qubit: int, 
        larger_target_qubit: int 
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_adj_state = torch.empty_like(final_adj_state)
    transforms_per_batch = 1<<(n_qubits-3)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if len(theta_i)>1:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat(theta_list).contiguous()
    gate_id_tensor = torch.tensor(gate_id_list, device=final_state_vec.device, dtype=torch.int32).contiguous()
    len_flattend_theta = len(theta_tensor)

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

    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    # block_size, warp_size = 1024, 16
    block_size, warp_size = 512, 8
    # block_size, warp_size = 256, 8
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _n_1q2q_pauli_rotation_sequence_on_3q_backward_kernel[grid](
        final_state_vec_fp, # input, state_vec
        final_adj_state_fp, # input, adjoint state
        output_adj_state_fp, # output, adjoint state
        output_grad_params_theta_fp, # output, params
        theta_tensor, 
        gate_id_tensor, 
        smaller_target_qubit, 
        mid_target_qubit, 
        larger_target_qubit, 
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
    # print(f"Number of registers used in Backward: {triton_kernel.n_regs}")
    # print(f"Spill loads: {triton_kernel.n_spills}")
    # with open(f'triton_PTX_{n_gates}gates_v2.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_adj_state, output_grad_params_theta


@triton.jit
def _fused_three_qubit_block_backward_kernel(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    output_adj_state_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    raw_gate_id_ptr, 
    smaller_target_qubit_t1, 
    mid_target_qubit_t2, 
    larger_target_qubit_t3, 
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
    idx000_in_batch = _insert_zeros_3q(in_batch_idx, smaller_target_qubit_t1, mid_target_qubit_t2, larger_target_qubit_t3)

    state_vec_dim = 1 << n_qubits
    idx000 = batch_idx * state_vec_dim + idx000_in_batch
    idx001 = idx000 | (1 << smaller_target_qubit_t1)
    idx010 = idx000 | (1 << mid_target_qubit_t2)
    idx011 = idx001 | (1 << mid_target_qubit_t2)
    idx100 = idx000 | (1 << larger_target_qubit_t3)
    idx101 = idx100 | (1 << smaller_target_qubit_t1)
    idx110 = idx100 | (1 << mid_target_qubit_t2)
    idx111 = idx101 | (1 << mid_target_qubit_t2)

    psi000_ptr = final_state_vec_ptr + 2 * idx000
    psi001_ptr = final_state_vec_ptr + 2 * idx001
    psi010_ptr = final_state_vec_ptr + 2 * idx010
    psi011_ptr = final_state_vec_ptr + 2 * idx011
    psi100_ptr = final_state_vec_ptr + 2 * idx100
    psi101_ptr = final_state_vec_ptr + 2 * idx101
    psi110_ptr = final_state_vec_ptr + 2 * idx110
    psi111_ptr = final_state_vec_ptr + 2 * idx111

    psi000_r, psi000_i = tl.load(psi000_ptr, mask=mask, other=0.0), tl.load(psi000_ptr+1, mask=mask, other=0.0)
    psi001_r, psi001_i = tl.load(psi001_ptr, mask=mask, other=0.0), tl.load(psi001_ptr+1, mask=mask, other=0.0)
    psi010_r, psi010_i = tl.load(psi010_ptr, mask=mask, other=0.0), tl.load(psi010_ptr+1, mask=mask, other=0.0)
    psi011_r, psi011_i = tl.load(psi011_ptr, mask=mask, other=0.0), tl.load(psi011_ptr+1, mask=mask, other=0.0)
    psi100_r, psi100_i = tl.load(psi100_ptr, mask=mask, other=0.0), tl.load(psi100_ptr+1, mask=mask, other=0.0)
    psi101_r, psi101_i = tl.load(psi101_ptr, mask=mask, other=0.0), tl.load(psi101_ptr+1, mask=mask, other=0.0)
    psi110_r, psi110_i = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
    psi111_r, psi111_i = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)

    final_adj_state000_ptr = final_adj_state_ptr + 2* idx000
    final_adj_state001_ptr = final_adj_state_ptr + 2* idx001
    final_adj_state010_ptr = final_adj_state_ptr + 2* idx010
    final_adj_state011_ptr = final_adj_state_ptr + 2* idx011
    final_adj_state100_ptr = final_adj_state_ptr + 2* idx100
    final_adj_state101_ptr = final_adj_state_ptr + 2* idx101
    final_adj_state110_ptr = final_adj_state_ptr + 2* idx110
    final_adj_state111_ptr = final_adj_state_ptr + 2* idx111
    adj000_r, adj000_i = tl.load(final_adj_state000_ptr, mask=mask, other=0.0), tl.load(final_adj_state000_ptr + 1, mask=mask, other=0.0)
    adj001_r, adj001_i = tl.load(final_adj_state001_ptr, mask=mask, other=0.0), tl.load(final_adj_state001_ptr + 1, mask=mask, other=0.0)
    adj010_r, adj010_i = tl.load(final_adj_state010_ptr, mask=mask, other=0.0), tl.load(final_adj_state010_ptr + 1, mask=mask, other=0.0)
    adj011_r, adj011_i = tl.load(final_adj_state011_ptr, mask=mask, other=0.0), tl.load(final_adj_state011_ptr + 1, mask=mask, other=0.0)
    adj100_r, adj100_i = tl.load(final_adj_state100_ptr, mask=mask, other=0.0), tl.load(final_adj_state100_ptr + 1, mask=mask, other=0.0)
    adj101_r, adj101_i = tl.load(final_adj_state101_ptr, mask=mask, other=0.0), tl.load(final_adj_state101_ptr + 1, mask=mask, other=0.0)
    adj110_r, adj110_i = tl.load(final_adj_state110_ptr, mask=mask, other=0.0), tl.load(final_adj_state110_ptr + 1, mask=mask, other=0.0)
    adj111_r, adj111_i = tl.load(final_adj_state111_ptr, mask=mask, other=0.0), tl.load(final_adj_state111_ptr + 1, mask=mask, other=0.0)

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
        # local_target2_id = current_raw_gate_id >> 24

        if current_gate_id<=8:
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, \
            adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
            adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_3q_backward_device(
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i,
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, 
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                current_theta, current_gate_id, local_target0_id, local_target1_id
            )
        elif current_gate_id==12: # crx(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
            dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rx(current_theta)
            # load  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            if local_target0_id==0:
                if local_target1_id==1: # (c,t)=(0,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_gate(
                        psi001_r, psi001_i, psi011_r, psi011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj001_r, adj001_i, adj011_r, adj011_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj001_r, adj001_i, adj011_r, adj011_i,
                        psi001_r, psi001_i, psi011_r, psi011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj101_r, adj101_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj101_r, adj101_i, adj111_r, adj111_i,
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id=2, (c,t)=(0,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_gate(
                        psi001_r, psi001_i, psi101_r, psi101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj001_r, adj001_i, adj101_r, adj101_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj001_r, adj001_i, adj101_r, adj101_i,
                        psi001_r, psi001_i, psi101_r, psi101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj011_r, adj011_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj011_r, adj011_i, adj111_r, adj111_i,
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
            elif local_target0_id==1:
                if local_target1_id==0: # (c,t)=(1,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_gate(
                        psi010_r, psi010_i, psi011_r, psi011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj010_r, adj010_i, adj011_r, adj011_i, grad_theta_real_0 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj010_r, adj010_i, adj011_r, adj011_i,
                        psi010_r, psi010_i, psi011_r, psi011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj110_r, adj110_i, adj111_r, adj111_i,
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id==2 (c,t)=(1,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_gate(
                        psi010_r, psi010_i, psi110_r, psi110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    # 2,6
                    adj010_r, adj010_i, adj110_r, adj110_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj010_r, adj010_i, adj110_r, adj110_i,
                        psi010_r, psi010_i, psi110_r, psi110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    # 3, 7
                    adj011_r, adj011_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj011_r, adj011_i, adj111_r, adj111_i,
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
            else:
                if local_target0_id==0: # (c,t)=(2,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_gate(
                    psi100_r, psi100_i, psi101_r, psi101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj100_r, adj100_i, adj101_r, adj101_i, grad_theta_real_0 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj100_r, adj100_i, adj101_r, adj101_i,
                        psi100_r, psi100_i, psi101_r, psi101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate(
                    psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                    adj110_r, adj110_i, adj111_r, adj111_i,
                    psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id==1 (c,t)=(2,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_gate(
                        psi100_r, psi100_i, psi110_r, psi110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj100_r, adj100_i, adj110_r, adj110_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj100_r, adj100_i, adj110_r, adj110_i,
                        psi100_r, psi100_i, psi110_r, psi110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj101_r, adj101_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj101_r, adj101_i, adj111_r, adj111_i,
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
        elif current_gate_id==13: # cry(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged
            # Applying RY on (psi01, psi11)
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
            dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_ry(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            if local_target0_id==0:
                if local_target1_id==1: # (c,t)=(0,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_gate(
                        psi001_r, psi001_i, psi011_r, psi011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj001_r, adj001_i, adj011_r, adj011_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj001_r, adj001_i, adj011_r, adj011_i,
                        psi001_r, psi001_i, psi011_r, psi011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj101_r, adj101_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj101_r, adj101_i, adj111_r, adj111_i,
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id=2, (c,t)=(0,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_gate(
                        psi001_r, psi001_i, psi101_r, psi101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj001_r, adj001_i, adj101_r, adj101_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj001_r, adj001_i, adj101_r, adj101_i,
                        psi001_r, psi001_i, psi101_r, psi101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj011_r, adj011_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj011_r, adj011_i, adj111_r, adj111_i,
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
            elif local_target0_id==1:
                if local_target1_id==0: # (c,t)=(1,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_gate(
                        psi010_r, psi010_i, psi011_r, psi011_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj010_r, adj010_i, adj011_r, adj011_i, grad_theta_real_0 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj010_r, adj010_i, adj011_r, adj011_i,
                        psi010_r, psi010_i, psi011_r, psi011_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj110_r, adj110_i, adj111_r, adj111_i,
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id==2 (c,t)=(1,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_gate(
                        psi010_r, psi010_i, psi110_r, psi110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj010_r, adj010_i, adj110_r, adj110_i, grad_theta_real_0 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj010_r, adj010_i, adj110_r, adj110_i,
                        psi010_r, psi010_i, psi110_r, psi110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj011_r, adj011_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c0t1_for_2q( # c0t1
                        adj011_r, adj011_i, adj111_r, adj111_i,
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
            else:
                if local_target1_id==0: # (c,t)=(2,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_gate(
                    psi100_r, psi100_i, psi101_r, psi101_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj100_r, adj100_i, adj101_r, adj101_i, grad_theta_real_0 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj100_r, adj100_i, adj101_r, adj101_i,
                        psi100_r, psi100_i, psi101_r, psi101_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate(
                    psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                    adj110_r, adj110_i, adj111_r, adj111_i,
                    psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id==1 (c,t)=(2,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_gate(
                        psi100_r, psi100_i, psi110_r, psi110_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj100_r, adj100_i, adj110_r, adj110_i, grad_theta_real_0 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj100_r, adj100_i, adj110_r, adj110_i,
                        psi100_r, psi100_i, psi110_r, psi110_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U10_r, -U10_i, 
                        U01_r, -U01_i, U11_r, -U11_i
                    )
                    adj101_r, adj101_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_on_c1t0_for_2q( # c0t1
                        adj101_r, adj101_i, adj111_r, adj111_i,
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, U00_i, U01_r, U01_i,
                        U10_r, U10_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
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
                    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_diag_gate(
                        psi001_r, psi001_i, psi011_r, psi011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj001_r, adj001_i, adj011_r, adj011_i, grad_theta_real_0 = _backward_controlled_1q_diag_on_c0t1_for_2q( # c0t1
                        adj001_r, adj001_i, adj011_r, adj011_i,
                        psi001_r, psi001_i, psi011_r, psi011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_diag_gate(
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj101_r, adj101_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_diag_on_c0t1_for_2q( # c0t1
                        adj101_r, adj101_i, adj111_r, adj111_i,
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id=2, (c,t)=(0,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_diag_gate(
                        psi001_r, psi001_i, psi101_r, psi101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj001_r, adj001_i, adj101_r, adj101_i, grad_theta_real_0 = _backward_controlled_1q_diag_on_c0t1_for_2q( # c0t1
                        adj001_r, adj001_i, adj101_r, adj101_i,
                        psi001_r, psi001_i, psi101_r, psi101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_diag_gate(
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj011_r, adj011_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_diag_on_c0t1_for_2q( # c0t1
                        adj011_r, adj011_i, adj111_r, adj111_i,
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
            elif local_target0_id==1:
                if local_target1_id==0: # (c,t)=(1,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_diag_gate(
                        psi010_r, psi010_i, psi011_r, psi011_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj010_r, adj010_i, adj011_r, adj011_i, grad_theta_real_0 = _backward_controlled_1q_diag_on_c1t0_for_2q( # c0t1
                        adj010_r, adj010_i, adj011_r, adj011_i,
                        psi010_r, psi010_i, psi011_r, psi011_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate(
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_diag_on_c1t0_for_2q( # c0t1
                        adj110_r, adj110_i, adj111_r, adj111_i,
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id==2 (c,t)=(1,2)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_diag_gate(
                        psi010_r, psi010_i, psi110_r, psi110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj010_r, adj010_i, adj110_r, adj110_i, grad_theta_real_0 = _backward_controlled_1q_diag_on_c0t1_for_2q( # c0t1
                        adj010_r, adj010_i, adj110_r, adj110_i,
                        psi010_r, psi010_i, psi110_r, psi110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_diag_gate(
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj011_r, adj011_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_diag_on_c0t1_for_2q( # c0t1
                        adj011_r, adj011_i, adj111_r, adj111_i,
                        psi011_r, psi011_i, psi111_r, psi111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
            else:
                if local_target1_id==0: # (c,t)=(2,0)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_diag_gate(
                    psi100_r, psi100_i, psi101_r, psi101_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj100_r, adj100_i, adj101_r, adj101_i, grad_theta_real_0 = _backward_controlled_1q_diag_on_c1t0_for_2q( # c0t1
                        adj100_r, adj100_i, adj101_r, adj101_i,
                        psi100_r, psi100_i, psi101_r, psi101_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate(
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj110_r, adj110_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_diag_on_c1t0_for_2q( # c0t1
                        adj110_r, adj110_i, adj111_r, adj111_i,
                        psi110_r, psi110_i, psi111_r, psi111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
                else: # local_target1_id==1 (c,t)=(2,1)
                    # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
                    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_diag_gate(
                        psi100_r, psi100_i, psi110_r, psi110_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj100_r, adj100_i, adj110_r, adj110_i, grad_theta_real_0 = _backward_controlled_1q_diag_on_c1t0_for_2q( # c0t1
                        adj100_r, adj100_i, adj110_r, adj110_i,
                        psi100_r, psi100_i, psi110_r, psi110_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_diag_gate(
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, -U00_i, U11_r, -U11_i
                    )
                    adj101_r, adj101_i, adj111_r, adj111_i, grad_theta_real_1 = _backward_controlled_1q_diag_on_c1t0_for_2q( # c0t1
                        adj101_r, adj101_i, adj111_r, adj111_i,
                        psi101_r, psi101_i, psi111_r, psi111_i,
                        U00_r, U00_i, U11_r, U11_i,
                        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
                    )
                    grad_theta_real = grad_theta_real_0 + grad_theta_real_1
        elif current_gate_id==18: # cp(t1,t2)
            # cos(t)+isin(t) => -sin(t)+icos(t)
            c = tl.cos(current_theta)
            s = tl.sin(current_theta)
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                # U^dagger |psi>
                psi011_r, psi011_i = _multiply_complex_numbers(psi011_r, psi011_i, c, -s)
                psi111_r, psi111_i = _multiply_complex_numbers(psi111_r, psi111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi011_r, tmp_psi011_i = _multiply_complex_numbers(-s, c, psi011_r, psi011_i)
                tmp_psi111_r, tmp_psi111_i = _multiply_complex_numbers(-s, c, psi111_r, psi111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj011_r, -adj011_i, tmp_psi011_r, tmp_psi011_i) \
                                + _multiply_complex_numbers_real(adj111_r, -adj111_i, tmp_psi111_r, tmp_psi111_i)
                # U^dagger |adj>
                adj011_r, adj011_i = _multiply_complex_numbers(adj011_r, adj011_i, c, -s)
                adj111_r, adj111_i = _multiply_complex_numbers(adj111_r, adj111_i, c, -s)
            elif flag==5: # b101
                # U^dagger |psi>
                psi101_r, psi101_i = _multiply_complex_numbers(psi101_r, psi101_i, c, -s)
                psi111_r, psi111_i = _multiply_complex_numbers(psi111_r, psi111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi101_r, tmp_psi101_i = _multiply_complex_numbers(-s, c, psi101_r, psi101_i)
                tmp_psi111_r, tmp_psi111_i = _multiply_complex_numbers(-s, c, psi111_r, psi111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj101_r, -adj101_i, tmp_psi101_r, tmp_psi101_i) \
                                + _multiply_complex_numbers_real(adj111_r, -adj111_i, tmp_psi111_r, tmp_psi111_i)
                # U^dagger |adj>
                adj101_r, adj101_i = _multiply_complex_numbers(adj101_r, adj101_i, c, -s)
                adj111_r, adj111_i = _multiply_complex_numbers(adj111_r, adj111_i, c, -s)
            else: # b110
                # U^dagger |psi>
                psi110_r, psi110_i = _multiply_complex_numbers(psi110_r, psi110_i, c, -s)
                psi111_r, psi111_i = _multiply_complex_numbers(psi111_r, psi111_i, c, -s)
                # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
                tmp_psi110_r, tmp_psi110_i = _multiply_complex_numbers(-s, c, psi110_r, psi110_i)
                tmp_psi111_r, tmp_psi111_i = _multiply_complex_numbers(-s, c, psi111_r, psi111_i)
                # grad_theta = Re(<grad_out | dU/dtheta |psi>)
                grad_theta_real = _multiply_complex_numbers_real(adj110_r, -adj110_i, tmp_psi110_r, tmp_psi110_i) \
                                + _multiply_complex_numbers_real(adj111_r, -adj111_i, tmp_psi111_r, tmp_psi111_i)
                # U^dagger |adj>
                adj110_r, adj110_i = _multiply_complex_numbers(adj110_r, adj110_i, c, -s)
                adj111_r, adj111_i = _multiply_complex_numbers(adj111_r, adj111_i, c, -s)
        ### constant gates ###
        elif current_gate_id==100: # X
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i = psi001_r, psi001_i, psi000_r, psi000_i
                psi010_r, psi010_i, psi011_r, psi011_i = psi011_r, psi011_i, psi010_r, psi010_i
                psi100_r, psi100_i, psi101_r, psi101_i = psi101_r, psi101_i, psi100_r, psi100_i
                psi110_r, psi110_i, psi111_r, psi111_i = psi111_r, psi111_i, psi110_r, psi110_i
                adj000_r, adj000_i, adj001_r, adj001_i = adj001_r, adj001_i, adj000_r, adj000_i
                adj010_r, adj010_i, adj011_r, adj011_i = adj011_r, adj011_i, adj010_r, adj010_i
                adj100_r, adj100_i, adj101_r, adj101_i = adj101_r, adj101_i, adj100_r, adj100_i
                adj110_r, adj110_i, adj111_r, adj111_i = adj111_r, adj111_i, adj110_r, adj110_i
            elif local_target0_id==1:
                psi000_r, psi000_i, psi010_r, psi010_i = psi010_r, psi010_i, psi000_r, psi000_i
                psi001_r, psi001_i, psi011_r, psi011_i = psi011_r, psi011_i, psi001_r, psi001_i
                psi100_r, psi100_i, psi110_r, psi110_i = psi110_r, psi110_i, psi100_r, psi100_i
                psi101_r, psi101_i, psi111_r, psi111_i = psi111_r, psi111_i, psi101_r, psi101_i
                adj000_r, adj000_i, adj010_r, adj010_i = adj010_r, adj010_i, adj000_r, adj000_i
                adj001_r, adj001_i, adj011_r, adj011_i = adj011_r, adj011_i, adj001_r, adj001_i
                adj100_r, adj100_i, adj110_r, adj110_i = adj110_r, adj110_i, adj100_r, adj100_i
                adj101_r, adj101_i, adj111_r, adj111_i = adj111_r, adj111_i, adj101_r, adj101_i
            else:
                psi000_r, psi000_i, psi100_r, psi100_i = psi100_r, psi100_i, psi000_r, psi000_i
                psi001_r, psi001_i, psi101_r, psi101_i = psi101_r, psi101_i, psi001_r, psi001_i
                psi010_r, psi010_i, psi110_r, psi110_i = psi110_r, psi110_i, psi010_r, psi010_i
                psi011_r, psi011_i, psi111_r, psi111_i = psi111_r, psi111_i, psi011_r, psi011_i
                adj000_r, adj000_i, adj100_r, adj100_i = adj100_r, adj100_i, adj000_r, adj000_i
                adj001_r, adj001_i, adj101_r, adj101_i = adj101_r, adj101_i, adj001_r, adj001_i
                adj010_r, adj010_i, adj110_r, adj110_i = adj110_r, adj110_i, adj010_r, adj010_i
                adj011_r, adj011_i, adj111_r, adj111_i = adj111_r, adj111_i, adj011_r, adj011_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==101: # Y
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i = psi001_i, -psi001_r, -psi000_i, psi000_r
                psi010_r, psi010_i, psi011_r, psi011_i = psi011_i, -psi011_r, -psi010_i, psi010_r
                psi100_r, psi100_i, psi101_r, psi101_i = psi101_i, -psi101_r, -psi100_i, psi100_r
                psi110_r, psi110_i, psi111_r, psi111_i = psi111_i, -psi111_r, -psi110_i, psi110_r
                adj000_r, adj000_i, adj001_r, adj001_i = adj001_i, -adj001_r, -adj000_i, adj000_r
                adj010_r, adj010_i, adj011_r, adj011_i = adj011_i, -adj011_r, -adj010_i, adj010_r
                adj100_r, adj100_i, adj101_r, adj101_i = adj101_i, -adj101_r, -adj100_i, adj100_r
                adj110_r, adj110_i, adj111_r, adj111_i = adj111_i, -adj111_r, -adj110_i, adj110_r
            elif local_target0_id==1:
                psi000_r, psi000_i, psi010_r, psi010_i = psi010_i, -psi010_r, -psi000_i, psi000_r
                psi001_r, psi001_i, psi011_r, psi011_i = psi011_i, -psi011_r, -psi001_i, psi001_r
                psi100_r, psi100_i, psi110_r, psi110_i = psi110_i, -psi110_r, -psi100_i, psi100_r
                psi101_r, psi101_i, psi111_r, psi111_i = psi111_i, -psi111_r, -psi101_i, psi101_r
                adj000_r, adj000_i, adj010_r, adj010_i = adj010_i, -adj010_r, -adj000_i, adj000_r
                adj001_r, adj001_i, adj011_r, adj011_i = adj011_i, -adj011_r, -adj001_i, adj001_r
                adj100_r, adj100_i, adj110_r, adj110_i = adj110_i, -adj110_r, -adj100_i, adj100_r
                adj101_r, adj101_i, adj111_r, adj111_i = adj111_i, -adj111_r, -adj101_i, adj101_r
            else:
                psi000_r, psi000_i, psi100_r, psi100_i = psi100_i, -psi100_r, -psi000_i, psi000_r
                psi001_r, psi001_i, psi101_r, psi101_i = psi101_i, -psi101_r, -psi001_i, psi001_r
                psi010_r, psi010_i, psi110_r, psi110_i = psi110_i, -psi110_r, -psi010_i, psi010_r
                psi011_r, psi011_i, psi111_r, psi111_i = psi111_i, -psi111_r, -psi011_i, psi011_r
                adj000_r, adj000_i, adj100_r, adj100_i = adj100_i, -adj100_r, -adj000_i, adj000_r
                adj001_r, adj001_i, adj101_r, adj101_i = adj101_i, -adj101_r, -adj001_i, adj001_r
                adj010_r, adj010_i, adj110_r, adj110_i = adj110_i, -adj110_r, -adj010_i, adj010_r
                adj011_r, adj011_i, adj111_r, adj111_i = adj111_i, -adj111_r, -adj011_i, adj011_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==102: # Z
            if local_target0_id==0:
                psi001_r, psi001_i = -psi001_r, -psi001_i
                psi011_r, psi011_i = -psi011_r, -psi011_i
                psi101_r, psi101_i = -psi101_r, -psi101_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
                adj001_r, adj001_i = -adj001_r, -adj001_i
                adj011_r, adj011_i = -adj011_r, -adj011_i
                adj101_r, adj101_i = -adj101_r, -adj101_i
                adj111_r, adj111_i = -adj111_r, -adj111_i
            elif local_target0_id==1:
                psi010_r, psi010_i = -psi010_r, -psi010_i
                psi011_r, psi011_i = -psi011_r, -psi011_i
                psi110_r, psi110_i = -psi110_r, -psi110_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
                adj010_r, adj010_i = -adj010_r, -adj010_i
                adj011_r, adj011_i = -adj011_r, -adj011_i
                adj110_r, adj110_i = -adj110_r, -adj110_i
                adj111_r, adj111_i = -adj111_r, -adj111_i
            else:
                psi100_r, psi100_i = -psi100_r, -psi100_i
                psi101_r, psi101_i = -psi101_r, -psi101_i
                psi110_r, psi110_i = -psi110_r, -psi110_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
                adj100_r, adj100_i = -adj100_r, -adj100_i
                adj101_r, adj101_i = -adj101_r, -adj101_i
                adj110_r, adj110_i = -adj110_r, -adj110_i
                adj111_r, adj111_i = -adj111_r, -adj111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==103: # S
            # apply Sdag (backward)
            if local_target0_id==0:
                psi001_r, psi001_i = psi001_i, -psi001_r
                psi011_r, psi011_i = psi011_i, -psi011_r
                psi101_r, psi101_i = psi101_i, -psi101_r
                psi111_r, psi111_i = psi111_i, -psi111_r
                adj001_r, adj001_i = adj001_i, -adj001_r
                adj011_r, adj011_i = adj011_i, -adj011_r
                adj101_r, adj101_i = adj101_i, -adj101_r
                adj111_r, adj111_i = adj111_i, -adj111_r
            elif local_target0_id==1:
                psi010_r, psi010_i = psi010_i, -psi010_r
                psi011_r, psi011_i = psi011_i, -psi011_r
                psi110_r, psi110_i = psi110_i, -psi110_r
                psi111_r, psi111_i = psi111_i, -psi111_r
                adj010_r, adj010_i = adj010_i, -adj010_r
                adj011_r, adj011_i = adj011_i, -adj011_r
                adj110_r, adj110_i = adj110_i, -adj110_r
                adj111_r, adj111_i = adj111_i, -adj111_r
            else:
                psi100_r, psi100_i = psi100_i, -psi100_r
                psi101_r, psi101_i = psi101_i, -psi101_r
                psi110_r, psi110_i = psi110_i, -psi110_r
                psi111_r, psi111_i = psi111_i, -psi111_r
                adj100_r, adj100_i = adj100_i, -adj100_r
                adj101_r, adj101_i = adj101_i, -adj101_r
                adj110_r, adj110_i = adj110_i, -adj110_r
                adj111_r, adj111_i = adj111_i, -adj111_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==104: # Sdag
            # apply S (backward)
            if local_target0_id==0:
                psi001_r, psi001_i = -psi001_i, psi001_r
                psi011_r, psi011_i = -psi011_i, psi011_r
                psi101_r, psi101_i = -psi101_i, psi101_r
                psi111_r, psi111_i = -psi111_i, psi111_r
                adj001_r, adj001_i = -adj001_i, adj001_r
                adj011_r, adj011_i = -adj011_i, adj011_r
                adj101_r, adj101_i = -adj101_i, adj101_r
                adj111_r, adj111_i = -adj111_i, adj111_r
            elif local_target0_id==1:
                psi010_r, psi010_i = -psi010_i, psi010_r
                psi011_r, psi011_i = -psi011_i, psi011_r
                psi110_r, psi110_i = -psi110_i, psi110_r
                psi111_r, psi111_i = -psi111_i, psi111_r
                adj010_r, adj010_i = -adj010_i, adj010_r
                adj011_r, adj011_i = -adj011_i, adj011_r
                adj110_r, adj110_i = -adj110_i, adj110_r
                adj111_r, adj111_i = -adj111_i, adj111_r
            else:
                psi100_r, psi100_i = -psi100_i, psi100_r
                psi101_r, psi101_i = -psi101_i, psi101_r
                psi110_r, psi110_i = -psi110_i, psi110_r
                psi111_r, psi111_i = -psi111_i, psi111_r
                adj100_r, adj100_i = -adj100_i, adj100_r
                adj101_r, adj101_i = -adj101_i, adj101_r
                adj110_r, adj110_i = -adj110_i, adj110_r
                adj111_r, adj111_i = -adj111_i, adj111_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==105: # T
            INV_SQRT2 = 0.7071067811865475
            # apply Tdag (backward)
            if local_target0_id==0:
                psi001_r, psi001_i = INV_SQRT2*( psi001_r+psi001_i), INV_SQRT2*(-psi001_r+psi001_i)
                psi011_r, psi011_i = INV_SQRT2*( psi011_r+psi011_i), INV_SQRT2*(-psi011_r+psi011_i)
                psi101_r, psi101_i = INV_SQRT2*( psi101_r+psi101_i), INV_SQRT2*(-psi101_r+psi101_i)
                psi111_r, psi111_i = INV_SQRT2*( psi111_r+psi111_i), INV_SQRT2*(-psi111_r+psi111_i)
                adj001_r, adj001_i = INV_SQRT2*( adj001_r+adj001_i), INV_SQRT2*(-adj001_r+adj001_i)
                adj011_r, adj011_i = INV_SQRT2*( adj011_r+adj011_i), INV_SQRT2*(-adj011_r+adj011_i)
                adj101_r, adj101_i = INV_SQRT2*( adj101_r+adj101_i), INV_SQRT2*(-adj101_r+adj101_i)
                adj111_r, adj111_i = INV_SQRT2*( adj111_r+adj111_i), INV_SQRT2*(-adj111_r+adj111_i)
            elif local_target0_id==1:
                psi010_r, psi010_i = INV_SQRT2*( psi010_r+psi010_i), INV_SQRT2*(-psi010_r+psi010_i)
                psi011_r, psi011_i = INV_SQRT2*( psi011_r+psi011_i), INV_SQRT2*(-psi011_r+psi011_i)
                psi110_r, psi110_i = INV_SQRT2*( psi110_r+psi110_i), INV_SQRT2*(-psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*( psi111_r+psi111_i), INV_SQRT2*(-psi111_r+psi111_i)
                adj010_r, adj010_i = INV_SQRT2*( adj010_r+adj010_i), INV_SQRT2*(-adj010_r+adj010_i)
                adj011_r, adj011_i = INV_SQRT2*( adj011_r+adj011_i), INV_SQRT2*(-adj011_r+adj011_i)
                adj110_r, adj110_i = INV_SQRT2*( adj110_r+adj110_i), INV_SQRT2*(-adj110_r+adj110_i)
                adj111_r, adj111_i = INV_SQRT2*( adj111_r+adj111_i), INV_SQRT2*(-adj111_r+adj111_i)
            else:
                psi100_r, psi100_i = INV_SQRT2*( psi100_r+psi100_i), INV_SQRT2*(-psi100_r+psi100_i)
                psi101_r, psi101_i = INV_SQRT2*( psi101_r+psi101_i), INV_SQRT2*(-psi101_r+psi101_i)
                psi110_r, psi110_i = INV_SQRT2*( psi110_r+psi110_i), INV_SQRT2*(-psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*( psi111_r+psi111_i), INV_SQRT2*(-psi111_r+psi111_i)
                adj100_r, adj100_i = INV_SQRT2*( adj100_r+adj100_i), INV_SQRT2*(-adj100_r+adj100_i)
                adj101_r, adj101_i = INV_SQRT2*( adj101_r+adj101_i), INV_SQRT2*(-adj101_r+adj101_i)
                adj110_r, adj110_i = INV_SQRT2*( adj110_r+adj110_i), INV_SQRT2*(-adj110_r+adj110_i)
                adj111_r, adj111_i = INV_SQRT2*( adj111_r+adj111_i), INV_SQRT2*(-adj111_r+adj111_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==106: # Tdag
            INV_SQRT2 = 0.7071067811865475
            # apply T (backward)
            if local_target0_id==0:
                psi001_r, psi001_i = INV_SQRT2*(psi001_r-psi001_i), INV_SQRT2*(psi001_r+psi001_i)
                psi011_r, psi011_i = INV_SQRT2*(psi011_r-psi011_i), INV_SQRT2*(psi011_r+psi011_i)
                psi101_r, psi101_i = INV_SQRT2*(psi101_r-psi101_i), INV_SQRT2*(psi101_r+psi101_i)
                psi111_r, psi111_i = INV_SQRT2*(psi111_r-psi111_i), INV_SQRT2*(psi111_r+psi111_i)
                adj001_r, adj001_i = INV_SQRT2*(adj001_r-adj001_i), INV_SQRT2*(adj001_r+adj001_i)
                adj011_r, adj011_i = INV_SQRT2*(adj011_r-adj011_i), INV_SQRT2*(adj011_r+adj011_i)
                adj101_r, adj101_i = INV_SQRT2*(adj101_r-adj101_i), INV_SQRT2*(adj101_r+adj101_i)
                adj111_r, adj111_i = INV_SQRT2*(adj111_r-adj111_i), INV_SQRT2*(adj111_r+adj111_i)
            elif local_target0_id==1:
                psi010_r, psi010_i = INV_SQRT2*(psi010_r-psi010_i), INV_SQRT2*(psi010_r+psi010_i)
                psi011_r, psi011_i = INV_SQRT2*(psi011_r-psi011_i), INV_SQRT2*(psi011_r+psi011_i)
                psi110_r, psi110_i = INV_SQRT2*(psi110_r-psi110_i), INV_SQRT2*(psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*(psi111_r-psi111_i), INV_SQRT2*(psi111_r+psi111_i)
                adj010_r, adj010_i = INV_SQRT2*(adj010_r-adj010_i), INV_SQRT2*(adj010_r+adj010_i)
                adj011_r, adj011_i = INV_SQRT2*(adj011_r-adj011_i), INV_SQRT2*(adj011_r+adj011_i)
                adj110_r, adj110_i = INV_SQRT2*(adj110_r-adj110_i), INV_SQRT2*(adj110_r+adj110_i)
                adj111_r, adj111_i = INV_SQRT2*(adj111_r-adj111_i), INV_SQRT2*(adj111_r+adj111_i)
            else:
                psi100_r, psi100_i = INV_SQRT2*(psi100_r-psi100_i), INV_SQRT2*(psi100_r+psi100_i)
                psi101_r, psi101_i = INV_SQRT2*(psi101_r-psi101_i), INV_SQRT2*(psi101_r+psi101_i)
                psi110_r, psi110_i = INV_SQRT2*(psi110_r-psi110_i), INV_SQRT2*(psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*(psi111_r-psi111_i), INV_SQRT2*(psi111_r+psi111_i)
                adj100_r, adj100_i = INV_SQRT2*(adj100_r-adj100_i), INV_SQRT2*(adj100_r+adj100_i)
                adj101_r, adj101_i = INV_SQRT2*(adj101_r-adj101_i), INV_SQRT2*(adj101_r+adj101_i)
                adj110_r, adj110_i = INV_SQRT2*(adj110_r-adj110_i), INV_SQRT2*(adj110_r+adj110_i)
                adj111_r, adj111_i = INV_SQRT2*(adj111_r-adj111_i), INV_SQRT2*(adj111_r+adj111_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==107: # H
            INV_SQRT2 = 0.7071067811865475
            if local_target0_id==0:
                psi000_r, psi001_r = INV_SQRT2*(psi000_r+psi001_r), INV_SQRT2*(psi000_r-psi001_r)
                psi000_i, psi001_i = INV_SQRT2*(psi000_i+psi001_i), INV_SQRT2*(psi000_i-psi001_i)
                psi010_r, psi011_r = INV_SQRT2*(psi010_r+psi011_r), INV_SQRT2*(psi010_r-psi011_r)
                psi010_i, psi011_i = INV_SQRT2*(psi010_i+psi011_i), INV_SQRT2*(psi010_i-psi011_i)
                psi100_r, psi101_r = INV_SQRT2*(psi100_r+psi101_r), INV_SQRT2*(psi100_r-psi101_r)
                psi100_i, psi101_i = INV_SQRT2*(psi100_i+psi101_i), INV_SQRT2*(psi100_i-psi101_i)
                psi110_r, psi111_r = INV_SQRT2*(psi110_r+psi111_r), INV_SQRT2*(psi110_r-psi111_r)
                psi110_i, psi111_i = INV_SQRT2*(psi110_i+psi111_i), INV_SQRT2*(psi110_i-psi111_i)
                adj000_r, adj001_r = INV_SQRT2*(adj000_r+adj001_r), INV_SQRT2*(adj000_r-adj001_r)
                adj000_i, adj001_i = INV_SQRT2*(adj000_i+adj001_i), INV_SQRT2*(adj000_i-adj001_i)
                adj010_r, adj011_r = INV_SQRT2*(adj010_r+adj011_r), INV_SQRT2*(adj010_r-adj011_r)
                adj010_i, adj011_i = INV_SQRT2*(adj010_i+adj011_i), INV_SQRT2*(adj010_i-adj011_i)
                adj100_r, adj101_r = INV_SQRT2*(adj100_r+adj101_r), INV_SQRT2*(adj100_r-adj101_r)
                adj100_i, adj101_i = INV_SQRT2*(adj100_i+adj101_i), INV_SQRT2*(adj100_i-adj101_i)
                adj110_r, adj111_r = INV_SQRT2*(adj110_r+adj111_r), INV_SQRT2*(adj110_r-adj111_r)
                adj110_i, adj111_i = INV_SQRT2*(adj110_i+adj111_i), INV_SQRT2*(adj110_i-adj111_i)
            elif local_target0_id==1:
                psi000_r, psi010_r = INV_SQRT2*(psi000_r+psi010_r), INV_SQRT2*(psi000_r-psi010_r)
                psi000_i, psi010_i = INV_SQRT2*(psi000_i+psi010_i), INV_SQRT2*(psi000_i-psi010_i)
                psi001_r, psi011_r = INV_SQRT2*(psi001_r+psi011_r), INV_SQRT2*(psi001_r-psi011_r)
                psi001_i, psi011_i = INV_SQRT2*(psi001_i+psi011_i), INV_SQRT2*(psi001_i-psi011_i)
                psi100_r, psi110_r = INV_SQRT2*(psi100_r+psi110_r), INV_SQRT2*(psi100_r-psi110_r)
                psi100_i, psi110_i = INV_SQRT2*(psi100_i+psi110_i), INV_SQRT2*(psi100_i-psi110_i)
                psi101_r, psi111_r = INV_SQRT2*(psi101_r+psi111_r), INV_SQRT2*(psi101_r-psi111_r)
                psi101_i, psi111_i = INV_SQRT2*(psi101_i+psi111_i), INV_SQRT2*(psi101_i-psi111_i)
                adj000_r, adj010_r = INV_SQRT2*(adj000_r+adj010_r), INV_SQRT2*(adj000_r-adj010_r)
                adj000_i, adj010_i = INV_SQRT2*(adj000_i+adj010_i), INV_SQRT2*(adj000_i-adj010_i)
                adj001_r, adj011_r = INV_SQRT2*(adj001_r+adj011_r), INV_SQRT2*(adj001_r-adj011_r)
                adj001_i, adj011_i = INV_SQRT2*(adj001_i+adj011_i), INV_SQRT2*(adj001_i-adj011_i)
                adj100_r, adj110_r = INV_SQRT2*(adj100_r+adj110_r), INV_SQRT2*(adj100_r-adj110_r)
                adj100_i, adj110_i = INV_SQRT2*(adj100_i+adj110_i), INV_SQRT2*(adj100_i-adj110_i)
                adj101_r, adj111_r = INV_SQRT2*(adj101_r+adj111_r), INV_SQRT2*(adj101_r-adj111_r)
                adj101_i, adj111_i = INV_SQRT2*(adj101_i+adj111_i), INV_SQRT2*(adj101_i-adj111_i)
            else:
                psi000_r, psi100_r = INV_SQRT2*(psi000_r+psi100_r), INV_SQRT2*(psi000_r-psi100_r)
                psi000_i, psi100_i = INV_SQRT2*(psi000_i+psi100_i), INV_SQRT2*(psi000_i-psi100_i)
                psi001_r, psi101_r = INV_SQRT2*(psi001_r+psi101_r), INV_SQRT2*(psi001_r-psi101_r)
                psi001_i, psi101_i = INV_SQRT2*(psi001_i+psi101_i), INV_SQRT2*(psi001_i-psi101_i)
                psi010_r, psi110_r = INV_SQRT2*(psi010_r+psi110_r), INV_SQRT2*(psi010_r-psi110_r)
                psi010_i, psi110_i = INV_SQRT2*(psi010_i+psi110_i), INV_SQRT2*(psi010_i-psi110_i)
                psi011_r, psi111_r = INV_SQRT2*(psi011_r+psi111_r), INV_SQRT2*(psi011_r-psi111_r)
                psi011_i, psi111_i = INV_SQRT2*(psi011_i+psi111_i), INV_SQRT2*(psi011_i-psi111_i)
                adj000_r, adj100_r = INV_SQRT2*(adj000_r+adj100_r), INV_SQRT2*(adj000_r-adj100_r)
                adj000_i, adj100_i = INV_SQRT2*(adj000_i+adj100_i), INV_SQRT2*(adj000_i-adj100_i)
                adj001_r, adj101_r = INV_SQRT2*(adj001_r+adj101_r), INV_SQRT2*(adj001_r-adj101_r)
                adj001_i, adj101_i = INV_SQRT2*(adj001_i+adj101_i), INV_SQRT2*(adj001_i-adj101_i)
                adj010_r, adj110_r = INV_SQRT2*(adj010_r+adj110_r), INV_SQRT2*(adj010_r-adj110_r)
                adj010_i, adj110_i = INV_SQRT2*(adj010_i+adj110_i), INV_SQRT2*(adj010_i-adj110_i)
                adj011_r, adj111_r = INV_SQRT2*(adj011_r+adj111_r), INV_SQRT2*(adj011_r-adj111_r)
                adj011_i, adj111_i = INV_SQRT2*(adj011_i+adj111_i), INV_SQRT2*(adj011_i-adj111_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==108: # sqrtX
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t0_for_3q(
                    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            elif local_target0_id==1:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t1_for_3q(
                    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            else:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t2_for_3q(
                    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==109: # sqrtXdag
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t0_for_3q(
                    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            elif local_target0_id==1:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t1_for_3q(
                    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            else:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
                adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i, \
                adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i = _apply_1q_gate_on_t2_for_3q(
                    adj000_r, adj000_i, adj001_r, adj001_i, adj010_r, adj010_i, adj011_r, adj011_i,
                    adj100_r, adj100_i, adj101_r, adj101_i, adj110_r, adj110_i, adj111_r, adj111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==120: # cnot
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                if local_target0_id==0: # swap *01 and *11
                    psi001_r, psi001_i, psi011_r, psi011_i = psi011_r, psi011_i, psi001_r, psi001_i
                    psi101_r, psi101_i, psi111_r, psi111_i = psi111_r, psi111_i, psi101_r, psi101_i
                    adj001_r, adj001_i, adj011_r, adj011_i = adj011_r, adj011_i, adj001_r, adj001_i
                    adj101_r, adj101_i, adj111_r, adj111_i = adj111_r, adj111_i, adj101_r, adj101_i
                else: # swap *10 and *11
                    psi010_r, psi010_i, psi011_r, psi011_i = psi011_r, psi011_i, psi010_r, psi010_i
                    psi110_r, psi110_i, psi111_r, psi111_i = psi111_r, psi111_i, psi110_r, psi110_i
                    adj010_r, adj010_i, adj011_r, adj011_i = adj011_r, adj011_i, adj010_r, adj010_i
                    adj110_r, adj110_i, adj111_r, adj111_i = adj111_r, adj111_i, adj110_r, adj110_i
            elif flag==5: # b101
                if local_target0_id==0: # swap 0*1 and 1*1
                    psi001_r, psi001_i, psi101_r, psi101_i = psi101_r, psi101_i, psi001_r, psi001_i
                    psi011_r, psi011_i, psi111_r, psi111_i = psi111_r, psi111_i, psi011_r, psi011_i
                    adj001_r, adj001_i, adj101_r, adj101_i = adj101_r, adj101_i, adj001_r, adj001_i
                    adj011_r, adj011_i, adj111_r, adj111_i = adj111_r, adj111_i, adj011_r, adj011_i
                else: # swap 1*0 and 1*1
                    psi100_r, psi100_i, psi101_r, psi101_i = psi101_r, psi101_i, psi100_r, psi100_i
                    psi110_r, psi110_i, psi111_r, psi111_i = psi111_r, psi111_i, psi110_r, psi110_i
                    adj100_r, adj100_i, adj101_r, adj101_i = adj101_r, adj101_i, adj100_r, adj100_i
                    adj110_r, adj110_i, adj111_r, adj111_i = adj111_r, adj111_i, adj110_r, adj110_i
            else: # b110
                if local_target0_id==1: # swap 01* and 11*
                    psi010_r, psi010_i, psi110_r, psi110_i = psi110_r, psi110_i, psi010_r, psi010_i
                    psi011_r, psi011_i, psi111_r, psi111_i = psi111_r, psi111_i, psi011_r, psi011_i
                    adj010_r, adj010_i, adj110_r, adj110_i = adj110_r, adj110_i, adj010_r, adj010_i
                    adj011_r, adj011_i, adj111_r, adj111_i = adj111_r, adj111_i, adj011_r, adj011_i
                else: # swap 10* and 11*
                    psi100_r, psi100_i, psi110_r, psi110_i = psi110_r, psi110_i, psi100_r, psi100_i
                    psi101_r, psi101_i, psi111_r, psi111_i = psi111_r, psi111_i, psi101_r, psi101_i
                    adj100_r, adj100_i, adj110_r, adj110_i = adj110_r, adj110_i, adj100_r, adj100_i
                    adj101_r, adj101_i, adj111_r, adj111_i = adj111_r, adj111_i, adj101_r, adj101_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==122: # cz(c,t) 
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                psi011_r, psi011_i = -psi011_r, -psi011_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
                adj011_r, adj011_i = -adj011_r, -adj011_i
                adj111_r, adj111_i = -adj111_r, -adj111_i
            elif flag==5: # b101
                psi101_r, psi101_i = -psi101_r, -psi101_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
                adj101_r, adj101_i = -adj101_r, -adj101_i
                adj111_r, adj111_i = -adj111_r, -adj111_i
            else: # b110
                psi110_r, psi110_i = -psi110_r, -psi110_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
                adj110_r, adj110_i = -adj110_r, -adj110_i
                adj111_r, adj111_i = -adj111_r, -adj111_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        else: #if current_gate_id==123: # swap(t1,t2)
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                psi001_r, psi001_i, psi010_r, psi010_i = psi010_r, psi010_i, psi001_r, psi001_i
                psi101_r, psi101_i, psi110_r, psi110_i = psi110_r, psi110_i, psi101_r, psi101_i
                adj001_r, adj001_i, adj010_r, adj010_i = adj010_r, adj010_i, adj001_r, adj001_i
                adj101_r, adj101_i, adj110_r, adj110_i = adj110_r, adj110_i, adj101_r, adj101_i
            elif flag==5: # b101
                psi001_r, psi001_i, psi100_r, psi100_i = psi100_r, psi100_i, psi001_r, psi001_i
                psi011_r, psi011_i, psi110_r, psi110_i = psi110_r, psi110_i, psi011_r, psi011_i
                adj001_r, adj001_i, adj100_r, adj100_i = adj100_r, adj100_i, adj001_r, adj001_i
                adj011_r, adj011_i, adj110_r, adj110_i = adj110_r, adj110_i, adj011_r, adj011_i
            else: # b110
                psi010_r, psi010_i, psi100_r, psi100_i = psi100_r, psi100_i, psi010_r, psi010_i
                psi011_r, psi011_i, psi101_r, psi101_i = psi101_r, psi101_i, psi011_r, psi011_i
                adj010_r, adj010_i, adj100_r, adj100_i = adj100_r, adj100_i, adj010_r, adj010_i
                adj011_r, adj011_i, adj101_r, adj101_i = adj101_r, adj101_i, adj011_r, adj011_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out000_ptr = output_adj_state_ptr + 2 * idx000
    out001_ptr = output_adj_state_ptr + 2 * idx001
    out010_ptr = output_adj_state_ptr + 2 * idx010
    out011_ptr = output_adj_state_ptr + 2 * idx011
    out100_ptr = output_adj_state_ptr + 2 * idx100
    out101_ptr = output_adj_state_ptr + 2 * idx101
    out110_ptr = output_adj_state_ptr + 2 * idx110
    out111_ptr = output_adj_state_ptr + 2 * idx111

    tl.store(out000_ptr,     adj000_r, mask=mask)
    tl.store(out000_ptr + 1, adj000_i, mask=mask)
    tl.store(out001_ptr,     adj001_r, mask=mask)
    tl.store(out001_ptr + 1, adj001_i, mask=mask)
    tl.store(out010_ptr,     adj010_r, mask=mask)
    tl.store(out010_ptr + 1, adj010_i, mask=mask)
    tl.store(out011_ptr,     adj011_r, mask=mask)
    tl.store(out011_ptr + 1, adj011_i, mask=mask)
    tl.store(out100_ptr,     adj100_r, mask=mask)
    tl.store(out100_ptr + 1, adj100_i, mask=mask)
    tl.store(out101_ptr,     adj101_r, mask=mask)
    tl.store(out101_ptr + 1, adj101_i, mask=mask)
    tl.store(out110_ptr,     adj110_r, mask=mask)
    tl.store(out110_ptr + 1, adj110_i, mask=mask)
    tl.store(out111_ptr,     adj111_r, mask=mask)
    tl.store(out111_ptr + 1, adj111_i, mask=mask)


def get_fused_three_qubit_block_backward_triton(
        final_state_vec: torch.Tensor, grad_output: torch.Tensor,
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        mid_target_qubit: int, 
        larger_target_qubit: int
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-3)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if len(theta_i)>1:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat(theta_list).contiguous()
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
    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    # block_size, warp_size = 1024, 16
    # block_size, warp_size = 512, 32 # Number of registers used in Backward: 64, Spill loads: 186
    block_size, warp_size = 512, 16 # Number of registers used in Backward: 128, Spill loads: 48
    # block_size, warp_size = 512, 8 # Number of registers used in Backward: 255, Spill loads: 54
    # block_size, warp_size = 256, 32 # Number of registers used in Backward: 64, Spill loads: 186
    # block_size, warp_size = 256, 16 # Number of registers used in Backward: 128, Spill loads: 48
    # block_size, warp_size = 128, 32 # Number of registers used in Backward: 64, Spill loads: 186
    # block_size, warp_size = 128, 16 # Number of registers used in Backward: 128, Spill loads: 48
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_three_qubit_block_backward_kernel[grid](
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, 
        theta_tensor, 
        gate_id_tensor, 
        smaller_target_qubit, 
        mid_target_qubit, 
        larger_target_qubit, 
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
