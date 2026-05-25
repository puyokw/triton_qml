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
from triton_qml.fusion_gate_2q_triton_kernel import (
    _apply_1q_gate_on_t1, _apply_1q_gate_on_t2, 
    _apply_1q_diag_gate_on_t1, _apply_1q_diag_gate_on_t2, 
)
from triton_qml.utils_autograd import get_block_and_warp_size

########################
# GPU device functions #
########################
@triton.jit
def _backward_1q_on_t1(
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
    U_00_r, U_00_i, U_01_r, U_01_i,
    U_10_r, U_10_i, U_11_r, U_11_i,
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
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_1q_gate_on_t1(
        psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_00_r, -grad_out_00_i, psi_00_r, psi_00_i) \
                    + _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_1q_gate_on_t1(
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U_00_r, -U_00_i, U_10_r, -U_10_i,
        U_01_r, -U_01_i, U_11_r, -U_11_i
    )
    
    return grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t1(
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
    U_00_real, U_00_imag, U_11_real, U_11_imag,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_1q_diag_gate_on_t1(
        psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_00_r, -grad_out_00_i, psi_00_r, psi_00_i) \
                    + _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_1q_diag_gate_on_t1(
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U_00_real, -U_00_imag, U_11_real, -U_11_imag
    )
    return grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _backward_1q_on_t2(
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
    U_00_r, U_00_i, U_01_r, U_01_i,
    U_10_r, U_10_i, U_11_r, U_11_i,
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
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_1q_gate_on_t2(
        psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_00_r, -grad_out_00_i, psi_00_r, psi_00_i) \
                    + _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_1q_gate_on_t2(
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U_00_r, -U_00_i, U_10_r, -U_10_i,
        U_01_r, -U_01_i, U_11_r, -U_11_i
    )
    return grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _backward_1q_diag_on_t2(
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
    U_00_real, U_00_imag, U_11_real, U_11_imag,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_1q_diag_gate_on_t2(
        psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_00_r, -grad_out_00_i, psi_00_r, psi_00_i) \
                    + _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_1q_diag_gate_on_t2(
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U_00_real, -U_00_imag, U_11_real, -U_11_imag
    )
    return grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real


@triton.jit
def _backward_controlled_1q_on_c2t1(
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_10_r, psi_10_i, psi_11_r, psi_11_i,
    U_00_r, U_00_i, U_01_r, U_01_i,
    U_10_r, U_10_i, U_11_r, U_11_i,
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
    psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_1q_gate(
        psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_1q_gate(
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U_00_r, -U_00_i, U_10_r, -U_10_i,
        U_01_r, -U_01_i, U_11_r, -U_11_i
    )    
    return grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _backward_controlled_1q_diag_on_c2t1(
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_10_r, psi_10_i, psi_11_r, psi_11_i,
    U_00_real, U_00_imag, U_11_real, U_11_imag,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_1q_diag_gate(
        psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = CU^dagger |grad_out> を計算
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_1q_diag_gate(
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U_00_real, -U_00_imag, U_11_real, -U_11_imag
    )
    return grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _backward_controlled_1q_on_c1t2(
    grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i,
    psi_01_r, psi_01_i, psi_11_r, psi_11_i,
    U_00_r, U_00_i, U_01_r, U_01_i,
    U_10_r, U_10_i, U_11_r, U_11_i,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
    dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    backward calculation of a single qubit gate acting on the larget target qubit
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi_01_r, psi_01_i, psi_11_r, psi_11_i = _apply_1q_gate(
        psi_01_r, psi_01_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
        dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i = _apply_1q_gate(
        grad_out_01_r, grad_out_01_i,grad_out_11_r, grad_out_11_i,
        U_00_r, -U_00_i, U_10_r, -U_10_i,
        U_01_r, -U_01_i, U_11_r, -U_11_i
    )
    return grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _backward_controlled_1q_diag_on_c1t2(
    grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i,
    psi_01_r, psi_01_i, psi_11_r, psi_11_i,
    U_00_real, U_00_imag, U_11_real, U_11_imag,
    dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    psi_01_r, psi_01_i, psi_11_r, psi_11_i = _apply_1q_diag_gate(
        psi_01_r, psi_01_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i = _apply_1q_diag_gate(
        grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i,
        U_00_real, -U_00_imag, U_11_real, -U_11_imag
    )
    return grad_out_01_r, grad_out_01_i, grad_out_11_r, grad_out_11_i, grad_theta_real


@triton.jit
def _backward_2q_pauli_rotation(
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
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
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_2q_pauli_rotation_gate(
        psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_03_r, dU_dtheta_03_i,
        dU_dtheta_11_r, dU_dtheta_11_i, dU_dtheta_12_r, dU_dtheta_12_i, 
        dU_dtheta_21_r, dU_dtheta_21_i, dU_dtheta_22_r, dU_dtheta_22_i, 
        dU_dtheta_30_r, dU_dtheta_30_i, dU_dtheta_33_r, dU_dtheta_33_i
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_00_r, -grad_out_00_i, psi_00_r, psi_00_i) \
                    + _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_2q_pauli_rotation_gate(
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U00_r, -U00_i, U30_r, -U30_i,
        U11_r, -U11_i, U21_r, -U21_i, 
        U12_r, -U12_i, U22_r, -U22_i, 
        U03_r, -U03_i, U33_r, -U33_i
    )
    return grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real


@triton.jit
def _backward_2q_diag(
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i,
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
    psi_00_r, psi_00_i, psi_01_r, psi_01_i, psi_10_r, psi_10_i, psi_11_r, psi_11_i = _apply_2q_diag_gate(
        psi_00_r, psi_00_i, psi_01_r, psi_01_i, 
        psi_10_r, psi_10_i, psi_11_r, psi_11_i,
        dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i, 
        dU_dtheta_22_r, dU_dtheta_22_i, dU_dtheta_33_r, dU_dtheta_33_i
    )
    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out_00_r, -grad_out_00_i, psi_00_r, psi_00_i) \
                    + _multiply_complex_numbers_real(grad_out_01_r, -grad_out_01_i, psi_01_r, psi_01_i) \
                    + _multiply_complex_numbers_real(grad_out_10_r, -grad_out_10_i, psi_10_r, psi_10_i) \
                    + _multiply_complex_numbers_real(grad_out_11_r, -grad_out_11_i, psi_11_r, psi_11_i)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i = _apply_2q_diag_gate(
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i,
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i,
        U00_r, -U00_i, U11_r, -U11_i, 
        U22_r, -U22_i, U33_r, -U33_i
    )
    return grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_2q_backward_device(
    psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
    grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
    grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
    current_gate_id, current_theta
):
    if current_gate_id==0: # rx on t1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t1(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
            U00_r, -U00_i, U10_r, -U10_i, 
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_1q_on_t1(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==1: # ry on t1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)                
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t1(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
            U00_r, -U00_i, U10_r, -U10_i, 
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_1q_on_t1(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==2: # rz on t1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_diag_gate_on_t1(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_1q_diag_on_t1(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U11_r, U11_i,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==3: # rx on t2
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t2(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
            U00_r, -U00_i, U10_r, -U10_i,
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_1q_on_t2(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==4: # ry on t2
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)                
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t2(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
            U00_r, -U00_i, U10_r, -U10_i,
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_1q_on_t2(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==5: # rz on t2
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_diag_gate_on_t2(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_1q_diag_on_t2(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U11_r, U11_i,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==6: # rxx
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
        dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
        dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
        dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag = _calculate_dU_dtheta_rxx(current_theta)
        # reload  U
        U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
        U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_2q_pauli_rotation_gate(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, -U00_i, U30_r, -U30_i,
            U11_r, -U11_i, U21_r, -U21_i, 
            U12_r, -U12_i, U22_r, -U22_i, 
            U03_r, -U03_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_2q_pauli_rotation(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, 
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
    elif current_gate_id==7: # ryy
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, \
        dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, \
        dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, \
        dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_ryy(current_theta)
        # reload  U
        U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
        U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_2q_pauli_rotation_gate(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, -U00_i, U30_r, -U30_i,
            U11_r, -U11_i, U21_r, -U21_i, 
            U12_r, -U12_i, U22_r, -U22_i, 
            U03_r, -U03_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_2q_pauli_rotation(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i,
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_03_real, dU_dtheta_03_imag, 
            dU_dtheta_11_real, dU_dtheta_11_imag, dU_dtheta_12_real, dU_dtheta_12_imag, 
            dU_dtheta_21_real, dU_dtheta_21_imag, dU_dtheta_22_real, dU_dtheta_22_imag, 
            dU_dtheta_30_real, dU_dtheta_30_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
    else: #if current_gate_id==8: # rzz
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, \
        dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag  = _calculate_dU_dtheta_rzz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i  = _apply_2q_diag_gate(
            psi00_r, psi00_i, psi01_r, psi01_i, 
            psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, -U00_i, U11_r, -U11_i, 
            U22_r, -U22_i, U33_r, -U33_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _backward_2q_diag(
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag, 
            dU_dtheta_22_real, dU_dtheta_22_imag, dU_dtheta_33_real, dU_dtheta_33_imag
        )
    return psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, \
           grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
           grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real

################
# main kernels #
################

@triton.jit
def _n_1q2q_pauli_rotation_sequence_on_2q_backward_kernel(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    gate_id_ptr, 
    smaller_target_qubit_t1, 
    larger_target_qubit_t2, 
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
    low_part = in_batch_idx & ((1 << smaller_target_qubit_t1) - 1)
    high_part = in_batch_idx >> (larger_target_qubit_t2 - 1)
    mid_part = (in_batch_idx & ((1 << (larger_target_qubit_t2 - 1)) - 1)) >> smaller_target_qubit_t1
    idx00_in_batch = low_part | (mid_part << (smaller_target_qubit_t1+1)) | (high_part << (larger_target_qubit_t2+1))

    state_vec_dim = 1 << n_qubits
    idx00 = batch_idx * state_vec_dim + idx00_in_batch
    idx01 = idx00 | (1 << smaller_target_qubit_t1)
    idx10 = idx00 | (1 << larger_target_qubit_t2)
    idx11 = idx01 | (1 << larger_target_qubit_t2)

    psi00_ptr = final_state_vec_ptr + 2 * idx00
    psi01_ptr = final_state_vec_ptr + 2 * idx01
    psi10_ptr = final_state_vec_ptr + 2 * idx10
    psi11_ptr = final_state_vec_ptr + 2 * idx11
    psi00_r, psi00_i = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_r, psi01_i = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_r, psi10_i = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_r, psi11_i = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

    grad_output_ptr00_ptr = grad_output_ptr + 2* idx00
    grad_output_ptr01_ptr = grad_output_ptr + 2* idx01
    grad_output_ptr10_ptr = grad_output_ptr + 2* idx10
    grad_output_ptr11_ptr = grad_output_ptr + 2* idx11
    grad_out_00_r, grad_out_00_i = tl.load(grad_output_ptr00_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr00_ptr + 1, mask=mask, other=0.0)
    grad_out_01_r, grad_out_01_i = tl.load(grad_output_ptr01_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr01_ptr + 1, mask=mask, other=0.0)
    grad_out_10_r, grad_out_10_i = tl.load(grad_output_ptr10_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr10_ptr + 1, mask=mask, other=0.0)
    grad_out_11_r, grad_out_11_i = tl.load(grad_output_ptr11_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr11_ptr + 1, mask=mask, other=0.0)

    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_gate_id = tl.load(gate_id_ptr + gate_idx)
        # grad_theta_real = tl.arange(0, BLOCK_SIZE) + 0.0
        psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, \
        grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, \
        grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_2q_backward_device(
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
            grad_out_00_r, grad_out_00_i, grad_out_01_r, grad_out_01_i, 
            grad_out_10_r, grad_out_10_i, grad_out_11_r, grad_out_11_i, 
            current_gate_id, current_theta
        )
        # current_grad_params_theta_ptr = grad_params_theta_ptr + theta_offset + is_batched_int * batch_idx
        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out00_ptr = grad_state_vec_ptr + 2 * idx00
    out01_ptr = grad_state_vec_ptr + 2 * idx01
    out10_ptr = grad_state_vec_ptr + 2 * idx10
    out11_ptr = grad_state_vec_ptr + 2 * idx11
    tl.store(out00_ptr,     grad_out_00_r, mask=mask)
    tl.store(out00_ptr + 1, grad_out_00_i, mask=mask)
    tl.store(out01_ptr,     grad_out_01_r, mask=mask)
    tl.store(out01_ptr + 1, grad_out_01_i, mask=mask)
    tl.store(out10_ptr,     grad_out_10_r, mask=mask)
    tl.store(out10_ptr + 1, grad_out_10_i, mask=mask)
    tl.store(out11_ptr,     grad_out_11_r, mask=mask)
    tl.store(out11_ptr + 1, grad_out_11_i, mask=mask)


def get_n_1q2q_pauli_rotation_gate_sequence_on_2q_backward(
        final_state_vec: torch.Tensor, grad_output: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        larger_target_qubit: int 
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-2)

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
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)

    output_grad_params_theta = torch.zeros( (n_gates, batch_size, ), device=final_state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)
    # stride_grad_params = output_grad_params_theta.stride(0)

    block_size, warp_size = get_block_and_warp_size(n_qubits)
    # (512, 8) or (256,4)
    #block_size = 1024
    #warp_size = 16
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _n_1q2q_pauli_rotation_sequence_on_2q_backward_kernel[grid](
        final_state_vec_fp, # input, state_vec
        grad_output_fp, # input, adjoint state
        output_grad_state_vec_fp, # output, adjoint state
        output_grad_params_theta_fp, # output, params
        theta_tensor, 
        gate_id_tensor, 
        smaller_target_qubit, 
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
    # with open(f'triton_PTX_{n_gates}gates_v2.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, output_grad_params_theta



'''
_n_1q2q_pauli_rotation_sequence_on_2q_backward_kernel
    gate_id
    t1 (小さい方のQubit) への1Qゲート
        0: Rx on t1
        1: Ry on t1
        2: Rz on t1
    t2 (大きい方のQubit) への1Qゲート
        3: Rx on t2
        4: Ry on t2
        5: Rz on t2
    2Q パウリ回転ゲート (t1, t2両方)
        6: Rxx
        7: Ryy
        8: Rzz

    gate_id
     9: cnot(t1,t2)
    10: cnot(t2,t1)
    11: cz(t1,t2) and cz(t2,t1)
    gate_id:
    12: crx(c1t2), c1<t2
    13: crx(c2t1), c2>t1
    14: cry(c1t2), c1<t2
    15: cry(c2t1), c2>t1
    16: crz(c1t2), c1<t2
    17: crz(c2t1), c2>t1 
    未実装: (cphase, ch)
'''
@triton.jit
def _fused_two_qubit_block_backward_kernel(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    output_adj_state_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    gate_id_ptr, 
    smaller_target_qubit_t1, 
    larger_target_qubit_t2, 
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
    low_part = in_batch_idx & ((1 << smaller_target_qubit_t1) - 1)
    high_part = in_batch_idx >> (larger_target_qubit_t2 - 1)
    mid_part = (in_batch_idx & ((1 << (larger_target_qubit_t2 - 1)) - 1)) >> smaller_target_qubit_t1
    idx00_in_batch = low_part | (mid_part << (smaller_target_qubit_t1+1)) | (high_part << (larger_target_qubit_t2+1))

    state_vec_dim = 1 << n_qubits
    idx00 = batch_idx * state_vec_dim + idx00_in_batch
    idx01 = idx00 | (1 << smaller_target_qubit_t1)
    idx10 = idx00 | (1 << larger_target_qubit_t2)
    idx11 = idx01 | (1 << larger_target_qubit_t2)

    psi00_ptr = final_state_vec_ptr + 2 * idx00
    psi01_ptr = final_state_vec_ptr + 2 * idx01
    psi10_ptr = final_state_vec_ptr + 2 * idx10
    psi11_ptr = final_state_vec_ptr + 2 * idx11
    psi00_r, psi00_i = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_r, psi01_i = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_r, psi10_i = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_r, psi11_i = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

    final_adj_state00_ptr = final_adj_state_ptr + 2* idx00
    final_adj_state01_ptr = final_adj_state_ptr + 2* idx01
    final_adj_state10_ptr = final_adj_state_ptr + 2* idx10
    final_adj_state11_ptr = final_adj_state_ptr + 2* idx11
    adj00_r, adj00_i = tl.load(final_adj_state00_ptr, mask=mask, other=0.0), tl.load(final_adj_state00_ptr + 1, mask=mask, other=0.0)
    adj01_r, adj01_i = tl.load(final_adj_state01_ptr, mask=mask, other=0.0), tl.load(final_adj_state01_ptr + 1, mask=mask, other=0.0)
    adj10_r, adj10_i = tl.load(final_adj_state10_ptr, mask=mask, other=0.0), tl.load(final_adj_state10_ptr + 1, mask=mask, other=0.0)
    adj11_r, adj11_i = tl.load(final_adj_state11_ptr, mask=mask, other=0.0), tl.load(final_adj_state11_ptr + 1, mask=mask, other=0.0)

    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_gate_id = tl.load(gate_id_ptr + gate_idx)
        
        if current_gate_id<=8:
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, \
            adj00_r, adj00_i, adj01_r, adj01_i, adj10_r, adj10_i, adj11_r, adj11_i, \
            grad_theta_real = _n_1q2q_pauli_rotation_sequence_on_2q_backward_device(
                psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
                adj00_r, adj00_i, adj01_r, adj01_i, adj10_r, adj10_i, adj11_r, adj11_i, 
                current_gate_id, current_theta
            )
        elif current_gate_id==12: # crx(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged, but are required for calculating gradients
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
            dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rx(current_theta)
            # load  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi01_r, psi01_i, psi11_r, psi11_i = _apply_1q_gate(
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            adj01_r, adj01_i, adj11_r, adj11_i, grad_theta_real = _backward_controlled_1q_on_c1t2(
                adj01_r, adj01_i, adj11_r, adj11_i,
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i,
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
            )
        elif current_gate_id==13: # cry(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged
            # Applying RY on (psi01, psi11)
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
            dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_ry(current_theta)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi01_r, psi01_i, psi11_r, psi11_i = _apply_1q_gate(
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            adj01_r, adj01_i, adj11_r, adj11_i, grad_theta_real = _backward_controlled_1q_on_c1t2(
                adj01_r, adj01_i, adj11_r, adj11_i,
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i,
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
            )
        elif current_gate_id==14: # crz(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged, but required for calculating gradients
            # rz on (psi01, psi11)
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rz_vec(current_theta)
            # load  U
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi01_r, psi01_i, psi11_r, psi11_i = _apply_1q_diag_gate(
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            adj01_r, adj01_i, adj11_r, adj11_i, grad_theta_real = _backward_controlled_1q_diag_on_c1t2(
                adj01_r, adj01_i, adj11_r, adj11_i,
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
            )
        elif current_gate_id==15: # crx(c2,t1) where c2>t1
            # c2t1
            # psi00 and psi01 are unchanged, but are required for calculating gradients
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
            dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rx(current_theta)
            # load  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate(
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            adj10_r, adj10_i, adj11_r, adj11_i, grad_theta_real = _backward_controlled_1q_on_c2t1(
                adj10_r, adj10_i, adj11_r, adj11_i,
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i,
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
            )
        elif current_gate_id==16: # cry(c2,t1) where c2>t1
            # psi00 and psi01 are unchanged
            # Applying Ry on (psi10, psi11)
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i, \
            dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_ry(current_theta)
            # load  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate(
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, -U00_i, U10_r, -U10_i, 
                U01_r, -U01_i, U11_r, -U11_i
            )
            adj10_r, adj10_i, adj11_r, adj11_i, grad_theta_real = _backward_controlled_1q_on_c2t1(
                adj10_r, adj10_i, adj11_r, adj11_i,
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i,
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_01_r, dU_dtheta_01_i,
                dU_dtheta_10_r, dU_dtheta_10_i, dU_dtheta_11_r, dU_dtheta_11_i
            )
        elif current_gate_id==17: # crz(c2,t1) where c2>t1
            # psi00 and psi10 are unchanged, but required for calculating gradients
            # rz on (psi10, psi11)
            # load dU/dtheta
            dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i  = _calculate_dU_dtheta_rz_vec(current_theta)
            # load  U
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_diag_gate(
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, -U00_i, U11_r, -U11_i
            )
            adj10_r, adj10_i, adj11_r, adj11_i, grad_theta_real = _backward_controlled_1q_diag_on_c2t1(
                adj10_r, adj10_i, adj11_r, adj11_i,
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, U00_i, U11_r, U11_i,
                dU_dtheta_00_r, dU_dtheta_00_i, dU_dtheta_11_r, dU_dtheta_11_i
            )
        elif current_gate_id==18: # cp(t1,t2)
            # cos(t)+isin(t) => -sin(t)+icos(t)
            c = tl.cos(current_theta)
            s = tl.sin(current_theta)
            # U^dagger |psi>
            psi11_r, psi11_i = _multiply_complex_numbers(psi11_r, psi11_i, c, -s)
            # grad_theta = Re(<grad_out | dU/dtheta |psi>)
            # dU_dtheta_11_r, dU_dtheta_11_i = -s, c
            tmp_psi11_r, tmp_psi11_i = _multiply_complex_numbers(-s, c, psi11_r, psi11_i)
            grad_theta_real = _multiply_complex_numbers_real(adj11_r, -adj11_i, tmp_psi11_r, tmp_psi11_i)
            # U^dagger |adj>
            adj11_r, adj11_i = _multiply_complex_numbers(adj11_r, adj11_i, c, -s)
        elif current_gate_id==100: # X(t1) where t1<t2
            psi00_r, psi00_i, psi01_r, psi01_i = psi01_r, psi01_i, psi00_r, psi00_i
            psi10_r, psi10_i, psi11_r, psi11_i = psi11_r, psi11_i, psi10_r, psi10_i
            adj00_r, adj00_i, adj01_r, adj01_i = adj01_r, adj01_i, adj00_r, adj00_i
            adj10_r, adj10_i, adj11_r, adj11_i = adj11_r, adj11_i, adj10_r, adj10_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==101: # Y(t1) where t1<t2
            psi00_r, psi00_i, psi01_r, psi01_i = psi01_i, -psi01_r, -psi00_i, psi00_r
            psi10_r, psi10_i, psi11_r, psi11_i = psi11_i, -psi11_r, -psi10_i, psi10_r
            adj00_r, adj00_i, adj01_r, adj01_i = adj01_i, -adj01_r, -adj00_i, adj00_r
            adj10_r, adj10_i, adj11_r, adj11_i = adj11_i, -adj11_r, -adj10_i, adj10_r 
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==102: # Z(t1) where t1<t2
            psi01_r, psi01_i = -psi01_r, -psi01_i
            psi11_r, psi11_i = -psi11_r, -psi11_i
            adj01_r, adj01_i = -adj01_r, -adj01_i
            adj11_r, adj11_i = -adj11_r, -adj11_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==103: # S(t1), U^dagger=S^dagger
            psi01_r, psi01_i = psi01_i, -psi01_r
            psi11_r, psi11_i = psi11_i, -psi11_r
            adj01_r, adj01_i = adj01_i, -adj01_r
            adj11_r, adj11_i = adj11_i, -adj11_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==104: # Sdag(t1), U^dagger=S
            psi01_r, psi01_i = -psi01_i, psi01_r
            psi11_r, psi11_i = -psi11_i, psi11_r
            adj01_r, adj01_i = -adj01_i, adj01_r
            adj11_r, adj11_i = -adj11_i, adj11_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==105: # T(t1), U^dagger = T^dagger 
            INV_SQRT2 = 0.7071067811865475
            psi01_r, psi01_i = INV_SQRT2*( psi01_r+psi01_i), INV_SQRT2*(-psi01_r+psi01_i)
            psi11_r, psi11_i = INV_SQRT2*( psi11_r+psi11_i), INV_SQRT2*(-psi11_r+psi11_i)
            adj01_r, adj01_i = INV_SQRT2*( adj01_r+adj01_i), INV_SQRT2*(-adj01_r+adj01_i)
            adj11_r, adj11_i = INV_SQRT2*( adj11_r+adj11_i), INV_SQRT2*(-adj11_r+adj11_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==106: # Tdag(t1), U^dagger = T
            INV_SQRT2 = 0.7071067811865475
            psi01_r, psi01_i = INV_SQRT2*(psi01_r-psi01_i), INV_SQRT2*(psi01_r+psi01_i)
            psi11_r, psi11_i = INV_SQRT2*(psi11_r-psi11_i), INV_SQRT2*(psi11_r+psi11_i)
            adj01_r, adj01_i = INV_SQRT2*(adj01_r-adj01_i), INV_SQRT2*(adj01_r+adj01_i)
            adj11_r, adj11_i = INV_SQRT2*(adj11_r-adj11_i), INV_SQRT2*(adj11_r+adj11_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==107: # H(t1) where t1<t2
            INV_SQRT2 = 0.7071067811865475
            psi00_r, psi01_r = INV_SQRT2*(psi00_r+psi01_r), INV_SQRT2*(psi00_r-psi01_r)
            psi00_i, psi01_i = INV_SQRT2*(psi00_i+psi01_i), INV_SQRT2*(psi00_i-psi01_i)
            psi10_r, psi11_r = INV_SQRT2*(psi10_r+psi11_r), INV_SQRT2*(psi10_r-psi11_r)
            psi10_i, psi11_i = INV_SQRT2*(psi10_i+psi11_i), INV_SQRT2*(psi10_i-psi11_i)
            adj00_r, adj01_r = INV_SQRT2*(adj00_r+adj01_r), INV_SQRT2*(adj00_r-adj01_r)
            adj00_i, adj01_i = INV_SQRT2*(adj00_i+adj01_i), INV_SQRT2*(adj00_i-adj01_i)
            adj10_r, adj11_r = INV_SQRT2*(adj10_r+adj11_r), INV_SQRT2*(adj10_r-adj11_r)
            adj10_i, adj11_i = INV_SQRT2*(adj10_i+adj11_i), INV_SQRT2*(adj10_i-adj11_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==108: # sqrtX(t1), U^dagger=sqrtXdag
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t1(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            adj00_r, adj00_i, adj01_r, adj01_i, adj10_r, adj10_i, adj11_r, adj11_i = _apply_1q_gate_on_t1(
                adj00_r, adj00_i, adj01_r, adj01_i, 
                adj10_r, adj10_i, adj11_r, adj11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==109: # sqrtXdag(t1), U^dagger = sqrtX
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t1(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            adj00_r, adj00_i, adj01_r, adj01_i, adj10_r, adj10_i, adj11_r, adj11_i = _apply_1q_gate_on_t1(
                adj00_r, adj00_i, adj01_r, adj01_i, 
                adj10_r, adj10_i, adj11_r, adj11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==110: # X(t2) where t2>t1
            psi00_r, psi00_i, psi10_r, psi10_i = psi10_r, psi10_i, psi00_r, psi00_i
            psi01_r, psi01_i, psi11_r, psi11_i = psi11_r, psi11_i, psi01_r, psi01_i
            adj00_r, adj00_i, adj10_r, adj10_i = adj10_r, adj10_i, adj00_r, adj00_i
            adj01_r, adj01_i, adj11_r, adj11_i = adj11_r, adj11_i, adj01_r, adj01_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==111: # Y(t2) where t2>t1
            psi00_r, psi00_i, psi10_r, psi10_i = psi10_i, -psi10_r, -psi00_i, psi00_r
            psi01_r, psi01_i, psi11_r, psi11_i = psi11_i, -psi11_r, -psi01_i, psi01_r
            adj00_r, adj00_i, adj10_r, adj10_i = adj10_i, -adj10_r, -adj00_i, adj00_r
            adj01_r, adj01_i, adj11_r, adj11_i = adj11_i, -adj11_r, -adj01_i, adj01_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==112: # Z(t2) where t2
            psi10_r, psi10_i = -psi10_r, -psi10_i
            psi11_r, psi11_i = -psi11_r, -psi11_i
            adj10_r, adj10_i = -adj10_r, -adj10_i
            adj11_r, adj11_i = -adj11_r, -adj11_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==113: # S(t2), U^dagger = Sdag
            psi10_r, psi10_i = psi10_i, -psi10_r
            psi11_r, psi11_i = psi11_i, -psi11_r
            adj10_r, adj10_i = adj10_i, -adj10_r
            adj11_r, adj11_i = adj11_i, -adj11_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==114: # Sdag(t2), U^dagger = S
            psi10_r, psi10_i = -psi10_i, psi10_r
            psi11_r, psi11_i = -psi11_i, psi11_r
            adj10_r, adj10_i = -adj10_i, adj10_r
            adj11_r, adj11_i = -adj11_i, adj11_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==115: # T(t2), U^dagger=Tdag
            INV_SQRT2 = 0.7071067811865475
            psi10_r, psi10_i = INV_SQRT2*( psi10_r+psi10_i), INV_SQRT2*(-psi10_r+psi10_i)
            psi11_r, psi11_i = INV_SQRT2*( psi11_r+psi11_i), INV_SQRT2*(-psi11_r+psi11_i)
            adj10_r, adj10_i = INV_SQRT2*( adj10_r+adj10_i), INV_SQRT2*(-adj10_r+adj10_i)
            adj11_r, adj11_i = INV_SQRT2*( adj11_r+adj11_i), INV_SQRT2*(-adj11_r+adj11_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==116: # Tdag(t2), U^dagger=T
            INV_SQRT2 = 0.7071067811865475
            psi10_r, psi10_i = INV_SQRT2*(psi10_r-psi10_i), INV_SQRT2*(psi10_r+psi10_i)
            psi11_r, psi11_i = INV_SQRT2*(psi11_r-psi11_i), INV_SQRT2*(psi11_r+psi11_i)
            adj10_r, adj10_i = INV_SQRT2*(adj10_r-adj10_i), INV_SQRT2*(adj10_r+adj10_i)
            adj11_r, adj11_i = INV_SQRT2*(adj11_r-adj11_i), INV_SQRT2*(adj11_r+adj11_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==117: # H(t2)
            INV_SQRT2 = 0.7071067811865475
            psi00_r, psi10_r = INV_SQRT2*(psi00_r+psi10_r), INV_SQRT2*(psi00_r-psi10_r)
            psi00_i, psi10_i = INV_SQRT2*(psi00_i+psi10_i), INV_SQRT2*(psi00_i-psi10_i)
            psi01_r, psi11_r = INV_SQRT2*(psi01_r+psi11_r), INV_SQRT2*(psi01_r-psi11_r)
            psi01_i, psi11_i = INV_SQRT2*(psi01_i+psi11_i), INV_SQRT2*(psi01_i-psi11_i)
            adj00_r, adj10_r = INV_SQRT2*(adj00_r+adj10_r), INV_SQRT2*(adj00_r-adj10_r)
            adj00_i, adj10_i = INV_SQRT2*(adj00_i+adj10_i), INV_SQRT2*(adj00_i-adj10_i)
            adj01_r, adj11_r = INV_SQRT2*(adj01_r+adj11_r), INV_SQRT2*(adj01_r-adj11_r)
            adj01_i, adj11_i = INV_SQRT2*(adj01_i+adj11_i), INV_SQRT2*(adj01_i-adj11_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==118: # sqrtX(t2), U^dagger=sqrtXdag
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t2(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            adj00_r, adj00_i, adj01_r, adj01_i, adj10_r, adj10_i, adj11_r, adj11_i = _apply_1q_gate_on_t2(
                adj00_r, adj00_i, adj01_r, adj01_i, 
                adj10_r, adj10_i, adj11_r, adj11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==119: # sqrtXdag(t2), U^dagger=sqrtX
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t2(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            adj00_r, adj00_i, adj01_r, adj01_i, adj10_r, adj10_i, adj11_r, adj11_i = _apply_1q_gate_on_t2(
                adj00_r, adj00_i, adj01_r, adj01_i, 
                adj10_r, adj10_i, adj11_r, adj11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==120:# cnot(c,t) where c<t
            # swap 01 and 11
            psi01_r, psi01_i, psi11_r, psi11_i = psi11_r, psi11_i, psi01_r, psi01_i
            adj01_r, adj01_i, adj11_r, adj11_i = adj11_r, adj11_i, adj01_r, adj01_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==121: # cnot(c,t) where c>t
            # swap 10 and 11
            psi10_r, psi10_i, psi11_r, psi11_i = psi11_r, psi11_i, psi10_r, psi10_i
            adj10_r, adj10_i, adj11_r, adj11_i = adj11_r, adj11_i, adj10_r, adj10_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        elif current_gate_id==122: # cz(c,t)
            psi11_r, psi11_i = -psi11_r, -psi11_i
            adj11_r, adj11_i = -adj11_r, -adj11_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable
        else: # if current_gate_id==123: # swap(t1,t2)
            psi01_r, psi01_i, psi10_r, psi10_i = psi10_r, psi10_i, psi01_r, psi01_i
            adj01_r, adj01_i, adj10_r, adj10_i = adj10_r, adj10_i, adj01_r, adj01_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out00_ptr = output_adj_state_ptr + 2 * idx00
    out01_ptr = output_adj_state_ptr + 2 * idx01
    out10_ptr = output_adj_state_ptr + 2 * idx10
    out11_ptr = output_adj_state_ptr + 2 * idx11
    tl.store(out00_ptr,     adj00_r, mask=mask)
    tl.store(out00_ptr + 1, adj00_i, mask=mask)
    tl.store(out01_ptr,     adj01_r, mask=mask)
    tl.store(out01_ptr + 1, adj01_i, mask=mask)
    tl.store(out10_ptr,     adj10_r, mask=mask)
    tl.store(out10_ptr + 1, adj10_i, mask=mask)
    tl.store(out11_ptr,     adj11_r, mask=mask)
    tl.store(out11_ptr + 1, adj11_i, mask=mask)


def get_fused_two_qubit_block_backward_triton(
        final_state_vec: torch.Tensor, grad_output: torch.Tensor,
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        larger_target_qubit: int
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-2)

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
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_two_qubit_block_backward_kernel[grid](
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, 
        theta_tensor, 
        gate_id_tensor, 
        smaller_target_qubit, 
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
    # with open('triton_PTX_new_v2.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, output_grad_params_theta

