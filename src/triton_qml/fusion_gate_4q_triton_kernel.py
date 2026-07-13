import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import _apply_1q_gate, _apply_1q_diag_gate
from triton_qml.utils_kernel import (
    _multiply_complex_numbers, _insert_zero, 
    _create_Rx_matrix, _create_Ry_matrix, _create_Rz_diag_vec, 
    _create_Rxx_matrix, _create_Ryy_matrix, _create_Rzz_diag_vec, 
    _create_sqrtX_matrix, _create_sqrtXdag_matrix, 
    _apply_2q_pauli_rotation_gate, _apply_2q_diag_gate
)
from triton_qml.utils_autograd import get_block_and_warp_size
from triton_qml.fusion_gate_3q_triton_kernel import (
    _apply_1q_gate_on_t0_for_3q, _apply_1q_gate_on_t1_for_3q, _apply_1q_gate_on_t2_for_3q, 
    _apply_1q_diag_gate_on_t0_for_3q, _apply_1q_diag_gate_on_t1_for_3q, _apply_1q_diag_gate_on_t2_for_3q, 
    _apply_2q_pauli_rotation_on_t0t1_for_3q, _apply_2q_pauli_rotation_on_t1t2_for_3q, _apply_2q_pauli_rotation_on_t0t2_for_3q, 
    _apply_2q_diag_on_t0t1_for_3q, _apply_2q_diag_on_t1t2_for_3q, _apply_2q_diag_on_t0t2_for_3q
)

@triton.jit
def _insert_zeros_4q(idx, t0, t1, t2, t3):
    """
    バッチ内のオフセットインデックスに対し、
    指定されたターゲット位置(to0, t1, t2, t3)に '0' を挿入して拡張したインデックスを返す。
    ただし、t0 < t1 < t2 < t3
    """
    idx = _insert_zero(idx, t0)
    idx = _insert_zero(idx, t1)
    idx = _insert_zero(idx, t2)
    idx = _insert_zero(idx, t3)
    return idx

############### t のインデックを0-base にする ################
# t0 < t1 < t2 < t3
# =================================================================
# t0 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t0_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate_on_t0_for_3q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t0_for_3q(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

# t1 用の対角ゲートラッパー
# =================================================================
# t1 にdiagonal 1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_diag_gate_on_t0_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate_on_t0_for_3q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate_on_t0_for_3q(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

# =================================================================
# t2 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t1_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate_on_t1_for_3q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t1_for_3q(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


# t2 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t1_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate_on_t1_for_3q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate_on_t1_for_3q(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

# =================================================================
# t3 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t2_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate_on_t2_for_3q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate_on_t2_for_3q(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )

    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

# t3 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t2_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate_on_t2_for_3q(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i,
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate_on_t2_for_3q(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i,
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


# =================================================================
# t4 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t3_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi1000_r, psi1000_i = _apply_1q_gate(psi0000_r, psi0000_i, psi1000_r, psi1000_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_gate(psi0001_r, psi0001_i, psi1001_r, psi1001_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_gate(psi0010_r, psi0010_i, psi1010_r, psi1010_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_gate(psi0011_r, psi0011_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_gate(psi0100_r, psi0100_i, psi1100_r, psi1100_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_gate(psi0101_r, psi0101_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_gate(psi0110_r, psi0110_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)

    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

# t4 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t3_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi0000_r, psi0000_i, psi1000_r, psi1000_i = _apply_1q_diag_gate( psi0000_r, psi0000_i, psi1000_r, psi1000_i, U00_r, U00_i, U11_r, U11_i)
    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_diag_gate( psi0001_r, psi0001_i, psi1001_r, psi1001_i, U00_r, U00_i, U11_r, U11_i)
    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_diag_gate( psi0010_r, psi0010_i, psi1010_r, psi1010_i, U00_r, U00_i, U11_r, U11_i)
    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_diag_gate( psi0011_r, psi0011_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_diag_gate( psi0100_r, psi0100_i, psi1100_r, psi1100_i, U00_r, U00_i, U11_r, U11_i)
    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_diag_gate( psi0101_r, psi0101_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_diag_gate( psi0110_r, psi0110_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate( psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)

    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_2q_pauli_rotation_on_t0t1_for_4q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i = _apply_2q_pauli_rotation_gate(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_2q_pauli_rotation_gate(
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_2q_pauli_rotation_gate(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_pauli_rotation_gate(
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t0t2_for_4q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i = _apply_2q_pauli_rotation_gate(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_2q_pauli_rotation_gate(
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_2q_pauli_rotation_gate(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_pauli_rotation_gate(
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t0t3_for_4q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i = _apply_2q_pauli_rotation_gate(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_2q_pauli_rotation_gate(
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_2q_pauli_rotation_gate(
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_pauli_rotation_gate(
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t1t2_for_4q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0010_r, psi0010_i, \
    psi0100_r, psi0100_i, psi0110_r, psi0110_i = _apply_2q_pauli_rotation_gate(
        psi0000_r, psi0000_i, psi0010_r, psi0010_i, 
        psi0100_r, psi0100_i, psi0110_r, psi0110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0001_r, psi0001_i, psi0011_r, psi0011_i, \
    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_2q_pauli_rotation_gate(
        psi0001_r, psi0001_i, psi0011_r, psi0011_i, 
        psi0101_r, psi0101_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi1000_r, psi1000_i, psi1010_r, psi1010_i, \
    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_2q_pauli_rotation_gate(
        psi1000_r, psi1000_i, psi1010_r, psi1010_i, 
        psi1100_r, psi1100_i, psi1110_r, psi1110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi1001_r, psi1001_i, psi1011_r, psi1011_i, \
    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_2q_pauli_rotation_gate(
        psi1001_r, psi1001_i, psi1011_r, psi1011_i, 
        psi1101_r, psi1101_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t1t3_for_4q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0010_r, psi0010_i, \
    psi1000_r, psi1000_i, psi1010_r, psi1010_i = _apply_2q_pauli_rotation_gate(
        psi0000_r, psi0000_i, psi0010_r, psi0010_i, 
        psi1000_r, psi1000_i, psi1010_r, psi1010_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0001_r, psi0001_i, psi0011_r, psi0011_i, \
    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_2q_pauli_rotation_gate(
        psi0001_r, psi0001_i, psi0011_r, psi0011_i, 
        psi1001_r, psi1001_i, psi1011_r, psi1011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0100_r, psi0100_i, psi0110_r, psi0110_i, \
    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_2q_pauli_rotation_gate(
        psi0100_r, psi0100_i, psi0110_r, psi0110_i, 
        psi1100_r, psi1100_i, psi1110_r, psi1110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0101_r, psi0101_i, psi0111_r, psi0111_i, \
    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_2q_pauli_rotation_gate(
        psi0101_r, psi0101_i, psi0111_r, psi0111_i, 
        psi1101_r, psi1101_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t2t3_for_4q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0100_r, psi0100_i, \
    psi1000_r, psi1000_i, psi1100_r, psi1100_i = _apply_2q_pauli_rotation_gate(
        psi0000_r, psi0000_i, psi0100_r, psi0100_i, 
        psi1000_r, psi1000_i, psi1100_r, psi1100_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0001_r, psi0001_i, psi0101_r, psi0101_i, \
    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_2q_pauli_rotation_gate(
        psi0001_r, psi0001_i, psi0101_r, psi0101_i, 
        psi1001_r, psi1001_i, psi1101_r, psi1101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0010_r, psi0010_i, psi0110_r, psi0110_i, \
    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_2q_pauli_rotation_gate(
        psi0010_r, psi0010_i, psi0110_r, psi0110_i, 
        psi1010_r, psi1010_i, psi1110_r, psi1110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi0011_r, psi0011_i, psi0111_r, psi0111_i, \
    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_2q_pauli_rotation_gate(
        psi0011_r, psi0011_i, psi0111_r, psi0111_i, 
        psi1011_r, psi1011_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_2q_diag_on_t0t1_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0010_r, psi0010_i, psi0011_r, psi0011_i = _apply_2q_diag_gate(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_2q_diag_gate(
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_2q_diag_gate(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_diag_gate(
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i

@triton.jit
def _apply_2q_diag_on_t0t2_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi0100_r, psi0100_i, psi0101_r, psi0101_i = _apply_2q_diag_gate(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_2q_diag_gate(
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, 
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_2q_diag_gate(
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_diag_gate(
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_2q_diag_on_t0t3_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
    psi1000_r, psi1000_i, psi1001_r, psi1001_i = _apply_2q_diag_gate(
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_2q_diag_gate(
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, 
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_2q_diag_gate(
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_diag_gate(
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
        psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_2q_diag_on_t1t2_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0010_r, psi0010_i, \
    psi0100_r, psi0100_i, psi0110_r, psi0110_i = _apply_2q_diag_gate(
        psi0000_r, psi0000_i, psi0010_r, psi0010_i, 
        psi0100_r, psi0100_i, psi0110_r, psi0110_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0001_r, psi0001_i, psi0011_r, psi0011_i, \
    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_2q_diag_gate(
        psi0001_r, psi0001_i, psi0011_r, psi0011_i, 
        psi0101_r, psi0101_i, psi0111_r, psi0111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi1000_r, psi1000_i, psi1010_r, psi1010_i, \
    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_2q_diag_gate(
        psi1000_r, psi1000_i, psi1010_r, psi1010_i, 
        psi1100_r, psi1100_i, psi1110_r, psi1110_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi1001_r, psi1001_i, psi1011_r, psi1011_i, \
    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_2q_diag_gate(
        psi1001_r, psi1001_i, psi1011_r, psi1011_i, 
        psi1101_r, psi1101_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_2q_diag_on_t1t3_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0010_r, psi0010_i, \
    psi1000_r, psi1000_i, psi1010_r, psi1010_i = _apply_2q_diag_gate(
        psi0000_r, psi0000_i, psi0010_r, psi0010_i, 
        psi1000_r, psi1000_i, psi1010_r, psi1010_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0001_r, psi0001_i, psi0011_r, psi0011_i, \
    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_2q_diag_gate(
        psi0001_r, psi0001_i, psi0011_r, psi0011_i, 
        psi1001_r, psi1001_i, psi1011_r, psi1011_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0100_r, psi0100_i, psi0110_r, psi0110_i, \
    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_2q_diag_gate(
        psi0100_r, psi0100_i, psi0110_r, psi0110_i, 
        psi1100_r, psi1100_i, psi1110_r, psi1110_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0101_r, psi0101_i, psi0111_r, psi0111_i, \
    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_2q_diag_gate(
        psi0101_r, psi0101_i, psi0111_r, psi0111_i, 
        psi1101_r, psi1101_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_2q_diag_on_t2t3_for_4q(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi0000_r, psi0000_i, psi0100_r, psi0100_i, \
    psi1000_r, psi1000_i, psi1100_r, psi1100_i = _apply_2q_diag_gate(
        psi0000_r, psi0000_i, psi0100_r, psi0100_i, 
        psi1000_r, psi1000_i, psi1100_r, psi1100_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0001_r, psi0001_i, psi0101_r, psi0101_i, \
    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_2q_diag_gate(
        psi0001_r, psi0001_i, psi0101_r, psi0101_i, 
        psi1001_r, psi1001_i, psi1101_r, psi1101_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0010_r, psi0010_i, psi0110_r, psi0110_i, \
    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_2q_diag_gate(
        psi0010_r, psi0010_i, psi0110_r, psi0110_i, 
        psi1010_r, psi1010_i, psi1110_r, psi1110_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi0011_r, psi0011_i, psi0111_r, psi0111_i, \
    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_2q_diag_gate(
        psi0011_r, psi0011_i, psi0111_r, psi0111_i, 
        psi1011_r, psi1011_i, psi1111_r, psi1111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_n_1q2q_pauli_rotation_on_4q_device_v2(
    psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
    psi0010_r, psi0010_i, psi0011_r, psi0011_i,
    psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
    psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
    psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
    psi1010_r, psi1010_i, psi1011_r, psi1011_i,
    psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
    psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
    theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx , Ry
        if current_gate_id==0: # Rx
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(theta)
        else: # current_gate_id==1: Ry 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(theta)
        if local_target1_id==0: # acting on t1
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t0_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==1: # acting on t2
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==2: # acting on t3
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        else: # local_target1_id==3: # acting on t4
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_gate_on_t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
    elif current_gate_id==2: # rz on t1
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(theta)
        if local_target1_id==0: 
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t0_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i
            )
        elif local_target1_id==1: 
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i
            )
        elif local_target1_id==2: 
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_1q_diag_gate_on_t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i
        )
        else: # local_target1_id==3: 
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
                U00_r, U00_i, U11_r, U11_i
        )
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6: # rxx
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(theta)
        else: # current_gate_id==7: ryy
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(theta)
        if flag==3: # on t1t2, b011=3
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t0t1_for_4q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==5: # on t1t3, b101=5
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t0t2_for_4q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==9: # on t1t4, b1001=9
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
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==6: # on t2t3, b0110=6
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_pauli_rotation_on_t1t2_for_4q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==10: # on t2t4, b1010=10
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
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
        else: # flag==12: # on t3t4, b1100=12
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
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
    else: # if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(theta)
        if flag == 3: # t1t2, b011=3
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t0t1_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        elif flag==5: # t1t3, b0101=5
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t0t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        elif flag==9: # t1t4, b1001=9
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_2q_diag_on_t0t3_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        elif flag==6: # t2t3, b0110=6
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
            psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
            psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
            psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_2q_diag_on_t1t2_for_4q(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
                psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
                psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
                psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
                psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        elif flag==10: # t2t4, b1010=10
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
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        else: # if flag==10: # t3t4, b1100=12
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
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
    return psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
           psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
           psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
           psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i


@triton.jit
def _apply_n_consecutive_1q2q_pauli_rotation_gates_on_4q_kernel_v2(
    state_vec_ptr,
    theta_ptr, 
    raw_gate_id_ptr, # gate IDs
    output_ptr,
    n_qubits, 
    t0, t1, t2, t3, 
    batch_size, 
    N_GATES, 
    IS_BATCHED_FLAGS, 
    # --- Compile-time Constants ---
    SWAP_AXIS: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
):
    if SWAP_AXIS:
        batch_idx = tl.program_id(axis=1) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=0).to(tl.int64)
    else:
        batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=1).to(tl.int64)
    
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    transforms_per_batch = 1<<(n_qubits - 4)
    mask = offset < transforms_per_batch

    # 0,1,2
    # b1000=8 <= b1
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

    psi0000_ptr = state_vec_ptr + 2 * idx0000
    psi0001_ptr = state_vec_ptr + 2 * idx0001
    psi0010_ptr = state_vec_ptr + 2 * idx0010
    psi0011_ptr = state_vec_ptr + 2 * idx0011
    psi0100_ptr = state_vec_ptr + 2 * idx0100
    psi0101_ptr = state_vec_ptr + 2 * idx0101
    psi0110_ptr = state_vec_ptr + 2 * idx0110
    psi0111_ptr = state_vec_ptr + 2 * idx0111

    psi1000_ptr = state_vec_ptr + 2 * idx1000
    psi1001_ptr = state_vec_ptr + 2 * idx1001
    psi1010_ptr = state_vec_ptr + 2 * idx1010
    psi1011_ptr = state_vec_ptr + 2 * idx1011
    psi1100_ptr = state_vec_ptr + 2 * idx1100
    psi1101_ptr = state_vec_ptr + 2 * idx1101
    psi1110_ptr = state_vec_ptr + 2 * idx1110
    psi1111_ptr = state_vec_ptr + 2 * idx1111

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

    accumlated_offset = 0
    for i in range(N_GATES):
        current_raw_gate_ptr = raw_gate_id_ptr + i
        current_raw_gate_id = tl.load(current_raw_gate_ptr)
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + batch_idx * is_batched_int
        theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size

        current_gate_id = current_raw_gate_id & 255 # b1111 1111=bFF=255
        local_target1_id = (current_raw_gate_id >> 8) & 255
        local_target2_id = current_raw_gate_id >> 16
        psi0000_r, psi0000_i, psi0001_r, psi0001_i, \
        psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
        psi0100_r, psi0100_i, psi0101_r, psi0101_i, \
        psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
        psi1000_r, psi1000_i, psi1001_r, psi1001_i, \
        psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
        psi1100_r, psi1100_i, psi1101_r, psi1101_i, \
        psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_n_1q2q_pauli_rotation_on_4q_device_v2(
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, 
            psi0010_r, psi0010_i, psi0011_r, psi0011_i,
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, 
            psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, 
            psi1010_r, psi1010_i, psi1011_r, psi1011_i,
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, 
            psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
            theta, current_gate_id, local_target1_id, local_target2_id
        )

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out0000_ptr = out_ptr + 2 * idx0000
    out0001_ptr = out_ptr + 2 * idx0001
    out0010_ptr = out_ptr + 2 * idx0010
    out0011_ptr = out_ptr + 2 * idx0011
    out0100_ptr = out_ptr + 2 * idx0100
    out0101_ptr = out_ptr + 2 * idx0101
    out0110_ptr = out_ptr + 2 * idx0110
    out0111_ptr = out_ptr + 2 * idx0111

    out1000_ptr = out_ptr + 2 * idx1000
    out1001_ptr = out_ptr + 2 * idx1001
    out1010_ptr = out_ptr + 2 * idx1010
    out1011_ptr = out_ptr + 2 * idx1011
    out1100_ptr = out_ptr + 2 * idx1100
    out1101_ptr = out_ptr + 2 * idx1101
    out1110_ptr = out_ptr + 2 * idx1110
    out1111_ptr = out_ptr + 2 * idx1111

    tl.store(out0000_ptr,   psi0000_r, mask=mask)
    tl.store(out0000_ptr+1, psi0000_i, mask=mask)
    tl.store(out0001_ptr,   psi0001_r, mask=mask)
    tl.store(out0001_ptr+1, psi0001_i, mask=mask)
    tl.store(out0010_ptr,   psi0010_r, mask=mask)
    tl.store(out0010_ptr+1, psi0010_i, mask=mask)
    tl.store(out0011_ptr,   psi0011_r, mask=mask)
    tl.store(out0011_ptr+1, psi0011_i, mask=mask)
    tl.store(out0100_ptr,   psi0100_r, mask=mask)
    tl.store(out0100_ptr+1, psi0100_i, mask=mask)
    tl.store(out0101_ptr,   psi0101_r, mask=mask)
    tl.store(out0101_ptr+1, psi0101_i, mask=mask)
    tl.store(out0110_ptr,   psi0110_r, mask=mask)
    tl.store(out0110_ptr+1, psi0110_i, mask=mask)
    tl.store(out0111_ptr,   psi0111_r, mask=mask)
    tl.store(out0111_ptr+1, psi0111_i, mask=mask)

    tl.store(out1000_ptr,   psi1000_r, mask=mask)
    tl.store(out1000_ptr+1, psi1000_i, mask=mask)
    tl.store(out1001_ptr,   psi1001_r, mask=mask)
    tl.store(out1001_ptr+1, psi1001_i, mask=mask)
    tl.store(out1010_ptr,   psi1010_r, mask=mask)
    tl.store(out1010_ptr+1, psi1010_i, mask=mask)
    tl.store(out1011_ptr,   psi1011_r, mask=mask)
    tl.store(out1011_ptr+1, psi1011_i, mask=mask)
    tl.store(out1100_ptr,   psi1100_r, mask=mask)
    tl.store(out1100_ptr+1, psi1100_i, mask=mask)
    tl.store(out1101_ptr,   psi1101_r, mask=mask)
    tl.store(out1101_ptr+1, psi1101_i, mask=mask)
    tl.store(out1110_ptr,   psi1110_r, mask=mask)
    tl.store(out1110_ptr+1, psi1110_i, mask=mask)
    tl.store(out1111_ptr,   psi1111_r, mask=mask)
    tl.store(out1111_ptr+1, psi1111_i, mask=mask)


def functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_4q_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        raw_gate_id_list: list[int], 
        n_qubits: int, 
        t0: int, t1: int, t2: int, t3: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(raw_gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 4)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    raw_gate_id_tensor = torch.tensor(raw_gate_id_list, device=state_vec.device, dtype=torch.int32).contiguous()
    
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    # float32(complex64)
    # block_size, warp_size = 512, 16
    # note Number of registers used in Forward: 123, Spill loads: 8
    # RTX 5070, Number of registers used in Forward: 64, Spill loads: 44
    
    # block_size, warp_size = 256, 16 # note Number of registers used in Forward: 128, Spill loads: 8
    block_size, warp_size = 256, 8 # RTX5070, Number of registers used in Forward: 100, Spill loads: 8
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    
    triton_kernel = _apply_n_consecutive_1q2q_pauli_rotation_gates_on_4q_kernel_v2[grid](
        state_vec_fp,
        theta_tensor, 
        raw_gate_id_tensor, 
        output_fp,
        n_qubits, 
        t0, t1, t2, t3, 
        batch_size, 
        N_GATES=n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        IN_PLACE=in_place,
        num_warps=warp_size,
    )
    # print(f"Number of registers used in Forward: {triton_kernel.n_regs}, Spill loads: {triton_kernel.n_spills}")
    return output_vec

@triton.jit
def _apply_fused_four_qubit_block_kernel_v2(
    state_vec_ptr,
    theta_ptr, 
    raw_gate_id_ptr, # gate IDs
    output_ptr,
    n_qubits, 
    t0, t1, t2, t3, 
    batch_size, # batch_size of batched theta 
    N_GATES, 
    IS_BATCHED_FLAGS, 
    # --- Compile-time Constants ---
    SWAP_AXIS: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
):
    if SWAP_AXIS:
        batch_idx = tl.program_id(axis=1) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=0).to(tl.int64)
    else:
        batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=1).to(tl.int64)
    
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    transforms_per_batch = 1<<(n_qubits - 4)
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

    psi0000_ptr = state_vec_ptr + 2 * idx0000
    psi0001_ptr = state_vec_ptr + 2 * idx0001
    psi0010_ptr = state_vec_ptr + 2 * idx0010
    psi0011_ptr = state_vec_ptr + 2 * idx0011
    psi0100_ptr = state_vec_ptr + 2 * idx0100
    psi0101_ptr = state_vec_ptr + 2 * idx0101
    psi0110_ptr = state_vec_ptr + 2 * idx0110
    psi0111_ptr = state_vec_ptr + 2 * idx0111

    psi1000_ptr = state_vec_ptr + 2 * idx1000
    psi1001_ptr = state_vec_ptr + 2 * idx1001
    psi1010_ptr = state_vec_ptr + 2 * idx1010
    psi1011_ptr = state_vec_ptr + 2 * idx1011
    psi1100_ptr = state_vec_ptr + 2 * idx1100
    psi1101_ptr = state_vec_ptr + 2 * idx1101
    psi1110_ptr = state_vec_ptr + 2 * idx1110
    psi1111_ptr = state_vec_ptr + 2 * idx1111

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


    accumlated_offset = 0
    for gate_idx in range(N_GATES):
        current_raw_gate_ptr = raw_gate_id_ptr + gate_idx
        current_raw_gate_id = tl.load(current_raw_gate_ptr)
        current_gate_id = current_raw_gate_id & 255 # b1111 1111=bFF=255
        local_target0_id = (current_raw_gate_id >>  8) & 255
        local_target1_id = (current_raw_gate_id >> 16) & 255
        local_target2_id = (current_raw_gate_id >> 24) & 255

        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size
        
        if current_gate_id<=8:
            psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i, \
            psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, \
            psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i, \
            psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i  = _apply_n_1q2q_pauli_rotation_on_4q_device_v2(
                psi0000_r, psi0000_i, psi0001_r, psi0001_i, psi0010_r, psi0010_i, psi0011_r, psi0011_i,
                psi0100_r, psi0100_i, psi0101_r, psi0101_i, psi0110_r, psi0110_i, psi0111_r, psi0111_i, 
                psi1000_r, psi1000_i, psi1001_r, psi1001_i, psi1010_r, psi1010_i, psi1011_r, psi1011_i,
                psi1100_r, psi1100_i, psi1101_r, psi1101_i, psi1110_r, psi1110_i, psi1111_r, psi1111_i, 
                current_theta, current_gate_id, local_target0_id, local_target1_id
            )
        elif current_gate_id<=13: # crx(c1,t2)
            if current_gate_id==12:
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            else: # if current_gate_id==13: # cry(c1,t2)
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            if local_target0_id==0: # control is t0
                if local_target1_id==1: # target is t1, **tc
                    psi0001_r, psi0001_i, psi0011_r, psi0011_i = _apply_1q_gate(psi0001_r, psi0001_i, psi0011_r, psi0011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_gate(psi0101_r, psi0101_i, psi0111_r, psi0111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_gate(psi1001_r, psi1001_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1101_r, psi1101_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                elif local_target1_id==2: # target is t2, *t*c
                    psi0001_r, psi0001_i, psi0101_r, psi0101_i = _apply_1q_gate(psi0001_r, psi0001_i, psi0101_r, psi0101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_gate(psi0011_r, psi0011_i, psi0111_r, psi0111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_gate(psi1001_r, psi1001_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1011_r, psi1011_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # t3, t**c
                    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_gate(psi0001_r, psi0001_i, psi1001_r, psi1001_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_gate(psi0011_r, psi0011_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_gate(psi0101_r, psi0101_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            elif local_target0_id==1: # control is t1
                if local_target1_id==0: # target is t0, **ct
                    psi0010_r, psi0010_i, psi0011_r, psi0011_i = _apply_1q_gate( psi0010_r, psi0010_i, psi0011_r, psi0011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate( psi0110_r, psi0110_i, psi0111_r, psi0111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_gate( psi1010_r, psi1010_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate( psi1110_r, psi1110_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                elif local_target1_id==2: # target is t2, *tc*
                    psi0010_r, psi0010_i, psi0110_r, psi0110_i = _apply_1q_gate( psi0010_r, psi0010_i, psi0110_r, psi0110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_gate( psi0011_r, psi0011_i, psi0111_r, psi0111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_gate( psi1010_r, psi1010_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_gate( psi1011_r, psi1011_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target t3, t*c*
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_gate( psi0010_r, psi0010_i, psi1010_r, psi1010_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_gate( psi0011_r, psi0011_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_gate( psi0110_r, psi0110_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate( psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            elif local_target0_id==2: # control is t2
                if local_target1_id==0: # target is t0, *c*t
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i = _apply_1q_gate(psi0100_r, psi0100_i, psi0101_r, psi0101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_gate(psi0110_r, psi0110_i, psi0111_r, psi0111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_gate(psi1100_r, psi1100_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1110_r, psi1110_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                elif local_target1_id==1: # target is t1, *ct*
                    psi0100_r, psi0100_i, psi0110_r, psi0110_i = _apply_1q_gate(psi0100_r, psi0100_i, psi0110_r, psi0110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_gate(psi0101_r, psi0101_i, psi0111_r, psi0111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_gate(psi1100_r, psi1100_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1101_r, psi1101_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t3, tc**
                    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_gate(psi0100_r, psi0100_i, psi1100_r, psi1100_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_gate(psi0101_r, psi0101_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_gate(psi0110_r, psi0110_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_gate(psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            else: # control is t3
                if local_target1_id==0: # target is t0, c**t
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i = _apply_1q_gate(psi1000_r, psi1000_i, psi1001_r, psi1001_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_gate(psi1010_r, psi1010_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_gate(psi1100_r, psi1100_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1110_r, psi1110_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                elif local_target1_id==1: # target is t1, c*t*
                    psi1000_r, psi1000_i, psi1010_r, psi1010_i = _apply_1q_gate(psi1000_r, psi1000_i, psi1010_r, psi1010_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_gate(psi1001_r, psi1001_i, psi1011_r, psi1011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_gate(psi1100_r, psi1100_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1101_r, psi1101_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t2, ct**
                    psi1000_r, psi1000_i, psi1100_r, psi1100_i = _apply_1q_gate(psi1000_r, psi1000_i, psi1100_r, psi1100_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_gate(psi1001_r, psi1001_i, psi1101_r, psi1101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_gate(psi1010_r, psi1010_i, psi1110_r, psi1110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_gate(psi1011_r, psi1011_i, psi1111_r, psi1111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
        elif current_gate_id==14: # crz(c1,t2) where c1<t2
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            if local_target0_id==0: # control is t0
                if local_target1_id==1: # target is t1, **tc
                    psi0001_r, psi0001_i, psi0011_r, psi0011_i = _apply_1q_diag_gate(psi0001_r, psi0001_i, psi0011_r, psi0011_i, U00_r, U00_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(psi0101_r, psi0101_i, psi0111_r, psi0111_i, U00_r, U00_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(psi1001_r, psi1001_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1101_r, psi1101_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                elif local_target1_id==2: # target is t2, *t*c
                    psi0001_r, psi0001_i, psi0101_r, psi0101_i = _apply_1q_diag_gate(psi0001_r, psi0001_i, psi0101_r, psi0101_i, U00_r, U00_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(psi0011_r, psi0011_i, psi0111_r, psi0111_i, U00_r, U00_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(psi1001_r, psi1001_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1011_r, psi1011_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                else: # t3, t**c
                    psi0001_r, psi0001_i, psi1001_r, psi1001_i = _apply_1q_diag_gate(psi0001_r, psi0001_i, psi1001_r, psi1001_i, U00_r, U00_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(psi0011_r, psi0011_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(psi0101_r, psi0101_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
            elif local_target0_id==1: # control is t1
                if local_target1_id==0: # target is t0, **ct
                    psi0010_r, psi0010_i, psi0011_r, psi0011_i = _apply_1q_diag_gate( psi0010_r, psi0010_i, psi0011_r, psi0011_i, U00_r, U00_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate( psi0110_r, psi0110_i, psi0111_r, psi0111_i, U00_r, U00_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_diag_gate( psi1010_r, psi1010_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate( psi1110_r, psi1110_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                elif local_target1_id==2: # target is t2, *tc*
                    psi0010_r, psi0010_i, psi0110_r, psi0110_i = _apply_1q_diag_gate( psi0010_r, psi0010_i, psi0110_r, psi0110_i, U00_r, U00_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = _apply_1q_diag_gate( psi0011_r, psi0011_i, psi0111_r, psi0111_i, U00_r, U00_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_diag_gate( psi1010_r, psi1010_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_diag_gate( psi1011_r, psi1011_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                else: # target t3, t*c*
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i = _apply_1q_diag_gate( psi0010_r, psi0010_i, psi1010_r, psi1010_i, U00_r, U00_i, U11_r, U11_i)
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = _apply_1q_diag_gate( psi0011_r, psi0011_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_diag_gate( psi0110_r, psi0110_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate( psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
            elif local_target0_id==2: # control is t2
                if local_target1_id==0: # target is t0, *c*t
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i = _apply_1q_diag_gate(psi0100_r, psi0100_i, psi0101_r, psi0101_i, U00_r, U00_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(psi0110_r, psi0110_i, psi0111_r, psi0111_i, U00_r, U00_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(psi1100_r, psi1100_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1110_r, psi1110_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                elif local_target1_id==1: # target is t1, *ct*
                    psi0100_r, psi0100_i, psi0110_r, psi0110_i = _apply_1q_diag_gate(psi0100_r, psi0100_i, psi0110_r, psi0110_i, U00_r, U00_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = _apply_1q_diag_gate(psi0101_r, psi0101_i, psi0111_r, psi0111_i, U00_r, U00_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(psi1100_r, psi1100_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1101_r, psi1101_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                else: # target is t3, tc**
                    psi0100_r, psi0100_i, psi1100_r, psi1100_i = _apply_1q_diag_gate(psi0100_r, psi0100_i, psi1100_r, psi1100_i, U00_r, U00_i, U11_r, U11_i)
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(psi0101_r, psi0101_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(psi0110_r, psi0110_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi0111_r, psi0111_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
            else: # control is t3
                if local_target1_id==0: # target is t0, c**t
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i = _apply_1q_diag_gate(psi1000_r, psi1000_i, psi1001_r, psi1001_i, U00_r, U00_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(psi1010_r, psi1010_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(psi1100_r, psi1100_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1110_r, psi1110_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                elif local_target1_id==1: # target is t1, c*t*
                    psi1000_r, psi1000_i, psi1010_r, psi1010_i = _apply_1q_diag_gate(psi1000_r, psi1000_i, psi1010_r, psi1010_i, U00_r, U00_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = _apply_1q_diag_gate(psi1001_r, psi1001_i, psi1011_r, psi1011_i, U00_r, U00_i, U11_r, U11_i)
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(psi1100_r, psi1100_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1101_r, psi1101_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
                else: # target is t2, ct**
                    psi1000_r, psi1000_i, psi1100_r, psi1100_i = _apply_1q_diag_gate(psi1000_r, psi1000_i, psi1100_r, psi1100_i, U00_r, U00_i, U11_r, U11_i)
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = _apply_1q_diag_gate(psi1001_r, psi1001_i, psi1101_r, psi1101_i, U00_r, U00_i, U11_r, U11_i)
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = _apply_1q_diag_gate(psi1010_r, psi1010_i, psi1110_r, psi1110_i, U00_r, U00_i, U11_r, U11_i)
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = _apply_1q_diag_gate(psi1011_r, psi1011_i, psi1111_r, psi1111_i, U00_r, U00_i, U11_r, U11_i)
        elif current_gate_id==18: # cp(t1,t2)
            flag = (1<<local_target0_id) | (1<<local_target1_id)
            if flag==3: # b0011
                psi0011_r, psi0011_i = _multiply_complex_numbers(psi0011_r, psi0011_i, tl.cos(current_theta), tl.sin(current_theta))
                psi0111_r, psi0111_i = _multiply_complex_numbers(psi0111_r, psi0111_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1011_r, psi1011_i = _multiply_complex_numbers(psi1011_r, psi1011_i, tl.cos(current_theta), tl.sin(current_theta))
            elif flag==5: # b0101
                psi0101_r, psi0101_i = _multiply_complex_numbers(psi0101_r, psi0101_i, tl.cos(current_theta), tl.sin(current_theta))
                psi0111_r, psi0111_i = _multiply_complex_numbers(psi0111_r, psi0111_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1101_r, psi1101_i = _multiply_complex_numbers(psi1101_r, psi1101_i, tl.cos(current_theta), tl.sin(current_theta))
            elif flag==9: # b1001
                psi1001_r, psi1001_i = _multiply_complex_numbers(psi1001_r, psi1001_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1011_r, psi1011_i = _multiply_complex_numbers(psi1011_r, psi1011_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1101_r, psi1101_i = _multiply_complex_numbers(psi1101_r, psi1101_i, tl.cos(current_theta), tl.sin(current_theta))
            elif flag==6: # b0110
                psi0110_r, psi0110_i = _multiply_complex_numbers(psi0110_r, psi0110_i, tl.cos(current_theta), tl.sin(current_theta))
                psi0111_r, psi0111_i = _multiply_complex_numbers(psi0111_r, psi0111_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1110_r, psi1110_i = _multiply_complex_numbers(psi1110_r, psi1110_i, tl.cos(current_theta), tl.sin(current_theta))
            elif flag==10: # b1010
                psi1010_r, psi1010_i = _multiply_complex_numbers(psi1010_r, psi1010_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1011_r, psi1011_i = _multiply_complex_numbers(psi1011_r, psi1011_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1110_r, psi1110_i = _multiply_complex_numbers(psi1110_r, psi1110_i, tl.cos(current_theta), tl.sin(current_theta))
            else: # if flag==12: # b1100
                psi1100_r, psi1100_i = _multiply_complex_numbers(psi1100_r, psi1100_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1101_r, psi1101_i = _multiply_complex_numbers(psi1101_r, psi1101_i, tl.cos(current_theta), tl.sin(current_theta))
                psi1110_r, psi1110_i = _multiply_complex_numbers(psi1110_r, psi1110_i, tl.cos(current_theta), tl.sin(current_theta))
            psi1111_r, psi1111_i = _multiply_complex_numbers(psi1111_r, psi1111_i, tl.cos(current_theta), tl.sin(current_theta))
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
            elif local_target0_id==1:
                psi0000_r, psi0000_i, psi0010_r, psi0010_i = psi0010_r, psi0010_i, psi0000_r, psi0000_i
                psi0001_r, psi0001_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0001_r, psi0001_i
                psi0100_r, psi0100_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0100_r, psi0100_i
                psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                psi1000_r, psi1000_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi1000_r, psi1000_i
                psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
            elif local_target0_id==2:
                psi0000_r, psi0000_i, psi0100_r, psi0100_i = psi0100_r, psi0100_i, psi0000_r, psi0000_i
                psi0001_r, psi0001_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0001_r, psi0001_i
                psi0010_r, psi0010_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                psi1000_r, psi1000_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1000_r, psi1000_i
                psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
            else:
                psi0000_r, psi0000_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0000_r, psi0000_i
                psi0001_r, psi0001_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0001_r, psi0001_i
                psi0010_r, psi0010_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                psi0100_r, psi0100_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0100_r, psi0100_i
                psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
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
            elif local_target0_id==1:
                psi0000_r, psi0000_i, psi0010_r, psi0010_i = psi0010_i, -psi0010_r, -psi0000_i, psi0000_r
                psi0001_r, psi0001_i, psi0011_r, psi0011_i = psi0011_i, -psi0011_r, -psi0001_i, psi0001_r
                psi0100_r, psi0100_i, psi0110_r, psi0110_i = psi0110_i, -psi0110_r, -psi0100_i, psi0100_r
                psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_i, -psi0111_r, -psi0101_i, psi0101_r
                psi1000_r, psi1000_i, psi1010_r, psi1010_i = psi1010_i, -psi1010_r, -psi1000_i, psi1000_r
                psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_i, -psi1011_r, -psi1001_i, psi1001_r
                psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_i, -psi1110_r, -psi1100_i, psi1100_r
                psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi1101_i, psi1101_r
            elif local_target0_id==2:
                psi0000_r, psi0000_i, psi0100_r, psi0100_i = psi0100_i, -psi0100_r, -psi0000_i, psi0000_r
                psi0001_r, psi0001_i, psi0101_r, psi0101_i = psi0101_i, -psi0101_r, -psi0001_i, psi0001_r
                psi0010_r, psi0010_i, psi0110_r, psi0110_i = psi0110_i, -psi0110_r, -psi0010_i, psi0010_r
                psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_i, -psi0111_r, -psi0011_i, psi0011_r
                psi1000_r, psi1000_i, psi1100_r, psi1100_i = psi1100_i, -psi1100_r, -psi1000_i, psi1000_r
                psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_i, -psi1101_r, -psi1001_i, psi1001_r
                psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_i, -psi1110_r, -psi1010_i, psi1010_r
                psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi1011_i, psi1011_r
            else: 
                psi0000_r, psi0000_i, psi1000_r, psi1000_i = psi1000_i, -psi1000_r, -psi0000_i, psi0000_r
                psi0001_r, psi0001_i, psi1001_r, psi1001_i = psi1001_i, -psi1001_r, -psi0001_i, psi0001_r
                psi0010_r, psi0010_i, psi1010_r, psi1010_i = psi1010_i, -psi1010_r, -psi0010_i, psi0010_r
                psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_i, -psi1011_r, -psi0011_i, psi0011_r
                psi0100_r, psi0100_i, psi1100_r, psi1100_i = psi1100_i, -psi1100_r, -psi0100_i, psi0100_r
                psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_i, -psi1101_r, -psi0101_i, psi0101_r
                psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_i, -psi1110_r, -psi0110_i, psi0110_r
                psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_i, -psi1111_r, -psi0111_i, psi0111_r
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
            elif local_target0_id==1:
                psi0010_r, psi0010_i = -psi0010_r, -psi0010_i
                psi0011_r, psi0011_i = -psi0011_r, -psi0011_i
                psi0110_r, psi0110_i = -psi0110_r, -psi0110_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1010_r, psi1010_i = -psi1010_r, -psi1010_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            elif local_target0_id==2:
                psi0100_r, psi0100_i = -psi0100_r, -psi0100_i
                psi0101_r, psi0101_i = -psi0101_r, -psi0101_i
                psi0110_r, psi0110_i = -psi0110_r, -psi0110_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1100_r, psi1100_i = -psi1100_r, -psi1100_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            else:
                psi1000_r, psi1000_i = -psi1000_r, -psi1000_i
                psi1001_r, psi1001_i = -psi1001_r, -psi1001_i
                psi1010_r, psi1010_i = -psi1010_r, -psi1010_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1100_r, psi1100_i = -psi1100_r, -psi1100_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
        elif current_gate_id==103: # S
            if local_target0_id==0:
                psi0001_r, psi0001_i = -psi0001_i, psi0001_r
                psi0011_r, psi0011_i = -psi0011_i, psi0011_r
                psi0101_r, psi0101_i = -psi0101_i, psi0101_r
                psi0111_r, psi0111_i = -psi0111_i, psi0111_r
                psi1001_r, psi1001_i = -psi1001_i, psi1001_r
                psi1011_r, psi1011_i = -psi1011_i, psi1011_r
                psi1101_r, psi1101_i = -psi1101_i, psi1101_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
            elif local_target0_id==1:
                psi0010_r, psi0010_i = -psi0010_i, psi0010_r
                psi0011_r, psi0011_i = -psi0011_i, psi0011_r
                psi0110_r, psi0110_i = -psi0110_i, psi0110_r
                psi0111_r, psi0111_i = -psi0111_i, psi0111_r
                psi1010_r, psi1010_i = -psi1010_i, psi1010_r
                psi1011_r, psi1011_i = -psi1011_i, psi1011_r
                psi1110_r, psi1110_i = -psi1110_i, psi1110_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
            elif local_target0_id==2:
                psi0100_r, psi0100_i = -psi0100_i, psi0100_r
                psi0101_r, psi0101_i = -psi0101_i, psi0101_r
                psi0110_r, psi0110_i = -psi0110_i, psi0110_r
                psi0111_r, psi0111_i = -psi0111_i, psi0111_r
                psi1100_r, psi1100_i = -psi1100_i, psi1100_r
                psi1101_r, psi1101_i = -psi1101_i, psi1101_r
                psi1110_r, psi1110_i = -psi1110_i, psi1110_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
            else:
                psi1000_r, psi1000_i = -psi1000_i, psi1000_r
                psi1001_r, psi1001_i = -psi1001_i, psi1001_r
                psi1010_r, psi1010_i = -psi1010_i, psi1010_r
                psi1011_r, psi1011_i = -psi1011_i, psi1011_r
                psi1100_r, psi1100_i = -psi1100_i, psi1100_r
                psi1101_r, psi1101_i = -psi1101_i, psi1101_r
                psi1110_r, psi1110_i = -psi1110_i, psi1110_r
                psi1111_r, psi1111_i = -psi1111_i, psi1111_r
        elif current_gate_id==104: # Sdag
            if local_target0_id==0:
                psi0001_r, psi0001_i = psi0001_i, -psi0001_r
                psi0011_r, psi0011_i = psi0011_i, -psi0011_r
                psi0101_r, psi0101_i = psi0101_i, -psi0101_r
                psi0111_r, psi0111_i = psi0111_i, -psi0111_r
                psi1001_r, psi1001_i = psi1001_i, -psi1001_r
                psi1011_r, psi1011_i = psi1011_i, -psi1011_r
                psi1101_r, psi1101_i = psi1101_i, -psi1101_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
            elif local_target0_id==1:
                psi0010_r, psi0010_i = psi0010_i, -psi0010_r
                psi0011_r, psi0011_i = psi0011_i, -psi0011_r
                psi0110_r, psi0110_i = psi0110_i, -psi0110_r
                psi0111_r, psi0111_i = psi0111_i, -psi0111_r
                psi1010_r, psi1010_i = psi1010_i, -psi1010_r
                psi1011_r, psi1011_i = psi1011_i, -psi1011_r
                psi1110_r, psi1110_i = psi1110_i, -psi1110_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
            elif local_target0_id==2:
                psi0100_r, psi0100_i = psi0100_i, -psi0100_r
                psi0101_r, psi0101_i = psi0101_i, -psi0101_r
                psi0110_r, psi0110_i = psi0110_i, -psi0110_r
                psi0111_r, psi0111_i = psi0111_i, -psi0111_r
                psi1100_r, psi1100_i = psi1100_i, -psi1100_r
                psi1101_r, psi1101_i = psi1101_i, -psi1101_r
                psi1110_r, psi1110_i = psi1110_i, -psi1110_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
            else:
                psi1000_r, psi1000_i = psi1000_i, -psi1000_r
                psi1001_r, psi1001_i = psi1001_i, -psi1001_r
                psi1010_r, psi1010_i = psi1010_i, -psi1010_r
                psi1011_r, psi1011_i = psi1011_i, -psi1011_r
                psi1100_r, psi1100_i = psi1100_i, -psi1100_r
                psi1101_r, psi1101_i = psi1101_i, -psi1101_r
                psi1110_r, psi1110_i = psi1110_i, -psi1110_r
                psi1111_r, psi1111_i = psi1111_i, -psi1111_r
        elif current_gate_id==105: # T
            INV_SQRT2 = 0.7071067811865475
            if local_target0_id==0:
                psi0001_r, psi0001_i = INV_SQRT2*(psi0001_r-psi0001_i), INV_SQRT2*(psi0001_r+psi0001_i)
                psi0011_r, psi0011_i = INV_SQRT2*(psi0011_r-psi0011_i), INV_SQRT2*(psi0011_r+psi0011_i)
                psi0101_r, psi0101_i = INV_SQRT2*(psi0101_r-psi0101_i), INV_SQRT2*(psi0101_r+psi0101_i)
                psi0111_r, psi0111_i = INV_SQRT2*(psi0111_r-psi0111_i), INV_SQRT2*(psi0111_r+psi0111_i)
                psi1001_r, psi1001_i = INV_SQRT2*(psi1001_r-psi1001_i), INV_SQRT2*(psi1001_r+psi1001_i)
                psi1011_r, psi1011_i = INV_SQRT2*(psi1011_r-psi1011_i), INV_SQRT2*(psi1011_r+psi1011_i)
                psi1101_r, psi1101_i = INV_SQRT2*(psi1101_r-psi1101_i), INV_SQRT2*(psi1101_r+psi1101_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
            elif local_target0_id==1:
                psi0010_r, psi0010_i = INV_SQRT2*(psi0010_r-psi0010_i), INV_SQRT2*(psi0010_r+psi0010_i)
                psi0011_r, psi0011_i = INV_SQRT2*(psi0011_r-psi0011_i), INV_SQRT2*(psi0011_r+psi0011_i)
                psi0110_r, psi0110_i = INV_SQRT2*(psi0110_r-psi0110_i), INV_SQRT2*(psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*(psi0111_r-psi0111_i), INV_SQRT2*(psi0111_r+psi0111_i)
                psi1010_r, psi1010_i = INV_SQRT2*(psi1010_r-psi1010_i), INV_SQRT2*(psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*(psi1011_r-psi1011_i), INV_SQRT2*(psi1011_r+psi1011_i)
                psi1110_r, psi1110_i = INV_SQRT2*(psi1110_r-psi1110_i), INV_SQRT2*(psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
            elif local_target0_id==2:
                psi0100_r, psi0100_i = INV_SQRT2*(psi0100_r-psi0100_i), INV_SQRT2*(psi0100_r+psi0100_i)
                psi0101_r, psi0101_i = INV_SQRT2*(psi0101_r-psi0101_i), INV_SQRT2*(psi0101_r+psi0101_i)
                psi0110_r, psi0110_i = INV_SQRT2*(psi0110_r-psi0110_i), INV_SQRT2*(psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*(psi0111_r-psi0111_i), INV_SQRT2*(psi0111_r+psi0111_i)
                psi1100_r, psi1100_i = INV_SQRT2*(psi1100_r-psi1100_i), INV_SQRT2*(psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*(psi1101_r-psi1101_i), INV_SQRT2*(psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*(psi1110_r-psi1110_i), INV_SQRT2*(psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
            else:
                psi1000_r, psi1000_i = INV_SQRT2*(psi1000_r-psi1000_i), INV_SQRT2*(psi1000_r+psi1000_i)
                psi1001_r, psi1001_i = INV_SQRT2*(psi1001_r-psi1001_i), INV_SQRT2*(psi1001_r+psi1001_i)
                psi1010_r, psi1010_i = INV_SQRT2*(psi1010_r-psi1010_i), INV_SQRT2*(psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*(psi1011_r-psi1011_i), INV_SQRT2*(psi1011_r+psi1011_i)
                psi1100_r, psi1100_i = INV_SQRT2*(psi1100_r-psi1100_i), INV_SQRT2*(psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*(psi1101_r-psi1101_i), INV_SQRT2*(psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*(psi1110_r-psi1110_i), INV_SQRT2*(psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*(psi1111_r-psi1111_i), INV_SQRT2*(psi1111_r+psi1111_i)
        elif current_gate_id==106: # Tdag
            INV_SQRT2 = 0.7071067811865475
            if local_target0_id==0:
                psi0001_r, psi0001_i = INV_SQRT2*( psi0001_r+psi0001_i), INV_SQRT2*(-psi0001_r+psi0001_i)
                psi0011_r, psi0011_i = INV_SQRT2*( psi0011_r+psi0011_i), INV_SQRT2*(-psi0011_r+psi0011_i)
                psi0101_r, psi0101_i = INV_SQRT2*( psi0101_r+psi0101_i), INV_SQRT2*(-psi0101_r+psi0101_i)
                psi0111_r, psi0111_i = INV_SQRT2*( psi0111_r+psi0111_i), INV_SQRT2*(-psi0111_r+psi0111_i)
                psi1001_r, psi1001_i = INV_SQRT2*( psi1001_r+psi1001_i), INV_SQRT2*(-psi1001_r+psi1001_i)
                psi1011_r, psi1011_i = INV_SQRT2*( psi1011_r+psi1011_i), INV_SQRT2*(-psi1011_r+psi1011_i)
                psi1101_r, psi1101_i = INV_SQRT2*( psi1101_r+psi1101_i), INV_SQRT2*(-psi1101_r+psi1101_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
            elif local_target0_id==1:
                psi0010_r, psi0010_i = INV_SQRT2*( psi0010_r+psi0010_i), INV_SQRT2*(-psi0010_r+psi0010_i)
                psi0011_r, psi0011_i = INV_SQRT2*( psi0011_r+psi0011_i), INV_SQRT2*(-psi0011_r+psi0011_i)
                psi0110_r, psi0110_i = INV_SQRT2*( psi0110_r+psi0110_i), INV_SQRT2*(-psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*( psi0111_r+psi0111_i), INV_SQRT2*(-psi0111_r+psi0111_i)
                psi1010_r, psi1010_i = INV_SQRT2*( psi1010_r+psi1010_i), INV_SQRT2*(-psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*( psi1011_r+psi1011_i), INV_SQRT2*(-psi1011_r+psi1011_i)
                psi1110_r, psi1110_i = INV_SQRT2*( psi1110_r+psi1110_i), INV_SQRT2*(-psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
            elif local_target0_id==2:
                psi0100_r, psi0100_i = INV_SQRT2*( psi0100_r+psi0100_i), INV_SQRT2*(-psi0100_r+psi0100_i)
                psi0101_r, psi0101_i = INV_SQRT2*( psi0101_r+psi0101_i), INV_SQRT2*(-psi0101_r+psi0101_i)
                psi0110_r, psi0110_i = INV_SQRT2*( psi0110_r+psi0110_i), INV_SQRT2*(-psi0110_r+psi0110_i)
                psi0111_r, psi0111_i = INV_SQRT2*( psi0111_r+psi0111_i), INV_SQRT2*(-psi0111_r+psi0111_i)
                psi1100_r, psi1100_i = INV_SQRT2*( psi1100_r+psi1100_i), INV_SQRT2*(-psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*( psi1101_r+psi1101_i), INV_SQRT2*(-psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*( psi1110_r+psi1110_i), INV_SQRT2*(-psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
            else:
                psi1000_r, psi1000_i = INV_SQRT2*( psi1000_r+psi1000_i), INV_SQRT2*(-psi1000_r+psi1000_i)
                psi1001_r, psi1001_i = INV_SQRT2*( psi1001_r+psi1001_i), INV_SQRT2*(-psi1001_r+psi1001_i)
                psi1010_r, psi1010_i = INV_SQRT2*( psi1010_r+psi1010_i), INV_SQRT2*(-psi1010_r+psi1010_i)
                psi1011_r, psi1011_i = INV_SQRT2*( psi1011_r+psi1011_i), INV_SQRT2*(-psi1011_r+psi1011_i)
                psi1100_r, psi1100_i = INV_SQRT2*( psi1100_r+psi1100_i), INV_SQRT2*(-psi1100_r+psi1100_i)
                psi1101_r, psi1101_i = INV_SQRT2*( psi1101_r+psi1101_i), INV_SQRT2*(-psi1101_r+psi1101_i)
                psi1110_r, psi1110_i = INV_SQRT2*( psi1110_r+psi1110_i), INV_SQRT2*(-psi1110_r+psi1110_i)
                psi1111_r, psi1111_i = INV_SQRT2*( psi1111_r+psi1111_i), INV_SQRT2*(-psi1111_r+psi1111_i)
        elif current_gate_id==107: # H
            INV_SQRT2 = 0.70710678118654750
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
        elif current_gate_id<=109: # sqrtX, sqrtXdag
            if current_gate_id==108:
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            else: # current_gate_id==109: # sqrtXdag
                U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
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
        elif current_gate_id==120: # cnot
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011
                if local_target0_id==0: # swap **01 and **11
                    psi0001_r, psi0001_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0001_r, psi0001_i
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                else: # swap **10 and **11
                    psi0010_r, psi0010_i, psi0011_r, psi0011_i = psi0011_r, psi0011_i, psi0010_r, psi0010_i
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
            elif flag==5: # b0101
                if local_target0_id==0: # swap *0*1 and *1*1
                    psi0001_r, psi0001_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0001_r, psi0001_i
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                else: # swap *1*0 and *1*1
                    psi0100_r, psi0100_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0100_r, psi0100_i
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
            elif flag==6: # b0110
                if local_target0_id==1: # swap *01* and *11*
                    psi0010_r, psi0010_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0010_r, psi0010_i
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                else: # swap *10* and *11*
                    psi0100_r, psi0100_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0100_r, psi0100_i
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
            elif flag==9: # b1001
                if local_target0_id==0: # swap 0**1 and 1**1
                    psi0001_r, psi0001_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0001_r, psi0001_i
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                else: # swap 1**0 and 1**1
                    psi1000_r, psi1000_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi1000_r, psi1000_i
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
            elif flag==10: # b1010
                if local_target0_id==1: # swap 0*1* and 1*1*
                    psi0010_r, psi0010_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0010_r, psi0010_i
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                else: # swap 1*0* and 1*1*
                    psi1000_r, psi1000_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi1000_r, psi1000_i
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
            else: # b1100
                if local_target0_id==2: # swap 01** and 11**
                    psi0100_r, psi0100_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0100_r, psi0100_i
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
                else: # swap 10** and 11**
                    psi1000_r, psi1000_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1000_r, psi1000_i
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
        elif current_gate_id==122: # cz(c,t) 
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011
                psi0011_r, psi0011_i = -psi0011_r, -psi0011_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            elif flag==5: # b0101
                psi0101_r, psi0101_i = -psi0101_r, -psi0101_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            elif flag==6: # b0110
                psi0110_r, psi0110_i = -psi0110_r, -psi0110_i
                psi0111_r, psi0111_i = -psi0111_r, -psi0111_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            elif flag==9: # b1001
                psi1001_r, psi1001_i = -psi1001_r, -psi1001_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            elif flag==10: # b1010
                psi1010_r, psi1010_i = -psi1010_r, -psi1010_i
                psi1011_r, psi1011_i = -psi1011_r, -psi1011_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
            else: # b1100
                psi1100_r, psi1100_i = -psi1100_r, -psi1100_i
                psi1101_r, psi1101_i = -psi1101_r, -psi1101_i
                psi1110_r, psi1110_i = -psi1110_r, -psi1110_i
                psi1111_r, psi1111_i = -psi1111_r, -psi1111_i
        elif current_gate_id==123: # swap(t1,t2)
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b0011 swap **01 and **10
                psi0001_r, psi0001_i, psi0010_r, psi0010_i = psi0010_r, psi0010_i, psi0001_r, psi0001_i
                psi0101_r, psi0101_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0101_r, psi0101_i
                psi1001_r, psi1001_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi1001_r, psi1001_i
                psi1101_r, psi1101_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1101_r, psi1101_i
            elif flag==5: # b0101 swap *0*1 and *1*0
                psi0001_r, psi0001_i, psi0100_r, psi0100_i = psi0100_r, psi0100_i, psi0001_r, psi0001_i
                psi0011_r, psi0011_i, psi0110_r, psi0110_i = psi0110_r, psi0110_i, psi0011_r, psi0011_i
                psi1001_r, psi1001_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1001_r, psi1001_i
                psi1011_r, psi1011_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1011_r, psi1011_i
            elif flag==6: # b0110 swap *01* and *10*
                psi0010_r, psi0010_i, psi0100_r, psi0100_i = psi0100_r, psi0100_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi0101_r, psi0101_i = psi0101_r, psi0101_i, psi0011_r, psi0011_i
                psi1010_r, psi1010_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi1010_r, psi1010_i
                psi1011_r, psi1011_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1011_r, psi1011_i
            elif flag==9: # b1001 swap 0**1 and 1**0
                psi0001_r, psi0001_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0001_r, psi0001_i
                psi0011_r, psi0011_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0011_r, psi0011_i
                psi0101_r, psi0101_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0101_r, psi0101_i
                psi0111_r, psi0111_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0111_r, psi0111_i
            elif flag==10: # b1010 swap 0*1* and 1*0*
                psi0010_r, psi0010_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0010_r, psi0010_i
                psi0011_r, psi0011_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0011_r, psi0011_i
                psi0110_r, psi0110_i, psi1100_r, psi1100_i = psi1100_r, psi1100_i, psi0110_r, psi0110_i
                psi0111_r, psi0111_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0111_r, psi0111_i
            else: # b1100
                psi0100_r, psi0100_i, psi1000_r, psi1000_i = psi1000_r, psi1000_i, psi0100_r, psi0100_i
                psi0101_r, psi0101_i, psi1001_r, psi1001_i = psi1001_r, psi1001_i, psi0101_r, psi0101_i
                psi0110_r, psi0110_i, psi1010_r, psi1010_i = psi1010_r, psi1010_i, psi0110_r, psi0110_i
                psi0111_r, psi0111_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0111_r, psi0111_i
        else: # current_gate_id==130:  ccx(c1,c2,t)
            flag = (1<<local_target0_id)|(1<<local_target1_id)|(1<<local_target2_id)
            if flag==7: # b*111, 1+2+4
                if local_target2_id==0: # swap(*110,*111)
                    psi0110_r, psi0110_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0110_r, psi0110_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                elif local_target2_id==1: # swap(*101,*111)
                    psi0101_r, psi0101_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0101_r, psi0101_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                else: # if local_target2_id==2: # swap(*011,*111)
                    psi0011_r, psi0011_i, psi0111_r, psi0111_i = psi0111_r, psi0111_i, psi0011_r, psi0011_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
            elif flag==11: # b1*11, 1+2+8=11
                if local_target2_id==0: # swap(1*10,1*11)
                    psi1010_r, psi1010_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1010_r, psi1010_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                elif local_target2_id==1: # swap(1*01,1*11)
                    psi1001_r, psi1001_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi1001_r, psi1001_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                else: # local_target2_id==3, swap(0*11,1*11)
                    psi0011_r, psi0011_i, psi1011_r, psi1011_i = psi1011_r, psi1011_i, psi0011_r, psi0011_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
            elif flag==13: # b11*1, 1+4+8=13
                if local_target2_id==0: # swap(11*0,11*1)
                    psi1100_r, psi1100_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1100_r, psi1100_i
                    psi1110_r, psi1110_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1110_r, psi1110_i
                elif local_target2_id==2: # swap(10*1,11*1)
                    psi1001_r, psi1001_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi1001_r, psi1001_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                else: # swap(01*1,11*1)
                    psi0101_r, psi0101_i, psi1101_r, psi1101_i = psi1101_r, psi1101_i, psi0101_r, psi0101_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
            else: # b111*, 
                if local_target2_id==1: # swap(110*,111*)
                    psi1100_r, psi1100_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1100_r, psi1100_i
                    psi1101_r, psi1101_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1101_r, psi1101_i
                elif local_target2_id==2: # swap(101*,111*)
                    psi1010_r, psi1010_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi1010_r, psi1010_i
                    psi1011_r, psi1011_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi1011_r, psi1011_i
                else: # local_target2_id==3, swap(011*,111*)
                    psi0110_r, psi0110_i, psi1110_r, psi1110_i = psi1110_r, psi1110_i, psi0110_r, psi0110_i
                    psi0111_r, psi0111_i, psi1111_r, psi1111_i = psi1111_r, psi1111_i, psi0111_r, psi0111_i
    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out0000_ptr = out_ptr + 2 * idx0000
    out0001_ptr = out_ptr + 2 * idx0001
    out0010_ptr = out_ptr + 2 * idx0010
    out0011_ptr = out_ptr + 2 * idx0011
    out0100_ptr = out_ptr + 2 * idx0100
    out0101_ptr = out_ptr + 2 * idx0101
    out0110_ptr = out_ptr + 2 * idx0110
    out0111_ptr = out_ptr + 2 * idx0111

    out1000_ptr = out_ptr + 2 * idx1000
    out1001_ptr = out_ptr + 2 * idx1001
    out1010_ptr = out_ptr + 2 * idx1010
    out1011_ptr = out_ptr + 2 * idx1011
    out1100_ptr = out_ptr + 2 * idx1100
    out1101_ptr = out_ptr + 2 * idx1101
    out1110_ptr = out_ptr + 2 * idx1110
    out1111_ptr = out_ptr + 2 * idx1111

    tl.store(out0000_ptr,   psi0000_r, mask=mask)
    tl.store(out0000_ptr+1, psi0000_i, mask=mask)
    tl.store(out0001_ptr,   psi0001_r, mask=mask)
    tl.store(out0001_ptr+1, psi0001_i, mask=mask)
    tl.store(out0010_ptr,   psi0010_r, mask=mask)
    tl.store(out0010_ptr+1, psi0010_i, mask=mask)
    tl.store(out0011_ptr,   psi0011_r, mask=mask)
    tl.store(out0011_ptr+1, psi0011_i, mask=mask)
    tl.store(out0100_ptr,   psi0100_r, mask=mask)
    tl.store(out0100_ptr+1, psi0100_i, mask=mask)
    tl.store(out0101_ptr,   psi0101_r, mask=mask)
    tl.store(out0101_ptr+1, psi0101_i, mask=mask)
    tl.store(out0110_ptr,   psi0110_r, mask=mask)
    tl.store(out0110_ptr+1, psi0110_i, mask=mask)
    tl.store(out0111_ptr,   psi0111_r, mask=mask)
    tl.store(out0111_ptr+1, psi0111_i, mask=mask)

    tl.store(out1000_ptr,   psi1000_r, mask=mask)
    tl.store(out1000_ptr+1, psi1000_i, mask=mask)
    tl.store(out1001_ptr,   psi1001_r, mask=mask)
    tl.store(out1001_ptr+1, psi1001_i, mask=mask)
    tl.store(out1010_ptr,   psi1010_r, mask=mask)
    tl.store(out1010_ptr+1, psi1010_i, mask=mask)
    tl.store(out1011_ptr,   psi1011_r, mask=mask)
    tl.store(out1011_ptr+1, psi1011_i, mask=mask)
    tl.store(out1100_ptr,   psi1100_r, mask=mask)
    tl.store(out1100_ptr+1, psi1100_i, mask=mask)
    tl.store(out1101_ptr,   psi1101_r, mask=mask)
    tl.store(out1101_ptr+1, psi1101_i, mask=mask)
    tl.store(out1110_ptr,   psi1110_r, mask=mask)
    tl.store(out1110_ptr+1, psi1110_i, mask=mask)
    tl.store(out1111_ptr,   psi1111_r, mask=mask)
    tl.store(out1111_ptr+1, psi1111_i, mask=mask)


def functional_apply_fused_four_qubit_block_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        raw_gate_id_list: list[int], 
        n_qubits: int, 
        t0: int, t1: int, t2: int, t3: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(raw_gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 4)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    raw_gate_id_tensor = torch.tensor(raw_gate_id_list, device=state_vec.device, dtype=torch.int32).contiguous()

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)

    # Configure and launch the Triton kernel
    # float32(complex64)
    
    block_size, warp_size = 512, 16 
    # GTX1650 Number of registers used in Forward: 110, Spill loads: 8
    # RTX5070 Number of registers used in Forward: 128, Spill loads: 16
    
    # block_size, warp_size = 512, 8 # Number of registers used in Forward: 212, Spill loads: 8
    # block_size, warp_size = 256, 16 # RTX5070 Number of registers used in Forward: 128, Spill loads: 18
    # block_size, warp_size = 256, 8 # RTX5070 Number of registers used in Forward: 128, Spill loads: 18
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _apply_fused_four_qubit_block_kernel_v2[grid](
        state_vec_fp,
        theta_tensor, 
        raw_gate_id_tensor, 
        output_fp,
        n_qubits, 
        t0, t1, t2, t3, 
        batch_size, 
        n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        num_warps=warp_size,      # This is a tunable parameter
    )
    # print(f"Number of registers used in Forward: {triton_kernel.n_regs}, Spill loads: {triton_kernel.n_spills}")
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec
