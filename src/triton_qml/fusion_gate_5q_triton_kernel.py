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
from triton_qml.fusion_gate_4q_triton_kernel import (
    _apply_1q_gate_on_t0_for_4q, _apply_1q_gate_on_t1_for_4q, _apply_1q_gate_on_t2_for_4q, _apply_1q_gate_on_t3_for_4q, 
    _apply_1q_diag_gate_on_t0_for_4q, _apply_1q_diag_gate_on_t1_for_4q, _apply_1q_diag_gate_on_t2_for_4q, _apply_1q_diag_gate_on_t3_for_4q, 
    _apply_2q_pauli_rotation_on_t0t1_for_4q, _apply_2q_pauli_rotation_on_t0t2_for_4q, _apply_2q_pauli_rotation_on_t0t3_for_4q, 
    _apply_2q_pauli_rotation_on_t1t2_for_4q, _apply_2q_pauli_rotation_on_t1t3_for_4q, _apply_2q_pauli_rotation_on_t2t3_for_4q, 
    _apply_2q_diag_on_t0t1_for_4q, _apply_2q_diag_on_t0t2_for_4q, _apply_2q_diag_on_t0t3_for_4q, 
    _apply_2q_diag_on_t1t2_for_4q, _apply_2q_diag_on_t1t3_for_4q, _apply_2q_diag_on_t2t3_for_4q
)

@triton.jit
def _insert_zeros_5q(idx, t0, t1, t2, t3, t4):
    """
    バッチ内のオフセットインデックスに対し、
    指定されたターゲット位置(t1, t2, t3)に '0' を挿入して拡張したインデックスを返す。
    ただし、t0 < t1 < t2 < t3 < t4
    """
    idx = _insert_zero(idx, t0)
    idx = _insert_zero(idx, t1)
    idx = _insert_zero(idx, t2)
    idx = _insert_zero(idx, t3)
    idx = _insert_zero(idx, t4)
    return idx

############### t のインデックを0-base にする ################
# t0 < t1 < t2 < t3 < t4
# =================================================================
# t0 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t0_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_gate_on_t0_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t0_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# t0 用の対角ゲートラッパー
# =================================================================
# t0 にdiagonal 1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_diag_gate_on_t0_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_1q_diag_gate_on_t0_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t0_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# =================================================================
# t1 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t1_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_gate_on_t1_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t1_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# t1 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t1_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_1q_diag_gate_on_t1_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t1_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# =================================================================
# t2 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t2_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_gate_on_t2_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t2_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# t2 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t2_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_1q_diag_gate_on_t2_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t2_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# =================================================================
# t3 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t3_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i  = _apply_1q_gate_on_t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# t3 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t3_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_1q_diag_gate_on_t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_1q_diag_gate_on_t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# =================================================================
# t4 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t4_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi10000_r, psi10000_i = _apply_1q_gate(psi00000_r, psi00000_i, psi10000_r, psi10000_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00001_r, psi00001_i, psi10001_r, psi10001_i = _apply_1q_gate(psi00001_r, psi00001_i, psi10001_r, psi10001_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00010_r, psi00010_i, psi10010_r, psi10010_i = _apply_1q_gate(psi00010_r, psi00010_i, psi10010_r, psi10010_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00011_r, psi00011_i, psi10011_r, psi10011_i = _apply_1q_gate(psi00011_r, psi00011_i, psi10011_r, psi10011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00100_r, psi00100_i, psi10100_r, psi10100_i = _apply_1q_gate(psi00100_r, psi00100_i, psi10100_r, psi10100_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00101_r, psi00101_i, psi10101_r, psi10101_i = _apply_1q_gate(psi00101_r, psi00101_i, psi10101_r, psi10101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00110_r, psi00110_i, psi10110_r, psi10110_i = _apply_1q_gate(psi00110_r, psi00110_i, psi10110_r, psi10110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi00111_r, psi00111_i, psi10111_r, psi10111_i = _apply_1q_gate(psi00111_r, psi00111_i, psi10111_r, psi10111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01000_r, psi01000_i, psi11000_r, psi11000_i = _apply_1q_gate(psi01000_r, psi01000_i, psi11000_r, psi11000_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01001_r, psi01001_i, psi11001_r, psi11001_i = _apply_1q_gate(psi01001_r, psi01001_i, psi11001_r, psi11001_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01010_r, psi01010_i, psi11010_r, psi11010_i = _apply_1q_gate(psi01010_r, psi01010_i, psi11010_r, psi11010_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01011_r, psi01011_i, psi11011_r, psi11011_i = _apply_1q_gate(psi01011_r, psi01011_i, psi11011_r, psi11011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01100_r, psi01100_i, psi11100_r, psi11100_i = _apply_1q_gate(psi01100_r, psi01100_i, psi11100_r, psi11100_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01101_r, psi01101_i, psi11101_r, psi11101_i = _apply_1q_gate(psi01101_r, psi01101_i, psi11101_r, psi11101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01110_r, psi01110_i, psi11110_r, psi11110_i = _apply_1q_gate(psi01110_r, psi01110_i, psi11110_r, psi11110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi01111_r, psi01111_i, psi11111_r, psi11111_i = _apply_1q_gate(psi01111_r, psi01111_i, psi11111_r, psi11111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

# t4 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t4_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi00000_r, psi00000_i, psi10000_r, psi10000_i = _apply_1q_diag_gate(psi00000_r, psi00000_i, psi10000_r, psi10000_i, U00_r, U00_i, U11_r, U11_i)
    psi00001_r, psi00001_i, psi10001_r, psi10001_i = _apply_1q_diag_gate(psi00001_r, psi00001_i, psi10001_r, psi10001_i, U00_r, U00_i, U11_r, U11_i)
    psi00010_r, psi00010_i, psi10010_r, psi10010_i = _apply_1q_diag_gate(psi00010_r, psi00010_i, psi10010_r, psi10010_i, U00_r, U00_i, U11_r, U11_i)
    psi00011_r, psi00011_i, psi10011_r, psi10011_i = _apply_1q_diag_gate(psi00011_r, psi00011_i, psi10011_r, psi10011_i, U00_r, U00_i, U11_r, U11_i)
    psi00100_r, psi00100_i, psi10100_r, psi10100_i = _apply_1q_diag_gate(psi00100_r, psi00100_i, psi10100_r, psi10100_i, U00_r, U00_i, U11_r, U11_i)
    psi00101_r, psi00101_i, psi10101_r, psi10101_i = _apply_1q_diag_gate(psi00101_r, psi00101_i, psi10101_r, psi10101_i, U00_r, U00_i, U11_r, U11_i)
    psi00110_r, psi00110_i, psi10110_r, psi10110_i = _apply_1q_diag_gate(psi00110_r, psi00110_i, psi10110_r, psi10110_i, U00_r, U00_i, U11_r, U11_i)
    psi00111_r, psi00111_i, psi10111_r, psi10111_i = _apply_1q_diag_gate(psi00111_r, psi00111_i, psi10111_r, psi10111_i, U00_r, U00_i, U11_r, U11_i)
    psi01000_r, psi01000_i, psi11000_r, psi11000_i = _apply_1q_diag_gate(psi01000_r, psi01000_i, psi11000_r, psi11000_i, U00_r, U00_i, U11_r, U11_i)
    psi01001_r, psi01001_i, psi11001_r, psi11001_i = _apply_1q_diag_gate(psi01001_r, psi01001_i, psi11001_r, psi11001_i, U00_r, U00_i, U11_r, U11_i)
    psi01010_r, psi01010_i, psi11010_r, psi11010_i = _apply_1q_diag_gate(psi01010_r, psi01010_i, psi11010_r, psi11010_i, U00_r, U00_i, U11_r, U11_i)
    psi01011_r, psi01011_i, psi11011_r, psi11011_i = _apply_1q_diag_gate(psi01011_r, psi01011_i, psi11011_r, psi11011_i, U00_r, U00_i, U11_r, U11_i)
    psi01100_r, psi01100_i, psi11100_r, psi11100_i = _apply_1q_diag_gate(psi01100_r, psi01100_i, psi11100_r, psi11100_i, U00_r, U00_i, U11_r, U11_i)
    psi01101_r, psi01101_i, psi11101_r, psi11101_i = _apply_1q_diag_gate(psi01101_r, psi01101_i, psi11101_r, psi11101_i, U00_r, U00_i, U11_r, U11_i)
    psi01110_r, psi01110_i, psi11110_r, psi11110_i = _apply_1q_diag_gate(psi01110_r, psi01110_i, psi11110_r, psi11110_i, U00_r, U00_i, U11_r, U11_i)
    psi01111_r, psi01111_i, psi11111_r, psi11111_i = _apply_1q_diag_gate(psi01111_r, psi01111_i, psi11111_r, psi11111_i, U00_r, U00_i, U11_r, U11_i)
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i


@triton.jit
def _apply_2q_pauli_rotation_on_t0t1_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t0t1_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t1_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t0t2_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t0t2_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t2_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t0t3_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t0t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t0t4_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, 
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi10010_r, psi10010_i, psi10011_r, psi10011_i = _apply_2q_pauli_rotation_gate(
        psi00010_r, psi00010_i, psi00011_r, psi00011_i, 
        psi10010_r, psi10010_i, psi10011_r, psi10011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i = _apply_2q_pauli_rotation_gate(
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, 
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi10110_r, psi10110_i, psi10111_r, psi10111_i = _apply_2q_pauli_rotation_gate(
        psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i = _apply_2q_pauli_rotation_gate(
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi11010_r, psi11010_i, psi11011_r, psi11011_i = _apply_2q_pauli_rotation_gate(
        psi01010_r, psi01010_i, psi01011_r, psi01011_i, 
        psi11010_r, psi11010_i, psi11011_r, psi11011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i = _apply_2q_pauli_rotation_gate(
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, 
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t1t2_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t1t2_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t1t2_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t1t3_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t1t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t1t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t1t4_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00010_r, psi00010_i, \
    psi10000_r, psi10000_i, psi10010_r, psi10010_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi00010_r, psi00010_i, 
        psi10000_r, psi10000_i, psi10010_r, psi10010_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00001_r, psi00001_i, psi00011_r, psi00011_i, \
    psi10001_r, psi10001_i, psi10011_r, psi10011_i = _apply_2q_pauli_rotation_gate(
        psi00001_r, psi00001_i, psi00011_r, psi00011_i, 
        psi10001_r, psi10001_i, psi10011_r, psi10011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00100_r, psi00100_i, psi00110_r, psi00110_i, \
    psi10100_r, psi10100_i, psi10110_r, psi10110_i = _apply_2q_pauli_rotation_gate(
        psi00100_r, psi00100_i, psi00110_r, psi00110_i, 
        psi10100_r, psi10100_i, psi10110_r, psi10110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00101_r, psi00101_i, psi00111_r, psi00111_i, \
    psi10101_r, psi10101_i, psi10111_r, psi10111_i = _apply_2q_pauli_rotation_gate(
        psi00101_r, psi00101_i, psi00111_r, psi00111_i, 
        psi10101_r, psi10101_i, psi10111_r, psi10111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01000_r, psi01000_i, psi01010_r, psi01010_i, \
    psi11000_r, psi11000_i, psi11010_r, psi11010_i = _apply_2q_pauli_rotation_gate(
        psi01000_r, psi01000_i, psi01010_r, psi01010_i, 
        psi11000_r, psi11000_i, psi11010_r, psi11010_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01001_r, psi01001_i, psi01011_r, psi01011_i, \
    psi11001_r, psi11001_i, psi11011_r, psi11011_i = _apply_2q_pauli_rotation_gate(
        psi01001_r, psi01001_i, psi01011_r, psi01011_i, 
        psi11001_r, psi11001_i, psi11011_r, psi11011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01100_r, psi01100_i, psi01110_r, psi01110_i, \
    psi11100_r, psi11100_i, psi11110_r, psi11110_i = _apply_2q_pauli_rotation_gate(
        psi01100_r, psi01100_i, psi01110_r, psi01110_i, 
        psi11100_r, psi11100_i, psi11110_r, psi11110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01101_r, psi01101_i, psi01111_r, psi01111_i, \
    psi11101_r, psi11101_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi01101_r, psi01101_i, psi01111_r, psi01111_i, 
        psi11101_r, psi11101_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t2t3_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t2t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t2t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t2t4_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00100_r, psi00100_i, \
    psi10000_r, psi10000_i, psi10100_r, psi10100_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi00100_r, psi00100_i, 
        psi10000_r, psi10000_i, psi10100_r, psi10100_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00001_r, psi00001_i, psi00101_r, psi00101_i, \
    psi10001_r, psi10001_i, psi10101_r, psi10101_i = _apply_2q_pauli_rotation_gate(
        psi00001_r, psi00001_i, psi00101_r, psi00101_i, 
        psi10001_r, psi10001_i, psi10101_r, psi10101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00010_r, psi00010_i, psi00110_r, psi00110_i, \
    psi10010_r, psi10010_i, psi10110_r, psi10110_i = _apply_2q_pauli_rotation_gate(
        psi00010_r, psi00010_i, psi00110_r, psi00110_i, 
        psi10010_r, psi10010_i, psi10110_r, psi10110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00011_r, psi00011_i, psi00111_r, psi00111_i, \
    psi10011_r, psi10011_i, psi10111_r, psi10111_i = _apply_2q_pauli_rotation_gate(
        psi00011_r, psi00011_i, psi00111_r, psi00111_i, 
        psi10011_r, psi10011_i, psi10111_r, psi10111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01000_r, psi01000_i, psi01100_r, psi01100_i, \
    psi11000_r, psi11000_i, psi11100_r, psi11100_i = _apply_2q_pauli_rotation_gate(
        psi01000_r, psi01000_i, psi01100_r, psi01100_i, 
        psi11000_r, psi11000_i, psi11100_r, psi11100_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01001_r, psi01001_i, psi01101_r, psi01101_i, \
    psi11001_r, psi11001_i, psi11101_r, psi11101_i = _apply_2q_pauli_rotation_gate(
        psi01001_r, psi01001_i, psi01101_r, psi01101_i, 
        psi11001_r, psi11001_i, psi11101_r, psi11101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01010_r, psi01010_i, psi01110_r, psi01110_i, \
    psi11010_r, psi11010_i, psi11110_r, psi11110_i = _apply_2q_pauli_rotation_gate(
        psi01010_r, psi01010_i, psi01110_r, psi01110_i, 
        psi11010_r, psi11010_i, psi11110_r, psi11110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi01011_r, psi01011_i, psi01111_r, psi01111_i, \
    psi11011_r, psi11011_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi01011_r, psi01011_i, psi01111_r, psi01111_i, 
        psi11011_r, psi11011_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i


@triton.jit
def _apply_2q_pauli_rotation_on_t3t4_for_5q(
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
    U30_r, U30_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi01000_r, psi01000_i, \
    psi10000_r, psi10000_i, psi11000_r, psi11000_i = _apply_2q_pauli_rotation_gate(
        psi00000_r, psi00000_i, psi01000_r, psi01000_i, 
        psi10000_r, psi10000_i, psi11000_r, psi11000_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00001_r, psi00001_i, psi01001_r, psi01001_i, \
    psi10001_r, psi10001_i, psi11001_r, psi11001_i = _apply_2q_pauli_rotation_gate(
        psi00001_r, psi00001_i, psi01001_r, psi01001_i, 
        psi10001_r, psi10001_i, psi11001_r, psi11001_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00010_r, psi00010_i, psi01010_r, psi01010_i, \
    psi10010_r, psi10010_i, psi11010_r, psi11010_i = _apply_2q_pauli_rotation_gate(
        psi00010_r, psi00010_i, psi01010_r, psi01010_i, 
        psi10010_r, psi10010_i, psi11010_r, psi11010_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00011_r, psi00011_i, psi01011_r, psi01011_i, \
    psi10011_r, psi10011_i, psi11011_r, psi11011_i = _apply_2q_pauli_rotation_gate(
        psi00011_r, psi00011_i, psi01011_r, psi01011_i, 
        psi10011_r, psi10011_i, psi11011_r, psi11011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00100_r, psi00100_i, psi01100_r, psi01100_i, \
    psi10100_r, psi10100_i, psi11100_r, psi11100_i = _apply_2q_pauli_rotation_gate(
        psi00100_r, psi00100_i, psi01100_r, psi01100_i, 
        psi10100_r, psi10100_i, psi11100_r, psi11100_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00101_r, psi00101_i, psi01101_r, psi01101_i, \
    psi10101_r, psi10101_i, psi11101_r, psi11101_i = _apply_2q_pauli_rotation_gate(
        psi00101_r, psi00101_i, psi01101_r, psi01101_i, 
        psi10101_r, psi10101_i, psi11101_r, psi11101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00110_r, psi00110_i, psi01110_r, psi01110_i, \
    psi10110_r, psi10110_i, psi11110_r, psi11110_i = _apply_2q_pauli_rotation_gate(
        psi00110_r, psi00110_i, psi01110_r, psi01110_i, 
        psi10110_r, psi10110_i, psi11110_r, psi11110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi00111_r, psi00111_i, psi01111_r, psi01111_i, \
    psi10111_r, psi10111_i, psi11111_r, psi11111_i = _apply_2q_pauli_rotation_gate(
        psi00111_r, psi00111_i, psi01111_r, psi01111_i, 
        psi10111_r, psi10111_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i


@triton.jit
def _apply_2q_diag_on_t0t1_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t0t1_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t1_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t0t2_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t0t2_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t2_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t0t3_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t0t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t0t4_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, \
    psi10000_r, psi10000_i, psi10001_r, psi10001_i = _apply_2q_diag_gate(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, 
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi10010_r, psi10010_i, psi10011_r, psi10011_i = _apply_2q_diag_gate(
        psi00010_r, psi00010_i, psi00011_r, psi00011_i, 
        psi10010_r, psi10010_i, psi10011_r, psi10011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i = _apply_2q_diag_gate(
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, 
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi10110_r, psi10110_i, psi10111_r, psi10111_i = _apply_2q_diag_gate(
        psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i = _apply_2q_diag_gate(
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi11010_r, psi11010_i, psi11011_r, psi11011_i = _apply_2q_diag_gate(
        psi01010_r, psi01010_i, psi01011_r, psi01011_i, 
        psi11010_r, psi11010_i, psi11011_r, psi11011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i = _apply_2q_diag_gate(
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, 
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
    psi11110_r, psi11110_i, psi11111_r, psi11111_i = _apply_2q_diag_gate(
        psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t1t2_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t1t2_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t2_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t1t3_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t1t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t1t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t1t4_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00010_r, psi00010_i, \
    psi10000_r, psi10000_i, psi10010_r, psi10010_i = _apply_2q_diag_gate(
        psi00000_r, psi00000_i, psi00010_r, psi00010_i, 
        psi10000_r, psi10000_i, psi10010_r, psi10010_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00001_r, psi00001_i, psi00011_r, psi00011_i, \
    psi10001_r, psi10001_i, psi10011_r, psi10011_i = _apply_2q_diag_gate(
        psi00001_r, psi00001_i, psi00011_r, psi00011_i, 
        psi10001_r, psi10001_i, psi10011_r, psi10011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00100_r, psi00100_i, psi00110_r, psi00110_i, \
    psi10100_r, psi10100_i, psi10110_r, psi10110_i = _apply_2q_diag_gate(
        psi00100_r, psi00100_i, psi00110_r, psi00110_i, 
        psi10100_r, psi10100_i, psi10110_r, psi10110_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00101_r, psi00101_i, psi00111_r, psi00111_i, \
    psi10101_r, psi10101_i, psi10111_r, psi10111_i = _apply_2q_diag_gate(
        psi00101_r, psi00101_i, psi00111_r, psi00111_i, 
        psi10101_r, psi10101_i, psi10111_r, psi10111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01000_r, psi01000_i, psi01010_r, psi01010_i, \
    psi11000_r, psi11000_i, psi11010_r, psi11010_i = _apply_2q_diag_gate(
        psi01000_r, psi01000_i, psi01010_r, psi01010_i, 
        psi11000_r, psi11000_i, psi11010_r, psi11010_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01001_r, psi01001_i, psi01011_r, psi01011_i, \
    psi11001_r, psi11001_i, psi11011_r, psi11011_i = _apply_2q_diag_gate(
        psi01001_r, psi01001_i, psi01011_r, psi01011_i, 
        psi11001_r, psi11001_i, psi11011_r, psi11011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01100_r, psi01100_i, psi01110_r, psi01110_i, \
    psi11100_r, psi11100_i, psi11110_r, psi11110_i = _apply_2q_diag_gate(
        psi01100_r, psi01100_i, psi01110_r, psi01110_i, 
        psi11100_r, psi11100_i, psi11110_r, psi11110_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01101_r, psi01101_i, psi01111_r, psi01111_i, \
    psi11101_r, psi11101_i, psi11111_r, psi11111_i = _apply_2q_diag_gate(
        psi01101_r, psi01101_i, psi01111_r, psi01111_i, 
        psi11101_r, psi11101_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t2t3_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t2t3_for_4q(
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t2t3_for_4q(
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t2t4_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi00100_r, psi00100_i, \
    psi10000_r, psi10000_i, psi10100_r, psi10100_i = _apply_2q_diag_gate(
        psi00000_r, psi00000_i, psi00100_r, psi00100_i, 
        psi10000_r, psi10000_i, psi10100_r, psi10100_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00001_r, psi00001_i, psi00101_r, psi00101_i, \
    psi10001_r, psi10001_i, psi10101_r, psi10101_i = _apply_2q_diag_gate(
        psi00001_r, psi00001_i, psi00101_r, psi00101_i, 
        psi10001_r, psi10001_i, psi10101_r, psi10101_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00010_r, psi00010_i, psi00110_r, psi00110_i, \
    psi10010_r, psi10010_i, psi10110_r, psi10110_i = _apply_2q_diag_gate(
        psi00010_r, psi00010_i, psi00110_r, psi00110_i, 
        psi10010_r, psi10010_i, psi10110_r, psi10110_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00011_r, psi00011_i, psi00111_r, psi00111_i, \
    psi10011_r, psi10011_i, psi10111_r, psi10111_i = _apply_2q_diag_gate(
        psi00011_r, psi00011_i, psi00111_r, psi00111_i, 
        psi10011_r, psi10011_i, psi10111_r, psi10111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01000_r, psi01000_i, psi01100_r, psi01100_i, \
    psi11000_r, psi11000_i, psi11100_r, psi11100_i = _apply_2q_diag_gate(
        psi01000_r, psi01000_i, psi01100_r, psi01100_i, 
        psi11000_r, psi11000_i, psi11100_r, psi11100_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01001_r, psi01001_i, psi01101_r, psi01101_i, \
    psi11001_r, psi11001_i, psi11101_r, psi11101_i = _apply_2q_diag_gate(
        psi01001_r, psi01001_i, psi01101_r, psi01101_i, 
        psi11001_r, psi11001_i, psi11101_r, psi11101_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01010_r, psi01010_i, psi01110_r, psi01110_i, \
    psi11010_r, psi11010_i, psi11110_r, psi11110_i = _apply_2q_diag_gate(
        psi01010_r, psi01010_i, psi01110_r, psi01110_i, 
        psi11010_r, psi11010_i, psi11110_r, psi11110_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi01011_r, psi01011_i, psi01111_r, psi01111_i, \
    psi11011_r, psi11011_i, psi11111_r, psi11111_i = _apply_2q_diag_gate(
        psi01011_r, psi01011_i, psi01111_r, psi01111_i, 
        psi11011_r, psi11011_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

@triton.jit
def _apply_2q_diag_on_t3t4_for_5q(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi00000_r, psi00000_i, psi01000_r, psi01000_i, \
    psi10000_r, psi10000_i, psi11000_r, psi11000_i = _apply_2q_diag_gate(
        psi00000_r, psi00000_i, psi01000_r, psi01000_i, 
        psi10000_r, psi10000_i, psi11000_r, psi11000_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00001_r, psi00001_i, psi01001_r, psi01001_i, \
    psi10001_r, psi10001_i, psi11001_r, psi11001_i = _apply_2q_diag_gate(
        psi00001_r, psi00001_i, psi01001_r, psi01001_i, 
        psi10001_r, psi10001_i, psi11001_r, psi11001_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00010_r, psi00010_i, psi01010_r, psi01010_i, \
    psi10010_r, psi10010_i, psi11010_r, psi11010_i = _apply_2q_diag_gate(
        psi00010_r, psi00010_i, psi01010_r, psi01010_i, 
        psi10010_r, psi10010_i, psi11010_r, psi11010_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00011_r, psi00011_i, psi01011_r, psi01011_i, \
    psi10011_r, psi10011_i, psi11011_r, psi11011_i = _apply_2q_diag_gate(
        psi00011_r, psi00011_i, psi01011_r, psi01011_i, 
        psi10011_r, psi10011_i, psi11011_r, psi11011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00100_r, psi00100_i, psi01100_r, psi01100_i, \
    psi10100_r, psi10100_i, psi11100_r, psi11100_i = _apply_2q_diag_gate(
        psi00100_r, psi00100_i, psi01100_r, psi01100_i, 
        psi10100_r, psi10100_i, psi11100_r, psi11100_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00101_r, psi00101_i, psi01101_r, psi01101_i, \
    psi10101_r, psi10101_i, psi11101_r, psi11101_i = _apply_2q_diag_gate(
        psi00101_r, psi00101_i, psi01101_r, psi01101_i, 
        psi10101_r, psi10101_i, psi11101_r, psi11101_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00110_r, psi00110_i, psi01110_r, psi01110_i, \
    psi10110_r, psi10110_i, psi11110_r, psi11110_i = _apply_2q_diag_gate(
        psi00110_r, psi00110_i, psi01110_r, psi01110_i, 
        psi10110_r, psi10110_i, psi11110_r, psi11110_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi00111_r, psi00111_i, psi01111_r, psi01111_i, \
    psi10111_r, psi10111_i, psi11111_r, psi11111_i = _apply_2q_diag_gate(
        psi00111_r, psi00111_i, psi01111_r, psi01111_i, 
        psi10111_r, psi10111_i, psi11111_r, psi11111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i



@triton.jit
def _apply_n_1q2q_pauli_rotation_on_5q_device(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx, Ry
        if current_gate_id==0:
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(theta)
        else: # current_gate_id==1
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(theta)
        if local_target1_id==0: # acting on t0
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t0_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==1: # acting on t1
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==2: # acting on t2
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==3: # acting on t3
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        else: # local_target_id==4
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
    elif current_gate_id==2: # rz on t1
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(theta)
        if local_target1_id==0:
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t0_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U11_r, U11_i
            )
        elif local_target1_id==1: 
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t1_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U11_r, U11_i
            )
        elif local_target1_id==2: 
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t2_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U11_r, U11_i
            )
        elif local_target1_id==3: 
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t3_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U11_r, U11_i
            )        
        else:
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t4_for_5q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U11_r, U11_i
            )
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6:
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(theta)
        else: # current_gate_id==7
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(theta)
        if flag==3: # on t0t1, b011=3
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t1_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==5: # on t0t2, b101=5
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t2_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==9: # on t0t3, b1001=9
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t3_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==17: # on t0t4, b10001=17
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==6: # on t1t2, b0110=6
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t1t2_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==10: # on t1t3, b1010=10
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t1t3_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==18: # on t1t4, b10010=18
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t1t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==12: # on t2t3, b01100=12
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t2t3_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==20: # on t2t4, b10100=20
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t2t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        else: # if flag==24: # on t3t4, b11000=24
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t3t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
    else: # if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(theta)
        if flag==3: # on t0t1, b011=3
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==5: # on t0t2, b101=5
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==9: # on t0t3, b1001=9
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==17: # on t0t4, b10001=17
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==6: # on t1t2, b0110=6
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==10: # on t1t3, b1010=10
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==18: # on t1t4, b10010=18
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==12: # on t2t3, b01100=12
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==20: # on t2t4, b10100=20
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        else: # if flag==24: # on t3t4, b11000=24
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

#
@triton.jit
def _apply_n_1q2q_pauli_rotation_on_5q_device_v2(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx, Ry
        if current_gate_id==0:
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(theta)
        else: # current_gate_id==1
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(theta)
        # swap
        if local_target1_id==1: # acting on t1
            # swap between t0 and t1, ***10 and ***01, 
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t0_for_5q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, U00_i, U01_r, U01_i,
            U10_r, U10_i, U11_r, U11_i
        )
        # re-swap
        if local_target1_id==1: # acting on t1
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            # reswap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
    elif current_gate_id==2: # rz on t1
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(theta)
        # swap
        if local_target1_id==1: # acting on t1
            # swap between t0 and t1, ***10 and ***01
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t0_for_5q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, U00_i, U11_r, U11_i
        )
        # re-swap
        if local_target1_id==1: # acting on t1
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            # reswap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6:
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(theta)
        else: # current_gate_id==7
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(theta)
        if flag<=12: # 3(b00011),5(b00101),6(b00110)
            # swap
            if flag==5: # 00101 -> 00011 swap **101
                # **010<=>**100, **101<=>**011
                psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
                psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
                psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
                psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
                psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
                psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
                psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
                psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            elif flag==9: # 01001 -> 00011
                # *1*00 <=> *0*10, *1*01 <=> *0*11
                psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
                psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
                psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
                psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
                psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
                psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
                psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
                psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            elif flag==6: # 00110 -> 00011
                # **001, **010, **100, | **011, **101, **110
                # **100, **001, **010, | **101, **110, **011
                psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i
                psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i
                psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
                psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
                psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
                psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
                psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
                psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            elif flag==10: # 01010 -> 00011
                # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
                # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
                psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i
                psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i
                psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
                psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
                psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
                psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
                psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
                psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            elif flag==12: # 01100 -> 00011
                # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
                # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
                psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
                psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
                psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
                psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
                psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
                psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
                psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
                psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
                psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
                psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
                psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
                psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_pauli_rotation_on_t0t1_for_4q(
                psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
                psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
                psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
                psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t1_for_4q(
                psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
                psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
                psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
                psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
            # re-swap
            if flag==5: # 00101 -> 00011 swap **101
                # **010<=>**100, **101<=>**011
                # re-swap
                psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
                psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
                psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
                psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
                psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
                psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
                psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
                psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            elif flag==6: # 00110 -> 00011
                # **001, **010, **100, | **011, **101, **110
                # **100, **001, **010, | **101, **110, **011
                # re-swap
                psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
                psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
                psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
                psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
                psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
                psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
                psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i
                psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i
            elif flag==9: # 01001 -> 00011
                # *1*00 <=> *0*10, *1*01 <=> *0*11
                # re-swap
                psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
                psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
                psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
                psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
                psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
                psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
                psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
                psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            elif flag==10: # 01010 -> 00011
                # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
                # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
                # reswap
                psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
                psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
                psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
                psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
                psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
                psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
                psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i
                psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i
            elif flag==12: # 01100 -> 00011
                # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
                # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
                # re-swap
                psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
                psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
                psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
                psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
                psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
                psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
                psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
                psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
                psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
                psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
                psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
                psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==17: # on t0t4, b10001=17
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==18: # on t1t4, b10010=18
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t1t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==20: # on t2t4, b10100=20
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t2t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
        else: # if flag==24: # on t3t4, b11000=24
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t3t4_for_5q(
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
                U30_r, U30_i, U33_r, U33_i
            )
    else: # if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(theta)
        if flag<=12: # 3(b00011),5(b00101),6(b00110)
            # swap
            if flag==5: # 00101 -> 00011 swap **101
                # **010<=>**100, **101<=>**011
                psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
                psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
                psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
                psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
                psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
                psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
                psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
                psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            elif flag==9: # 01001 -> 00011
                # *1*00 <=> *0*10, *1*01 <=> *0*11
                psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
                psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
                psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
                psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
                psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
                psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
                psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
                psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            elif flag==6: # 00110 -> 00011
                # **001, **010, **100, | **011, **101, **110
                # **100, **001, **010, | **101, **110, **011
                psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i
                psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i
                psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
                psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
                psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
                psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
                psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
                psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            elif flag==10: # 01010 -> 00011
                # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
                # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
                psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i
                psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i
                psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
                psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
                psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
                psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
                psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
                psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
            elif flag==12: # 01100 -> 00011
                # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
                # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
                psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
                psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
                psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
                psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
                psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
                psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
                psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
                psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
                psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
                psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
                psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
                psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
            # re-swap
            if flag==5: # 00101 -> 00011 swap **101
                # **010<=>**100, **101<=>**011
                # re-swap
                psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
                psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
                psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
                psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
                psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
                psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
                psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
                psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
            elif flag==6: # 00110 -> 00011
                # **001, **010, **100, | **011, **101, **110
                # **100, **001, **010, | **101, **110, **011
                # re-swap
                psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
                psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
                psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
                psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
                psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
                psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
                psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i
                psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i
            elif flag==9: # 01001 -> 00011
                # *1*00 <=> *0*10, *1*01 <=> *0*11
                # re-swap
                psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
                psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
                psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
                psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
                psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
                psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
                psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
                psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
            elif flag==10: # 01010 -> 00011
                # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
                # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
                # reswap
                psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
                psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
                psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
                psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
                psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
                psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
                psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i
                psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i
            elif flag==12: # 01100 -> 00011
                # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
                # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
                # re-swap
                psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
                psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
                psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
                psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
                psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
                psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
                psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
                psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
                psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
                psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
                psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
                psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==17: # on t0t4, b10001=17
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==18: # on t1t4, b10010=18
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        elif flag==20: # on t2t4, b10100=20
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
        else: # if flag==24: # on t3t4, b11000=24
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
                U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
            )
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i

#
@triton.jit
def _apply_n_1q2q_pauli_rotation_on_5q_device_faster_compile(
    psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
    psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
    psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
    psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
    psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
    psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
    psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
    psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
    theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id<=1: # Rx, Ry
        if current_gate_id==0:
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(theta)
        else: # current_gate_id==1
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(theta)
        # swap
        if local_target1_id==1: # acting on t1
            # swap between t0 and t1, ***10 and ***01, 
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_gate_on_t0_for_5q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, U00_i, U01_r, U01_i,
            U10_r, U10_i, U11_r, U11_i
        )
        # re-swap
        if local_target1_id==1: # acting on t1
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            # reswap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
    elif current_gate_id==2: # rz on t1
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(theta)
        # swap
        if local_target1_id==1: # acting on t1
            # swap between t0 and t1, ***10 and ***01
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_1q_diag_gate_on_t0_for_5q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, U00_i, U11_r, U11_i
        )
        # re-swap
        if local_target1_id==1: # acting on t1
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi00001_r, psi00001_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00101_r, psi00101_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01101_r, psi01101_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11101_r, psi11101_i
        elif local_target1_id==2:
            # reswap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01001_r, psi01001_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11001_r, psi11001_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif local_target1_id==3:
            # reswap
            psi00001_r, psi00001_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i
            psi10011_r, psi10011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10101_r, psi10101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i
            psi10111_r, psi10111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif local_target1_id==4:
            # reswap
            psi00001_r, psi00001_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i
            psi00011_r, psi00011_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00101_r, psi00101_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i
            psi00111_r, psi00111_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01001_r, psi01001_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i
            psi01011_r, psi01011_i, psi11010_r, psi11010_i = psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01101_r, psi01101_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i
            psi01111_r, psi01111_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi01111_r, psi01111_i
    elif current_gate_id<=7: # rxx, ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        if current_gate_id==6:
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(theta)
        else: # current_gate_id==7
            U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
            U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(theta)
        # swap
        if flag==5: # 00101 -> 00011 swap **101
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
        elif flag==9: # 01001 -> 00011
            # *1*00 <=> *0*10, *1*01 <=> *0*11
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
        elif flag==17: # 10001 -> 00011
            # 1**01 -> 0**11, 1**00 -> 0**10
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
        elif flag==6: # 00110 -> 00011
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i
            psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i
            psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
            psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
        elif flag==10: # 01010 -> 00011
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
        elif flag==18: # 10010 -> 00011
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
        elif flag==12: # 01100 -> 00011
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==20: # 10100 -> 00011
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
        elif flag==24: # 11000 -> 00011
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
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_pauli_rotation_on_t0t1_for_5q(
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
            U30_r, U30_i, U33_r, U33_i
        )
        # re-swap
        if flag==5: # 00101 -> 00011 swap **101
            # **010<=>**100, **101<=>**011
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
        elif flag==9: # 01001 -> 00011
            # *1*00 <=> *0*10, *1*01 <=> *0*11
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
        elif flag==17: # 10001 -> 00011
            # 1**01 -> 0**11, 1**00 -> 0**10
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
        elif flag==6: # 00110 -> 00011
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==10: # 01010 -> 00011
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif flag==18: # 10010 -> 00011
            # 0**01, 0**10, 1**00, | 0**11, 1**01, 1**10
            # 1**00, 0**01, 0**10, | 1**01, 1**10, 0**11
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            psi00011_r, psi00011_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi01111_r, psi01111_i
        elif flag==12: # 01100 -> 00011
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==20: # 10100 -> 00011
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
        elif flag==24: # 11000 -> 00011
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
    else: # if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(theta)
        # swap
        if flag==5: # 00101 -> 00011 swap **101
            # **010<=>**100, **101<=>**011
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            # psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            # psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            # psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            # psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
        elif flag==9: # 01001 -> 00011
            # *1*00 <=> *0*10, *1*01 <=> *0*11
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            # psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            # psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            # psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            # psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
        elif flag==17: # 10001 -> 00011
            # 1**01 -> 0**11, 1**00 -> 0**10
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
        elif flag==6: # 00110 -> 00011
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i
            psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            # psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
            # psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
            # psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            # psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
        elif flag==10: # 01010 -> 00011
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i = psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            # psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
            # psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
            # psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            # psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
        elif flag==18: # 10010 -> 00011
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
        elif flag==12: # 01100 -> 00011
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            # psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            # psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            # psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            # psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            # psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            # psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==20: # 10100 -> 00011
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
        elif flag==24: # 11000 -> 00011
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
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i = _apply_2q_diag_on_t0t1_for_4q(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
        )
        if flag==5: # 00101 -> 00011 swap **101
            # **010<=>**100, **101<=>**011
            # re-swap
            psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            # swap
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
        elif flag==9: # 01001 -> 00011
            # *1*00 <=> *0*10, *1*01 <=> *0*11
            # re-swap
            psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            # swap
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
        elif flag==6: # 00110 -> 00011
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            # re-swap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
            psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
            # swap
            psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i
            psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
        elif flag==10: # 01010 -> 00011
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            # reswap
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
            # swap
            psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i
        elif flag==12: # 01100 -> 00011
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            # re-swap
            psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            # swap
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_2q_diag_on_t0t1_for_4q(
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
        )
        # re-swap
        if flag==5: # 00101 -> 00011 swap **101
            # **010<=>**100, **101<=>**011
            # psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00010_r, psi00010_i
            # psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01010_r, psi01010_i
            # psi00101_r, psi00101_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi00101_r, psi00101_i
            # psi01101_r, psi01101_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi01101_r, psi01101_i
            psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10010_r, psi10010_i
            psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11010_r, psi11010_i
            psi10101_r, psi10101_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi10101_r, psi10101_i
            psi11101_r, psi11101_i, psi11011_r, psi11011_i = psi11011_r, psi11011_i, psi11101_r, psi11101_i
        elif flag==9: # 01001 -> 00011
            # *1*00 <=> *0*10, *1*01 <=> *0*11
            # psi01000_r, psi01000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi01000_r, psi01000_i
            # psi01100_r, psi01100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi01100_r, psi01100_i
            # psi01001_r, psi01001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi01001_r, psi01001_i
            # psi01101_r, psi01101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi01101_r, psi01101_i
            psi11000_r, psi11000_i, psi10010_r, psi10010_i = psi10010_r, psi10010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi10110_r, psi10110_i = psi10110_r, psi10110_i, psi11100_r, psi11100_i
            psi11001_r, psi11001_i, psi10011_r, psi10011_i = psi10011_r, psi10011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi10111_r, psi10111_i = psi10111_r, psi10111_i, psi11101_r, psi11101_i
        elif flag==17: # 10001 -> 00011
            # 1**01 -> 0**11, 1**00 -> 0**10
            psi10000_r, psi10000_i, psi00010_r, psi00010_i = psi00010_r, psi00010_i, psi10000_r, psi10000_i
            psi10100_r, psi10100_i, psi00110_r, psi00110_i = psi00110_r, psi00110_i, psi10100_r, psi10100_i
            psi11000_r, psi11000_i, psi01010_r, psi01010_i = psi01010_r, psi01010_i, psi11000_r, psi11000_i
            psi11100_r, psi11100_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi11100_r, psi11100_i
            psi10001_r, psi10001_i, psi00011_r, psi00011_i = psi00011_r, psi00011_i, psi10001_r, psi10001_i
            psi10101_r, psi10101_i, psi00111_r, psi00111_i = psi00111_r, psi00111_i, psi10101_r, psi10101_i
            psi11001_r, psi11001_i, psi01011_r, psi01011_i = psi01011_r, psi01011_i, psi11001_r, psi11001_i
            psi11101_r, psi11101_i, psi01111_r, psi01111_i = psi01111_r, psi01111_i, psi11101_r, psi11101_i
        elif flag==6: # 00110 -> 00011
            # **001, **010, **100, | **011, **101, **110
            # **100, **001, **010, | **101, **110, **011
            # psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            # psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            # psi00011_r, psi00011_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i = psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00011_r, psi00011_i
            # psi01011_r, psi01011_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i
            psi10011_r, psi10011_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10011_r, psi10011_i
            psi11011_r, psi11011_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==10: # 01010 -> 00011
            # *0*01, *0*10, *1*00, | *0*11, *1*01, *1*10
            # *1*00, *0*01, *0*10, | *1*01, *1*10, *0*11
            # psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            # psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            # psi00011_r, psi00011_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i = psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi00011_r, psi00011_i
            # psi00111_r, psi00111_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i = psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi00111_r, psi00111_i
            psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i
            psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i
            psi10011_r, psi10011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi10011_r, psi10011_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi10111_r, psi10111_i
        elif flag==18: # 10010 -> 00011
            # 0**01, 0**10, 1**00, | 0**11, 1**01, 1**10
            # 1**00, 0**01, 0**10, | 1**01, 1**10, 0**11
            psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi10000_r, psi10000_i = psi10000_r, psi10000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i
            psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i
            psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i
            psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i
            psi00011_r, psi00011_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i = psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi00011_r, psi00011_i
            psi00111_r, psi00111_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i = psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi00111_r, psi00111_i
            psi01011_r, psi01011_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i = psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi01011_r, psi01011_i
            psi01111_r, psi01111_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i = psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi01111_r, psi01111_i
        elif flag==12: # 01100 -> 00011
            # *0001, *0100, | *0010, *1000, | *0011, *1100, | *0110, *1001, | *0111, *1101, | *1011, *1110
            # *0100, *0001, | *1000, *0010, | *1100, *0011, | *1001, *0110, | *1101, *0111, | *1110, *1011
            # psi00001_r, psi00001_i, psi00100_r, psi00100_i = psi00100_r, psi00100_i, psi00001_r, psi00001_i
            # psi00010_r, psi00010_i, psi01000_r, psi01000_i = psi01000_r, psi01000_i, psi00010_r, psi00010_i
            # psi00011_r, psi00011_i, psi01100_r, psi01100_i = psi01100_r, psi01100_i, psi00011_r, psi00011_i
            # psi00110_r, psi00110_i, psi01001_r, psi01001_i = psi01001_r, psi01001_i, psi00110_r, psi00110_i
            # psi00111_r, psi00111_i, psi01101_r, psi01101_i = psi01101_r, psi01101_i, psi00111_r, psi00111_i
            # psi01011_r, psi01011_i, psi01110_r, psi01110_i = psi01110_r, psi01110_i, psi01011_r, psi01011_i
            psi10001_r, psi10001_i, psi10100_r, psi10100_i = psi10100_r, psi10100_i, psi10001_r, psi10001_i
            psi10010_r, psi10010_i, psi11000_r, psi11000_i = psi11000_r, psi11000_i, psi10010_r, psi10010_i
            psi10011_r, psi10011_i, psi11100_r, psi11100_i = psi11100_r, psi11100_i, psi10011_r, psi10011_i
            psi10110_r, psi10110_i, psi11001_r, psi11001_i = psi11001_r, psi11001_i, psi10110_r, psi10110_i
            psi10111_r, psi10111_i, psi11101_r, psi11101_i = psi11101_r, psi11101_i, psi10111_r, psi10111_i
            psi11011_r, psi11011_i, psi11110_r, psi11110_i = psi11110_r, psi11110_i, psi11011_r, psi11011_i
        elif flag==20: # 10100 -> 00011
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
        elif flag==24: # 11000 -> 00011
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
    return psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
           psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
           psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
           psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
           psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
           psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
           psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
           psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i


@triton.jit
def _apply_n_consecutive_1q2q_pauli_rotation_gates_on_5q_kernel(
    state_vec_ptr,
    theta_ptr, 
    raw_gate_id_ptr, # gate IDs
    output_ptr,
    n_qubits, 
    t0, t1, t2, t3, t4, 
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
    transforms_per_batch = 1<<(n_qubits - 5)
    mask = offset < transforms_per_batch

    # 0,1,2
    # b1000=8 <= b1
    in_batch_idx = offset    
    idx00000_in_batch = _insert_zeros_5q(in_batch_idx, t0, t1, t2, t3, t4)
    
    state_vec_dim = 1 << n_qubits
    idx00000 = batch_idx * state_vec_dim + idx00000_in_batch
    idx00001 = idx00000 | (1 << t0)
    idx00010 = idx00000 | (1 << t1)
    idx00011 = idx00001 | (1 << t1)
    idx00100 = idx00000 | (1 << t2)
    idx00101 = idx00100 | (1 << t0)
    idx00110 = idx00100 | (1 << t1)
    idx00111 = idx00101 | (1 << t1)
    idx01000 = idx00000 | (1 << t3)
    idx01001 = idx01000 | (1 << t0)
    idx01010 = idx01000 | (1 << t1)
    idx01011 = idx01001 | (1 << t1)
    idx01100 = idx01000 | (1 << t2)
    idx01101 = idx01100 | (1 << t0)
    idx01110 = idx01100 | (1 << t1)
    idx01111 = idx01101 | (1 << t1)

    idx10000 = idx00000 | (1 << t4)
    idx10001 = idx10000 | (1 << t0)
    idx10010 = idx10000 | (1 << t1)
    idx10011 = idx10001 | (1 << t1)
    idx10100 = idx10000 | (1 << t2)
    idx10101 = idx10100 | (1 << t0)
    idx10110 = idx10100 | (1 << t1)
    idx10111 = idx10101 | (1 << t1)
    idx11000 = idx10000 | (1 << t3)
    idx11001 = idx11000 | (1 << t0)
    idx11010 = idx11000 | (1 << t1)
    idx11011 = idx11001 | (1 << t1)
    idx11100 = idx11000 | (1 << t2)
    idx11101 = idx11100 | (1 << t0)
    idx11110 = idx11100 | (1 << t1)
    idx11111 = idx11101 | (1 << t1)

    psi00000_ptr = state_vec_ptr + 2 * idx00000
    psi00001_ptr = state_vec_ptr + 2 * idx00001
    psi00010_ptr = state_vec_ptr + 2 * idx00010
    psi00011_ptr = state_vec_ptr + 2 * idx00011
    psi00100_ptr = state_vec_ptr + 2 * idx00100
    psi00101_ptr = state_vec_ptr + 2 * idx00101
    psi00110_ptr = state_vec_ptr + 2 * idx00110
    psi00111_ptr = state_vec_ptr + 2 * idx00111
    psi01000_ptr = state_vec_ptr + 2 * idx01000
    psi01001_ptr = state_vec_ptr + 2 * idx01001
    psi01010_ptr = state_vec_ptr + 2 * idx01010
    psi01011_ptr = state_vec_ptr + 2 * idx01011
    psi01100_ptr = state_vec_ptr + 2 * idx01100
    psi01101_ptr = state_vec_ptr + 2 * idx01101
    psi01110_ptr = state_vec_ptr + 2 * idx01110
    psi01111_ptr = state_vec_ptr + 2 * idx01111

    psi10000_ptr = state_vec_ptr + 2 * idx10000
    psi10001_ptr = state_vec_ptr + 2 * idx10001
    psi10010_ptr = state_vec_ptr + 2 * idx10010
    psi10011_ptr = state_vec_ptr + 2 * idx10011
    psi10100_ptr = state_vec_ptr + 2 * idx10100
    psi10101_ptr = state_vec_ptr + 2 * idx10101
    psi10110_ptr = state_vec_ptr + 2 * idx10110
    psi10111_ptr = state_vec_ptr + 2 * idx10111
    psi11000_ptr = state_vec_ptr + 2 * idx11000
    psi11001_ptr = state_vec_ptr + 2 * idx11001
    psi11010_ptr = state_vec_ptr + 2 * idx11010
    psi11011_ptr = state_vec_ptr + 2 * idx11011
    psi11100_ptr = state_vec_ptr + 2 * idx11100
    psi11101_ptr = state_vec_ptr + 2 * idx11101
    psi11110_ptr = state_vec_ptr + 2 * idx11110
    psi11111_ptr = state_vec_ptr + 2 * idx11111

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
        local_target2_id = (current_raw_gate_id >> 16) & 255
        psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i, \
        psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, \
        psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i, \
        psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, \
        psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i, \
        psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, \
        psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i, \
        psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i  = _apply_n_1q2q_pauli_rotation_on_5q_device_faster_compile(
            psi00000_r, psi00000_i, psi00001_r, psi00001_i, psi00010_r, psi00010_i, psi00011_r, psi00011_i,
            psi00100_r, psi00100_i, psi00101_r, psi00101_i, psi00110_r, psi00110_i, psi00111_r, psi00111_i, 
            psi01000_r, psi01000_i, psi01001_r, psi01001_i, psi01010_r, psi01010_i, psi01011_r, psi01011_i,
            psi01100_r, psi01100_i, psi01101_r, psi01101_i, psi01110_r, psi01110_i, psi01111_r, psi01111_i, 
            psi10000_r, psi10000_i, psi10001_r, psi10001_i, psi10010_r, psi10010_i, psi10011_r, psi10011_i,
            psi10100_r, psi10100_i, psi10101_r, psi10101_i, psi10110_r, psi10110_i, psi10111_r, psi10111_i, 
            psi11000_r, psi11000_i, psi11001_r, psi11001_i, psi11010_r, psi11010_i, psi11011_r, psi11011_i,
            psi11100_r, psi11100_i, psi11101_r, psi11101_i, psi11110_r, psi11110_i, psi11111_r, psi11111_i, 
            theta, current_gate_id, local_target1_id, local_target2_id
        )

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out00000_ptr = out_ptr + 2 * idx00000
    out00001_ptr = out_ptr + 2 * idx00001
    out00010_ptr = out_ptr + 2 * idx00010
    out00011_ptr = out_ptr + 2 * idx00011
    out00100_ptr = out_ptr + 2 * idx00100
    out00101_ptr = out_ptr + 2 * idx00101
    out00110_ptr = out_ptr + 2 * idx00110
    out00111_ptr = out_ptr + 2 * idx00111
    out01000_ptr = out_ptr + 2 * idx01000
    out01001_ptr = out_ptr + 2 * idx01001
    out01010_ptr = out_ptr + 2 * idx01010
    out01011_ptr = out_ptr + 2 * idx01011
    out01100_ptr = out_ptr + 2 * idx01100
    out01101_ptr = out_ptr + 2 * idx01101
    out01110_ptr = out_ptr + 2 * idx01110
    out01111_ptr = out_ptr + 2 * idx01111

    out10000_ptr = out_ptr + 2 * idx10000
    out10001_ptr = out_ptr + 2 * idx10001
    out10010_ptr = out_ptr + 2 * idx10010
    out10011_ptr = out_ptr + 2 * idx10011
    out10100_ptr = out_ptr + 2 * idx10100
    out10101_ptr = out_ptr + 2 * idx10101
    out10110_ptr = out_ptr + 2 * idx10110
    out10111_ptr = out_ptr + 2 * idx10111
    out11000_ptr = out_ptr + 2 * idx11000
    out11001_ptr = out_ptr + 2 * idx11001
    out11010_ptr = out_ptr + 2 * idx11010
    out11011_ptr = out_ptr + 2 * idx11011
    out11100_ptr = out_ptr + 2 * idx11100
    out11101_ptr = out_ptr + 2 * idx11101
    out11110_ptr = out_ptr + 2 * idx11110
    out11111_ptr = out_ptr + 2 * idx11111

    tl.store(out00000_ptr,   psi00000_r, mask=mask)
    tl.store(out00000_ptr+1, psi00000_i, mask=mask)
    tl.store(out00001_ptr,   psi00001_r, mask=mask)
    tl.store(out00001_ptr+1, psi00001_i, mask=mask)
    tl.store(out00010_ptr,   psi00010_r, mask=mask)
    tl.store(out00010_ptr+1, psi00010_i, mask=mask)
    tl.store(out00011_ptr,   psi00011_r, mask=mask)
    tl.store(out00011_ptr+1, psi00011_i, mask=mask)
    tl.store(out00100_ptr,   psi00100_r, mask=mask)
    tl.store(out00100_ptr+1, psi00100_i, mask=mask)
    tl.store(out00101_ptr,   psi00101_r, mask=mask)
    tl.store(out00101_ptr+1, psi00101_i, mask=mask)
    tl.store(out00110_ptr,   psi00110_r, mask=mask)
    tl.store(out00110_ptr+1, psi00110_i, mask=mask)
    tl.store(out00111_ptr,   psi00111_r, mask=mask)
    tl.store(out00111_ptr+1, psi00111_i, mask=mask)
    tl.store(out01000_ptr,   psi01000_r, mask=mask)
    tl.store(out01000_ptr+1, psi01000_i, mask=mask)
    tl.store(out01001_ptr,   psi01001_r, mask=mask)
    tl.store(out01001_ptr+1, psi01001_i, mask=mask)
    tl.store(out01010_ptr,   psi01010_r, mask=mask)
    tl.store(out01010_ptr+1, psi01010_i, mask=mask)
    tl.store(out01011_ptr,   psi01011_r, mask=mask)
    tl.store(out01011_ptr+1, psi01011_i, mask=mask)
    tl.store(out01100_ptr,   psi01100_r, mask=mask)
    tl.store(out01100_ptr+1, psi01100_i, mask=mask)
    tl.store(out01101_ptr,   psi01101_r, mask=mask)
    tl.store(out01101_ptr+1, psi01101_i, mask=mask)
    tl.store(out01110_ptr,   psi01110_r, mask=mask)
    tl.store(out01110_ptr+1, psi01110_i, mask=mask)
    tl.store(out01111_ptr,   psi01111_r, mask=mask)
    tl.store(out01111_ptr+1, psi01111_i, mask=mask)

    tl.store(out10000_ptr,   psi10000_r, mask=mask)
    tl.store(out10000_ptr+1, psi10000_i, mask=mask)
    tl.store(out10001_ptr,   psi10001_r, mask=mask)
    tl.store(out10001_ptr+1, psi10001_i, mask=mask)
    tl.store(out10010_ptr,   psi10010_r, mask=mask)
    tl.store(out10010_ptr+1, psi10010_i, mask=mask)
    tl.store(out10011_ptr,   psi10011_r, mask=mask)
    tl.store(out10011_ptr+1, psi10011_i, mask=mask)
    tl.store(out10100_ptr,   psi10100_r, mask=mask)
    tl.store(out10100_ptr+1, psi10100_i, mask=mask)
    tl.store(out10101_ptr,   psi10101_r, mask=mask)
    tl.store(out10101_ptr+1, psi10101_i, mask=mask)
    tl.store(out10110_ptr,   psi10110_r, mask=mask)
    tl.store(out10110_ptr+1, psi10110_i, mask=mask)
    tl.store(out10111_ptr,   psi10111_r, mask=mask)
    tl.store(out10111_ptr+1, psi10111_i, mask=mask)
    tl.store(out11000_ptr,   psi11000_r, mask=mask)
    tl.store(out11000_ptr+1, psi11000_i, mask=mask)
    tl.store(out11001_ptr,   psi11001_r, mask=mask)
    tl.store(out11001_ptr+1, psi11001_i, mask=mask)
    tl.store(out11010_ptr,   psi11010_r, mask=mask)
    tl.store(out11010_ptr+1, psi11010_i, mask=mask)
    tl.store(out11011_ptr,   psi11011_r, mask=mask)
    tl.store(out11011_ptr+1, psi11011_i, mask=mask)
    tl.store(out11100_ptr,   psi11100_r, mask=mask)
    tl.store(out11100_ptr+1, psi11100_i, mask=mask)
    tl.store(out11101_ptr,   psi11101_r, mask=mask)
    tl.store(out11101_ptr+1, psi11101_i, mask=mask)
    tl.store(out11110_ptr,   psi11110_r, mask=mask)
    tl.store(out11110_ptr+1, psi11110_i, mask=mask)
    tl.store(out11111_ptr,   psi11111_r, mask=mask)
    tl.store(out11111_ptr+1, psi11111_i, mask=mask)


def functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_5q_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        raw_gate_id_list: list[int], 
        n_qubits: int, 
        t0: int, t1: int, t2: int, t3: int, t4: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(raw_gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 5)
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
    
    # block_size, warp_size = 256, 16 # Number of registers used in Forward: 128, Spill loads: 106
    block_size, warp_size = 256, 8 # Number of registers used in Forward: 255, Spill loads: 8
    # block_size, warp_size = 128, 8 # Number of registers used in Forward: 255, Spill loads: 8
    # block_size, warp_size = 128, 4 # Number of registers used in Forward: 255, Spill loads: 8
    
    
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    
    triton_kernel = _apply_n_consecutive_1q2q_pauli_rotation_gates_on_5q_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        raw_gate_id_tensor, 
        output_fp,
        n_qubits, 
        t0, t1, t2, t3, t4, 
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
