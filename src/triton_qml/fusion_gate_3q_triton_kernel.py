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

@triton.jit
def _insert_zeros_3q(idx, t0, t1, t2):
    """
    バッチ内のオフセットインデックスに対し、
    指定されたターゲット位置(t0, t1, t2)に '0' を挿入して拡張したインデックスを返す。
    ただし、t0 < t1 < t2
    """
    idx = _insert_zero(idx, t0)
    idx = _insert_zero(idx, t1)
    idx = _insert_zero(idx, t2)
    return idx

# t0 < t1 < t2
# =================================================================
# t0 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t0_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi000_r, psi000_i, psi001_r, psi001_i = _apply_1q_gate( psi000_r, psi000_i, psi001_r, psi001_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_gate( psi010_r, psi010_i, psi011_r, psi011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_gate( psi100_r, psi100_i, psi101_r, psi101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

# t0 用の対角ゲートラッパー
# =================================================================
# t0 にdiagonal 1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_diag_gate_on_t0_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi000_r, psi000_i, psi001_r, psi001_i = _apply_1q_diag_gate( psi000_r, psi000_i, psi001_r, psi001_i, U00_r, U00_i, U11_r, U11_i)
    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_diag_gate( psi010_r, psi010_i, psi011_r, psi011_i, U00_r, U00_i, U11_r, U11_i)
    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_diag_gate( psi100_r, psi100_i, psi101_r, psi101_i, U00_r, U00_i, U11_r, U11_i)
    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

# =================================================================
# t1 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t1_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi000_r, psi000_i, psi010_r, psi010_i = _apply_1q_gate(psi000_r, psi000_i, psi010_r, psi010_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_gate(psi001_r, psi001_i, psi011_r, psi011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_gate(psi100_r, psi100_i, psi110_r, psi110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

# t2 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t1_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi000_r, psi000_i, psi010_r, psi010_i = _apply_1q_diag_gate( psi000_r, psi000_i, psi010_r, psi010_i, U00_r, U00_i, U11_r, U11_i)
    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_diag_gate( psi001_r, psi001_i, psi011_r, psi011_i, U00_r, U00_i, U11_r, U11_i)
    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_diag_gate( psi100_r, psi100_i, psi110_r, psi110_i, U00_r, U00_i, U11_r, U11_i)
    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_diag_gate( psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

# =================================================================
# t2 に1Qゲートを適用するラッパー
# =================================================================
@triton.jit
def _apply_1q_gate_on_t2_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    psi000_r, psi000_i, psi100_r, psi100_i = _apply_1q_gate(psi000_r, psi000_i, psi100_r, psi100_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_gate(psi001_r, psi001_i, psi101_r, psi101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_gate(psi010_r, psi010_i, psi110_r, psi110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

# t2 用の対角ゲートラッパー
@triton.jit
def _apply_1q_diag_gate_on_t2_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U11_r, U11_i
):
    psi000_r, psi000_i, psi100_r, psi100_i = _apply_1q_diag_gate( psi000_r, psi000_i, psi100_r, psi100_i, U00_r, U00_i, U11_r, U11_i)
    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_diag_gate( psi001_r, psi001_i, psi101_r, psi101_i, U00_r, U00_i, U11_r, U11_i)
    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_diag_gate( psi010_r, psi010_i, psi110_r, psi110_i, U00_r, U00_i, U11_r, U11_i)
    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_diag_gate( psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i


@triton.jit
def _apply_2q_pauli_rotation_on_t0t1_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i, 
    U30_r, U30_i, U33_r, U33_i
):
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i = _apply_2q_pauli_rotation_gate(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi010_r, psi010_i, psi011_r, psi011_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_pauli_rotation_gate(
        psi100_r, psi100_i, psi101_r, psi101_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t1t2_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i, 
    U30_r, U30_i, U33_r, U33_i
):
    psi000_r, psi000_i, psi010_r, psi010_i, psi100_r, psi100_i, psi110_r, psi110_i = _apply_2q_pauli_rotation_gate(
        psi000_r, psi000_i, psi010_r, psi010_i, 
        psi100_r, psi100_i, psi110_r, psi110_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi001_r, psi001_i, psi011_r, psi011_i, psi101_r, psi101_i, psi111_r, psi111_i = _apply_2q_pauli_rotation_gate(
        psi001_r, psi001_i, psi011_r, psi011_i, 
        psi101_r, psi101_i, psi111_r, psi111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

@triton.jit
def _apply_2q_pauli_rotation_on_t0t2_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U03_r, U03_i,
    U11_r, U11_i, U12_r, U12_i, 
    U21_r, U21_i, U22_r, U22_i, 
    U30_r, U30_i, U33_r, U33_i
):
    psi000_r, psi000_i, psi001_r, psi001_i, psi100_r, psi100_i, psi101_r, psi101_i = _apply_2q_pauli_rotation_gate(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi100_r, psi100_i, psi101_r, psi101_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    psi010_r, psi010_i, psi011_r, psi011_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_pauli_rotation_gate(
        psi010_r, psi010_i, psi011_r, psi011_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        U00_r, U00_i, U03_r, U03_i,
        U11_r, U11_i, U12_r, U12_i, 
        U21_r, U21_i, U22_r, U22_i, 
        U30_r, U30_i, U33_r, U33_i
    )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

@triton.jit
def _apply_2q_diag_on_t0t1_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
):
    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i = _apply_2q_diag_gate(
        psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_gate(
        psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i
    )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

@triton.jit
def _apply_2q_diag_on_t1t2_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi000_r, psi000_i, psi010_r, psi010_i, psi100_r, psi100_i, psi110_r, psi110_i = _apply_2q_diag_gate(
        psi000_r, psi000_i, psi010_r, psi010_i, 
        psi100_r, psi100_i, psi110_r, psi110_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi001_r, psi001_i, psi011_r, psi011_i, psi101_r, psi101_i, psi111_r, psi111_i = _apply_2q_diag_gate(
        psi001_r, psi001_i, psi011_r, psi011_i, 
        psi101_r, psi101_i, psi111_r, psi111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i

@triton.jit
def _apply_2q_diag_on_t0t2_for_3q(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i, 
    U00_r, U00_i, U11_r, U11_i, 
    U22_r, U22_i, U33_r, U33_i
):
    psi000_r, psi000_i, psi001_r, psi001_i, psi100_r, psi100_i, psi101_r, psi101_i = _apply_2q_diag_gate(
        psi000_r, psi000_i, psi001_r, psi001_i, 
        psi100_r, psi100_i, psi101_r, psi101_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    psi010_r, psi010_i, psi011_r, psi011_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_gate(
        psi010_r, psi010_i, psi011_r, psi011_i, 
        psi110_r, psi110_i, psi111_r, psi111_i, 
        U00_r, U00_i, U11_r, U11_i, 
        U22_r, U22_i, U33_r, U33_i
    )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i


@triton.jit
def _apply_n_1q2q_pauli_rotation_on_3q_device(
    psi000_r, psi000_i, psi001_r, psi001_i, 
    psi010_r, psi010_i, psi011_r, psi011_i,
    psi100_r, psi100_i, psi101_r, psi101_i, 
    psi110_r, psi110_i, psi111_r, psi111_i,
    theta, current_gate_id, local_target1_id, local_target2_id
):
    if current_gate_id==0: # Rx 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(theta)
        if local_target1_id==0: # acting on t1
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_gate_on_t0_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==1: # acting on t2
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_gate_on_t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        else: # if local_target_id==0: # acting on t3
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_gate_on_t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
    elif current_gate_id==1: # Ry
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(theta)
        if local_target1_id==0: # acting on t1
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_gate_on_t0_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif local_target1_id==1: # acting on t2
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_gate_on_t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        else: # if local_target_id==2: # acting on t3
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_gate_on_t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
    elif current_gate_id==2: # rz on t1
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(theta)
        if local_target1_id==0: 
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_diag_gate_on_t0_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i
            )
        elif local_target1_id==1: 
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_diag_gate_on_t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i
            )
        else: # if local_target_id==2: 
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_1q_diag_gate_on_t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i
        )
    elif current_gate_id==6: # rxx
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
        U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Rxx_matrix(theta)
        if flag==3: # on t1t2, b011=3
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==6: # on t2t3, b110=6
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t1t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
        else: # on t3t1, b101=5
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
    elif current_gate_id==7: # ryy
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U03_r, U03_i, U11_r, U11_i, U12_r, U12_i, \
        U21_r, U21_i, U22_r, U22_i, U30_r, U30_i, U33_r, U33_i = _create_Ryy_matrix(theta)
        if flag==3: # on t1t2, b011=3
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
        elif flag==6: # on t2t3, b110=6
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t1t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
        else: # on t3t1, b101=5
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i  = _apply_2q_pauli_rotation_on_t0t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U03_r, U03_i,
                U11_r, U11_i, U12_r, U12_i, 
                U21_r, U21_i, U22_r, U22_i, 
                U30_r, U30_i, U33_r, U33_i
            )
    else: # if current_gate_id==8: # rzz
        flag = (1<<local_target1_id)|(1<<local_target2_id) # used for Rxx, Ryy, Rzz
        U00_r, U00_i, U11_r, U11_i, U22_r, U22_i, U33_r, U33_i = _create_Rzz_diag_vec(theta)
        if flag == 3: # b011=3
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_on_t0t1_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        elif flag==6: # b110=6
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_on_t1t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
        else: # b101=5
            psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_2q_diag_on_t0t2_for_3q(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                U00_r, U00_i, U11_r, U11_i, 
                U22_r, U22_i, U33_r, U33_i
            )
    return psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
           psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i


@triton.jit
def _apply_n_consecutive_1q2q_pauli_rotation_gates_on_3q_kernel(
    state_vec_ptr,
    theta_ptr, 
    raw_gate_id_ptr, # gate IDs
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    smaller_target_qubit_t1, 
    mid_target_qubit_t2, 
    larger_target_qubit_t3, 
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
    transforms_per_batch = 1<<(n_qubits - 3)
    mask = offset < transforms_per_batch

    # 0,1,2
    # b1000=8 <= b1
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

    psi000_ptr = state_vec_ptr + 2 * idx000
    psi001_ptr = state_vec_ptr + 2 * idx001
    psi010_ptr = state_vec_ptr + 2 * idx010
    psi011_ptr = state_vec_ptr + 2 * idx011
    psi100_ptr = state_vec_ptr + 2 * idx100
    psi101_ptr = state_vec_ptr + 2 * idx101
    psi110_ptr = state_vec_ptr + 2 * idx110
    psi111_ptr = state_vec_ptr + 2 * idx111

    psi000_r, psi000_i = tl.load(psi000_ptr, mask=mask, other=0.0), tl.load(psi000_ptr+1, mask=mask, other=0.0)
    psi001_r, psi001_i = tl.load(psi001_ptr, mask=mask, other=0.0), tl.load(psi001_ptr+1, mask=mask, other=0.0)
    psi010_r, psi010_i = tl.load(psi010_ptr, mask=mask, other=0.0), tl.load(psi010_ptr+1, mask=mask, other=0.0)
    psi011_r, psi011_i = tl.load(psi011_ptr, mask=mask, other=0.0), tl.load(psi011_ptr+1, mask=mask, other=0.0)
    psi100_r, psi100_i = tl.load(psi100_ptr, mask=mask, other=0.0), tl.load(psi100_ptr+1, mask=mask, other=0.0)
    psi101_r, psi101_i = tl.load(psi101_ptr, mask=mask, other=0.0), tl.load(psi101_ptr+1, mask=mask, other=0.0)
    psi110_r, psi110_i = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
    psi111_r, psi111_i = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)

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
        psi000_r, psi000_i, psi001_r, psi001_i, \
        psi010_r, psi010_i, psi011_r, psi011_i, \
        psi100_r, psi100_i, psi101_r, psi101_i, \
        psi110_r, psi110_i, psi111_r, psi111_i = _apply_n_1q2q_pauli_rotation_on_3q_device(
            psi000_r, psi000_i, psi001_r, psi001_i, 
            psi010_r, psi010_i, psi011_r, psi011_i,
            psi100_r, psi100_i, psi101_r, psi101_i, 
            psi110_r, psi110_i, psi111_r, psi111_i,
            theta, current_gate_id, local_target1_id, local_target2_id
        )

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out000_ptr = out_ptr + 2 * idx000
    out001_ptr = out_ptr + 2 * idx001
    out010_ptr = out_ptr + 2 * idx010
    out011_ptr = out_ptr + 2 * idx011
    out100_ptr = out_ptr + 2 * idx100
    out101_ptr = out_ptr + 2 * idx101
    out110_ptr = out_ptr + 2 * idx110
    out111_ptr = out_ptr + 2 * idx111

    tl.store(out000_ptr,   psi000_r, mask=mask)
    tl.store(out000_ptr+1, psi000_i, mask=mask)
    tl.store(out001_ptr,   psi001_r, mask=mask)
    tl.store(out001_ptr+1, psi001_i, mask=mask)
    tl.store(out010_ptr,   psi010_r, mask=mask)
    tl.store(out010_ptr+1, psi010_i, mask=mask)
    tl.store(out011_ptr,   psi011_r, mask=mask)
    tl.store(out011_ptr+1, psi011_i, mask=mask)
    tl.store(out100_ptr,   psi100_r, mask=mask)
    tl.store(out100_ptr+1, psi100_i, mask=mask)
    tl.store(out101_ptr,   psi101_r, mask=mask)
    tl.store(out101_ptr+1, psi101_i, mask=mask)
    tl.store(out110_ptr,   psi110_r, mask=mask)
    tl.store(out110_ptr+1, psi110_i, mask=mask)
    tl.store(out111_ptr,   psi111_r, mask=mask)
    tl.store(out111_ptr+1, psi111_i, mask=mask)


def functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_3q_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        raw_gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        mid_target_qubit: int, 
        larger_target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(raw_gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 3)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if len(theta_i)>1:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat(theta_list).contiguous()
    raw_gate_id_tensor = torch.tensor(raw_gate_id_list, device=state_vec.device, dtype=torch.int32).contiguous()

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    # block_size, warp_size = 1024, 16
    block_size, warp_size = 512, 8
    # block_size, warp_size = 256, 4

    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    
    triton_kernel = _apply_n_consecutive_1q2q_pauli_rotation_gates_on_3q_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        raw_gate_id_tensor, 
        output_fp,
        n_qubits, 
        smaller_target_qubit, 
        mid_target_qubit, 
        larger_target_qubit, 
        batch_size, 
        N_GATES=n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        IN_PLACE=in_place,
        num_warps=warp_size,
    )
    # print(f"Number of registers used in Foward: {triton_kernel.n_regs}")
    # print(f"Spill loads: {triton_kernel.n_spills}")
    return output_vec


@triton.jit
def _apply_fused_three_qubit_block_kernel(
    state_vec_ptr,
    theta_ptr, 
    raw_gate_id_ptr, # gate IDs
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    smaller_target_qubit_t0, 
    mid_target_qubit_t1, 
    larger_target_qubit_t2, 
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
    transforms_per_batch = 1<<(n_qubits - 3)
    mask = offset < transforms_per_batch

    in_batch_idx = offset
    idx000_in_batch = _insert_zeros_3q(in_batch_idx, smaller_target_qubit_t0, mid_target_qubit_t1, larger_target_qubit_t2)
    
    state_vec_dim = 1 << n_qubits
    idx000 = batch_idx * state_vec_dim + idx000_in_batch
    idx001 = idx000 | (1 << smaller_target_qubit_t0)
    idx010 = idx000 | (1 << mid_target_qubit_t1)
    idx011 = idx001 | (1 << mid_target_qubit_t1)
    idx100 = idx000 | (1 << larger_target_qubit_t2)
    idx101 = idx100 | (1 << smaller_target_qubit_t0)
    idx110 = idx100 | (1 << mid_target_qubit_t1)
    idx111 = idx101 | (1 << mid_target_qubit_t1)

    psi000_ptr = state_vec_ptr + 2 * idx000
    psi001_ptr = state_vec_ptr + 2 * idx001
    psi010_ptr = state_vec_ptr + 2 * idx010
    psi011_ptr = state_vec_ptr + 2 * idx011
    psi100_ptr = state_vec_ptr + 2 * idx100
    psi101_ptr = state_vec_ptr + 2 * idx101
    psi110_ptr = state_vec_ptr + 2 * idx110
    psi111_ptr = state_vec_ptr + 2 * idx111

    psi000_r, psi000_i = tl.load(psi000_ptr, mask=mask, other=0.0), tl.load(psi000_ptr+1, mask=mask, other=0.0)
    psi001_r, psi001_i = tl.load(psi001_ptr, mask=mask, other=0.0), tl.load(psi001_ptr+1, mask=mask, other=0.0)
    psi010_r, psi010_i = tl.load(psi010_ptr, mask=mask, other=0.0), tl.load(psi010_ptr+1, mask=mask, other=0.0)
    psi011_r, psi011_i = tl.load(psi011_ptr, mask=mask, other=0.0), tl.load(psi011_ptr+1, mask=mask, other=0.0)
    psi100_r, psi100_i = tl.load(psi100_ptr, mask=mask, other=0.0), tl.load(psi100_ptr+1, mask=mask, other=0.0)
    psi101_r, psi101_i = tl.load(psi101_ptr, mask=mask, other=0.0), tl.load(psi101_ptr+1, mask=mask, other=0.0)
    psi110_r, psi110_i = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
    psi111_r, psi111_i = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)

    accumlated_offset = 0
    for gate_idx in range(N_GATES):
        current_raw_gate_ptr = raw_gate_id_ptr + gate_idx
        current_raw_gate_id = tl.load(current_raw_gate_ptr)
        current_gate_id = current_raw_gate_id & 255 # b1111 1111=bFF=255
        local_target0_id = (current_raw_gate_id >>  8) & 255
        local_target1_id = (current_raw_gate_id >> 16) & 255
        # local_target2_id = (current_raw_gate_id >> 24) & 255 # for toffoli

        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size
        
        if current_gate_id<=8:
            psi000_r, psi000_i, psi001_r, psi001_i, \
            psi010_r, psi010_i, psi011_r, psi011_i, \
            psi100_r, psi100_i, psi101_r, psi101_i, \
            psi110_r, psi110_i, psi111_r, psi111_i = _apply_n_1q2q_pauli_rotation_on_3q_device(
                psi000_r, psi000_i, psi001_r, psi001_i, 
                psi010_r, psi010_i, psi011_r, psi011_i,
                psi100_r, psi100_i, psi101_r, psi101_i, 
                psi110_r, psi110_i, psi111_r, psi111_i,
                current_theta, current_gate_id, local_target0_id, local_target1_id
            )
        elif current_gate_id==12: # crx(c1,t2) where c1<t2
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            # 冗長にまず組む
            if local_target0_id==0: # control is t0
                if local_target1_id==1: # target is t1
                    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_gate( psi001_r, psi001_i, psi011_r, psi011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate( psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t2
                    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_gate(psi001_r, psi001_i, psi101_r, psi101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            elif local_target0_id==1: # control is t1
                if local_target1_id==0: # target is t0
                    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_gate( psi010_r, psi010_i, psi011_r, psi011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t2
                    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_gate(psi010_r, psi010_i, psi110_r, psi110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            else: # control is t2
                if local_target0_id==0: # target is t0
                    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_gate( psi100_r, psi100_i, psi101_r, psi101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t1
                    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_gate(psi100_r, psi100_i, psi110_r, psi110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
        elif current_gate_id==13: # cry(c1,t2) where c1<t2
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            # 冗長にまず組む
            if local_target0_id==0: # control is t0
                if local_target1_id==1: # target is t1
                    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_gate( psi001_r, psi001_i, psi011_r, psi011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate( psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t2
                    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_gate(psi001_r, psi001_i, psi101_r, psi101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            elif local_target0_id==1: # control is t1
                if local_target1_id==0: # target is t0
                    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_gate( psi010_r, psi010_i, psi011_r, psi011_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t2
                    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_gate(psi010_r, psi010_i, psi110_r, psi110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
            else: # control is t2
                if local_target1_id==0: # target is t0
                    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_gate( psi100_r, psi100_i, psi101_r, psi101_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                else: # target is t1
                    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_gate(psi100_r, psi100_i, psi110_r, psi110_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_gate(psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
        elif current_gate_id==14: # crz(c1,t2) where c1<t2
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            # 冗長にまず組む
            if local_target0_id==0: # control is t0
                if local_target1_id==1: # target is t1
                    psi001_r, psi001_i, psi011_r, psi011_i = _apply_1q_diag_gate( psi001_r, psi001_i, psi011_r, psi011_i, U00_r, U00_i, U11_r, U11_i)
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_diag_gate( psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
                else: # target is t2
                    psi001_r, psi001_i, psi101_r, psi101_i = _apply_1q_diag_gate(psi001_r, psi001_i, psi101_r, psi101_i, U00_r, U00_i, U11_r, U11_i)
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_diag_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
            elif local_target0_id==1: # control is t1
                if local_target1_id==0: # target is t0
                    psi010_r, psi010_i, psi011_r, psi011_i = _apply_1q_diag_gate( psi010_r, psi010_i, psi011_r, psi011_i, U00_r, U00_i, U11_r, U11_i)
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
                else: # target is t2
                    psi010_r, psi010_i, psi110_r, psi110_i = _apply_1q_diag_gate(psi010_r, psi010_i, psi110_r, psi110_i, U00_r, U00_i, U11_r, U11_i)
                    psi011_r, psi011_i, psi111_r, psi111_i = _apply_1q_diag_gate(psi011_r, psi011_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
            else: # control is t2
                if local_target1_id==0: # target is t0
                    psi100_r, psi100_i, psi101_r, psi101_i = _apply_1q_diag_gate( psi100_r, psi100_i, psi101_r, psi101_i, U00_r, U00_i, U11_r, U11_i)
                    psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_diag_gate( psi110_r, psi110_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
                else: # target is t1
                    psi100_r, psi100_i, psi110_r, psi110_i = _apply_1q_diag_gate(psi100_r, psi100_i, psi110_r, psi110_i, U00_r, U00_i, U11_r, U11_i)
                    psi101_r, psi101_i, psi111_r, psi111_i = _apply_1q_diag_gate(psi101_r, psi101_i, psi111_r, psi111_i, U00_r, U00_i, U11_r, U11_i)
        elif current_gate_id==18: # cp(t1,t2)
            flag = (1<<local_target0_id) | (1<<local_target1_id)
            if flag==3: # b011
                psi011_r, psi011_i = _multiply_complex_numbers(psi011_r, psi011_i, tl.cos(current_theta), tl.sin(current_theta))
            elif flag==5: # b101
                psi101_r, psi101_i = _multiply_complex_numbers(psi101_r, psi101_i, tl.cos(current_theta), tl.sin(current_theta))
            else: # b110
                psi110_r, psi110_i = _multiply_complex_numbers(psi110_r, psi110_i, tl.cos(current_theta), tl.sin(current_theta))
            psi111_r, psi111_i = _multiply_complex_numbers(psi111_r, psi111_i, tl.cos(current_theta), tl.sin(current_theta))
        ### constant gates ###
        elif current_gate_id==100: # X
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i = psi001_r, psi001_i, psi000_r, psi000_i
                psi010_r, psi010_i, psi011_r, psi011_i = psi011_r, psi011_i, psi010_r, psi010_i
                psi100_r, psi100_i, psi101_r, psi101_i = psi101_r, psi101_i, psi100_r, psi100_i
                psi110_r, psi110_i, psi111_r, psi111_i = psi111_r, psi111_i, psi110_r, psi110_i
            elif local_target0_id==1:
                psi000_r, psi000_i, psi010_r, psi010_i = psi010_r, psi010_i, psi000_r, psi000_i
                psi001_r, psi001_i, psi011_r, psi011_i = psi011_r, psi011_i, psi001_r, psi001_i
                psi100_r, psi100_i, psi110_r, psi110_i = psi110_r, psi110_i, psi100_r, psi100_i
                psi101_r, psi101_i, psi111_r, psi111_i = psi111_r, psi111_i, psi101_r, psi101_i
            else:
                psi000_r, psi000_i, psi100_r, psi100_i = psi100_r, psi100_i, psi000_r, psi000_i
                psi001_r, psi001_i, psi101_r, psi101_i = psi101_r, psi101_i, psi001_r, psi001_i
                psi010_r, psi010_i, psi110_r, psi110_i = psi110_r, psi110_i, psi010_r, psi010_i
                psi011_r, psi011_i, psi111_r, psi111_i = psi111_r, psi111_i, psi011_r, psi011_i
        elif current_gate_id==101: # Y
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i = psi001_i, -psi001_r, -psi000_i, psi000_r
                psi010_r, psi010_i, psi011_r, psi011_i = psi011_i, -psi011_r, -psi010_i, psi010_r
                psi100_r, psi100_i, psi101_r, psi101_i = psi101_i, -psi101_r, -psi100_i, psi100_r
                psi110_r, psi110_i, psi111_r, psi111_i = psi111_i, -psi111_r, -psi110_i, psi110_r
            elif local_target0_id==1:
                psi000_r, psi000_i, psi010_r, psi010_i = psi010_i, -psi010_r, -psi000_i, psi000_r
                psi001_r, psi001_i, psi011_r, psi011_i = psi011_i, -psi011_r, -psi001_i, psi001_r
                psi100_r, psi100_i, psi110_r, psi110_i = psi110_i, -psi110_r, -psi100_i, psi100_r
                psi101_r, psi101_i, psi111_r, psi111_i = psi111_i, -psi111_r, -psi101_i, psi101_r
            else: 
                psi000_r, psi000_i, psi100_r, psi100_i = psi100_i, -psi100_r, -psi000_i, psi000_r
                psi001_r, psi001_i, psi101_r, psi101_i = psi101_i, -psi101_r, -psi001_i, psi001_r
                psi010_r, psi010_i, psi110_r, psi110_i = psi110_i, -psi110_r, -psi010_i, psi010_r
                psi011_r, psi011_i, psi111_r, psi111_i = psi111_i, -psi111_r, -psi011_i, psi011_r
        elif current_gate_id==102: # Z
            if local_target0_id==0:
                psi001_r, psi001_i = -psi001_r, -psi001_i
                psi011_r, psi011_i = -psi011_r, -psi011_i
                psi101_r, psi101_i = -psi101_r, -psi101_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
            elif local_target0_id==1:
                psi010_r, psi010_i = -psi010_r, -psi010_i
                psi011_r, psi011_i = -psi011_r, -psi011_i
                psi110_r, psi110_i = -psi110_r, -psi110_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
            else:
                psi100_r, psi100_i = -psi100_r, -psi100_i
                psi101_r, psi101_i = -psi101_r, -psi101_i
                psi110_r, psi110_i = -psi110_r, -psi110_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
        elif current_gate_id==103: # S
            if local_target0_id==0:
                psi001_r, psi001_i = -psi001_i, psi001_r
                psi011_r, psi011_i = -psi011_i, psi011_r
                psi101_r, psi101_i = -psi101_i, psi101_r
                psi111_r, psi111_i = -psi111_i, psi111_r
            elif local_target0_id==1:
                psi010_r, psi010_i = -psi010_i, psi010_r
                psi011_r, psi011_i = -psi011_i, psi011_r
                psi110_r, psi110_i = -psi110_i, psi110_r
                psi111_r, psi111_i = -psi111_i, psi111_r
            else:
                psi100_r, psi100_i = -psi100_i, psi100_r
                psi101_r, psi101_i = -psi101_i, psi101_r
                psi110_r, psi110_i = -psi110_i, psi110_r
                psi111_r, psi111_i = -psi111_i, psi111_r
        elif current_gate_id==104: # Sdag
            if local_target0_id==0:
                psi001_r, psi001_i = psi001_i, -psi001_r
                psi011_r, psi011_i = psi011_i, -psi011_r
                psi101_r, psi101_i = psi101_i, -psi101_r
                psi111_r, psi111_i = psi111_i, -psi111_r
            elif local_target0_id==1:
                psi010_r, psi010_i = psi010_i, -psi010_r
                psi011_r, psi011_i = psi011_i, -psi011_r
                psi110_r, psi110_i = psi110_i, -psi110_r
                psi111_r, psi111_i = psi111_i, -psi111_r
            else:
                psi100_r, psi100_i = psi100_i, -psi100_r
                psi101_r, psi101_i = psi101_i, -psi101_r
                psi110_r, psi110_i = psi110_i, -psi110_r
                psi111_r, psi111_i = psi111_i, -psi111_r
        elif current_gate_id==105: # T
            INV_SQRT2 = 0.7071067811865475
            if local_target0_id==0:
                psi001_r, psi001_i = INV_SQRT2*(psi001_r-psi001_i), INV_SQRT2*(psi001_r+psi001_i)
                psi011_r, psi011_i = INV_SQRT2*(psi011_r-psi011_i), INV_SQRT2*(psi011_r+psi011_i)
                psi101_r, psi101_i = INV_SQRT2*(psi101_r-psi101_i), INV_SQRT2*(psi101_r+psi101_i)
                psi111_r, psi111_i = INV_SQRT2*(psi111_r-psi111_i), INV_SQRT2*(psi111_r+psi111_i)
            elif local_target0_id==1:
                psi010_r, psi010_i = INV_SQRT2*(psi010_r-psi010_i), INV_SQRT2*(psi010_r+psi010_i)
                psi011_r, psi011_i = INV_SQRT2*(psi011_r-psi011_i), INV_SQRT2*(psi011_r+psi011_i)
                psi110_r, psi110_i = INV_SQRT2*(psi110_r-psi110_i), INV_SQRT2*(psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*(psi111_r-psi111_i), INV_SQRT2*(psi111_r+psi111_i)
            else:
                psi100_r, psi100_i = INV_SQRT2*(psi100_r-psi100_i), INV_SQRT2*(psi100_r+psi100_i)
                psi101_r, psi101_i = INV_SQRT2*(psi101_r-psi101_i), INV_SQRT2*(psi101_r+psi101_i)
                psi110_r, psi110_i = INV_SQRT2*(psi110_r-psi110_i), INV_SQRT2*(psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*(psi111_r-psi111_i), INV_SQRT2*(psi111_r+psi111_i)
        elif current_gate_id==106: # Tdag
            INV_SQRT2 = 0.7071067811865475
            if local_target0_id==0:
                psi001_r, psi001_i = INV_SQRT2*( psi001_r+psi001_i), INV_SQRT2*(-psi001_r+psi001_i)
                psi011_r, psi011_i = INV_SQRT2*( psi011_r+psi011_i), INV_SQRT2*(-psi011_r+psi011_i)
                psi101_r, psi101_i = INV_SQRT2*( psi101_r+psi101_i), INV_SQRT2*(-psi101_r+psi101_i)
                psi111_r, psi111_i = INV_SQRT2*( psi111_r+psi111_i), INV_SQRT2*(-psi111_r+psi111_i)
            elif local_target0_id==1:
                psi010_r, psi010_i = INV_SQRT2*( psi010_r+psi010_i), INV_SQRT2*(-psi010_r+psi010_i)
                psi011_r, psi011_i = INV_SQRT2*( psi011_r+psi011_i), INV_SQRT2*(-psi011_r+psi011_i)
                psi110_r, psi110_i = INV_SQRT2*( psi110_r+psi110_i), INV_SQRT2*(-psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*( psi111_r+psi111_i), INV_SQRT2*(-psi111_r+psi111_i)
            else:
                psi100_r, psi100_i = INV_SQRT2*( psi100_r+psi100_i), INV_SQRT2*(-psi100_r+psi100_i)
                psi101_r, psi101_i = INV_SQRT2*( psi101_r+psi101_i), INV_SQRT2*(-psi101_r+psi101_i)
                psi110_r, psi110_i = INV_SQRT2*( psi110_r+psi110_i), INV_SQRT2*(-psi110_r+psi110_i)
                psi111_r, psi111_i = INV_SQRT2*( psi111_r+psi111_i), INV_SQRT2*(-psi111_r+psi111_i)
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
            elif local_target0_id==1:
                psi000_r, psi010_r = INV_SQRT2*(psi000_r+psi010_r), INV_SQRT2*(psi000_r-psi010_r)
                psi000_i, psi010_i = INV_SQRT2*(psi000_i+psi010_i), INV_SQRT2*(psi000_i-psi010_i)
                psi001_r, psi011_r = INV_SQRT2*(psi001_r+psi011_r), INV_SQRT2*(psi001_r-psi011_r)
                psi001_i, psi011_i = INV_SQRT2*(psi001_i+psi011_i), INV_SQRT2*(psi001_i-psi011_i)
                psi100_r, psi110_r = INV_SQRT2*(psi100_r+psi110_r), INV_SQRT2*(psi100_r-psi110_r)
                psi100_i, psi110_i = INV_SQRT2*(psi100_i+psi110_i), INV_SQRT2*(psi100_i-psi110_i)
                psi101_r, psi111_r = INV_SQRT2*(psi101_r+psi111_r), INV_SQRT2*(psi101_r-psi111_r)
                psi101_i, psi111_i = INV_SQRT2*(psi101_i+psi111_i), INV_SQRT2*(psi101_i-psi111_i)
            else:
                psi000_r, psi100_r = INV_SQRT2*(psi000_r+psi100_r), INV_SQRT2*(psi000_r-psi100_r)
                psi000_i, psi100_i = INV_SQRT2*(psi000_i+psi100_i), INV_SQRT2*(psi000_i-psi100_i)
                psi001_r, psi101_r = INV_SQRT2*(psi001_r+psi101_r), INV_SQRT2*(psi001_r-psi101_r)
                psi001_i, psi101_i = INV_SQRT2*(psi001_i+psi101_i), INV_SQRT2*(psi001_i-psi101_i)
                psi010_r, psi110_r = INV_SQRT2*(psi010_r+psi110_r), INV_SQRT2*(psi010_r-psi110_r)
                psi010_i, psi110_i = INV_SQRT2*(psi010_i+psi110_i), INV_SQRT2*(psi010_i-psi110_i)
                psi011_r, psi111_r = INV_SQRT2*(psi011_r+psi111_r), INV_SQRT2*(psi011_r-psi111_r)
                psi011_i, psi111_i = INV_SQRT2*(psi011_i+psi111_i), INV_SQRT2*(psi011_i-psi111_i)
        elif current_gate_id==108: # sqrtX
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            elif local_target0_id==1:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            else:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
        elif current_gate_id==109: # sqrtXdag
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            if local_target0_id==0:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t0_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            elif local_target0_id==1:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t1_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
            else:
                psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i, \
                psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i = _apply_1q_gate_on_t2_for_3q(
                    psi000_r, psi000_i, psi001_r, psi001_i, psi010_r, psi010_i, psi011_r, psi011_i,
                    psi100_r, psi100_i, psi101_r, psi101_i, psi110_r, psi110_i, psi111_r, psi111_i, 
                    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
                )
        elif current_gate_id==120: # cnot
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                if local_target0_id==0: # swap *01 and *11
                    psi001_r, psi001_i, psi011_r, psi011_i = psi011_r, psi011_i, psi001_r, psi001_i
                    psi101_r, psi101_i, psi111_r, psi111_i = psi111_r, psi111_i, psi101_r, psi101_i
                else: # swap *10 and *11
                    psi010_r, psi010_i, psi011_r, psi011_i = psi011_r, psi011_i, psi010_r, psi010_i
                    psi110_r, psi110_i, psi111_r, psi111_i = psi111_r, psi111_i, psi110_r, psi110_i
            elif flag==5: # b101
                if local_target0_id==0: # swap 0*1 and 1*1
                    psi001_r, psi001_i, psi101_r, psi101_i = psi101_r, psi101_i, psi001_r, psi001_i
                    psi011_r, psi011_i, psi111_r, psi111_i = psi111_r, psi111_i, psi011_r, psi011_i
                else: # swap 1*0 and 1*1
                    psi100_r, psi100_i, psi101_r, psi101_i = psi101_r, psi101_i, psi100_r, psi100_i
                    psi110_r, psi110_i, psi111_r, psi111_i = psi111_r, psi111_i, psi110_r, psi110_i
            else: # b110
                if local_target0_id==1: # swap 01* and 11*
                    psi010_r, psi010_i, psi110_r, psi110_i = psi110_r, psi110_i, psi010_r, psi010_i
                    psi011_r, psi011_i, psi111_r, psi111_i = psi111_r, psi111_i, psi011_r, psi011_i
                else: # swap 10* and 11*
                    psi100_r, psi100_i, psi110_r, psi110_i = psi110_r, psi110_i, psi100_r, psi100_i
                    psi101_r, psi101_i, psi111_r, psi111_i = psi111_r, psi111_i, psi101_r, psi101_i
        elif current_gate_id==122: # cz(c,t) 
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                psi011_r, psi011_i = -psi011_r, -psi011_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
            elif flag==5: # b101
                psi101_r, psi101_i = -psi101_r, -psi101_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
            else: # b110
                psi110_r, psi110_i = -psi110_r, -psi110_i
                psi111_r, psi111_i = -psi111_r, -psi111_i
        else: #if current_gate_id==123: # swap(t1,t2)
            flag = (1<<local_target0_id)|(1<<local_target1_id)
            if flag==3: # b011
                psi001_r, psi001_i, psi010_r, psi010_i = psi010_r, psi010_i, psi001_r, psi001_i
                psi101_r, psi101_i, psi110_r, psi110_i = psi110_r, psi110_i, psi101_r, psi101_i
            elif flag==5: # b101
                psi001_r, psi001_i, psi100_r, psi100_i = psi100_r, psi100_i, psi001_r, psi001_i
                psi011_r, psi011_i, psi110_r, psi110_i = psi110_r, psi110_i, psi011_r, psi011_i
            else: # b110
                psi010_r, psi010_i, psi100_r, psi100_i = psi100_r, psi100_i, psi010_r, psi010_i
                psi011_r, psi011_i, psi101_r, psi101_i = psi101_r, psi101_i, psi011_r, psi011_i
    
    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out000_ptr = out_ptr + 2 * idx000
    out001_ptr = out_ptr + 2 * idx001
    out010_ptr = out_ptr + 2 * idx010
    out011_ptr = out_ptr + 2 * idx011
    out100_ptr = out_ptr + 2 * idx100
    out101_ptr = out_ptr + 2 * idx101
    out110_ptr = out_ptr + 2 * idx110
    out111_ptr = out_ptr + 2 * idx111

    tl.store(out000_ptr,   psi000_r, mask=mask)
    tl.store(out000_ptr+1, psi000_i, mask=mask)
    tl.store(out001_ptr,   psi001_r, mask=mask)
    tl.store(out001_ptr+1, psi001_i, mask=mask)
    tl.store(out010_ptr,   psi010_r, mask=mask)
    tl.store(out010_ptr+1, psi010_i, mask=mask)
    tl.store(out011_ptr,   psi011_r, mask=mask)
    tl.store(out011_ptr+1, psi011_i, mask=mask)
    tl.store(out100_ptr,   psi100_r, mask=mask)
    tl.store(out100_ptr+1, psi100_i, mask=mask)
    tl.store(out101_ptr,   psi101_r, mask=mask)
    tl.store(out101_ptr+1, psi101_i, mask=mask)
    tl.store(out110_ptr,   psi110_r, mask=mask)
    tl.store(out110_ptr+1, psi110_i, mask=mask)
    tl.store(out111_ptr,   psi111_r, mask=mask)
    tl.store(out111_ptr+1, psi111_i, mask=mask)


def functional_apply_fused_three_qubit_block_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        raw_gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        mid_target_qubit: int, 
        larger_target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(raw_gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 3)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if len(theta_i)>1:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat(theta_list).contiguous()
    raw_gate_id_tensor = torch.tensor(raw_gate_id_list, device=state_vec.device, dtype=torch.int32).contiguous()

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)

    # Configure and launch the Triton kernel
    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    # block_size, warp_size = 1024, 8 # Number of registers used in Forward: 255, Spill loads: 100
    # block_size, warp_size = 512, 16 # Number of registers used in Forward: 104, Spill loads: 12
    block_size, warp_size = 512, 8 # Number of registers used in Forward: 182, Spill loads: 12
    # block_size, warp_size = 256, 16 # Number of registers used in Forward: 108, Spill loads: 12
    # block_size, warp_size = 256, 8 # Number of registers used in Forward: 104, Spill loads: 12

    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _apply_fused_three_qubit_block_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        raw_gate_id_tensor, 
        output_fp,
        n_qubits, 
        smaller_target_qubit,
        mid_target_qubit, 
        larger_target_qubit,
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

