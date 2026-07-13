import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import _apply_1q_gate, _apply_1q_diag_gate
from triton_qml.utils_kernel import (
    _multiply_complex_numbers, 
    _create_Rx_matrix, _create_Ry_matrix, _create_Rz_diag_vec, 
    _create_Rxx_matrix, _create_Ryy_matrix, _create_Rzz_diag_vec, 
    _create_sqrtX_matrix, _create_sqrtXdag_matrix, 
    _apply_2q_pauli_rotation_gate, _apply_2q_diag_gate
)
from triton_qml.utils_autograd import get_block_and_warp_size

'''
@triton.jit
def _fused_cz_layer_device(
    val_real, val_imag,
    offset,
    cz_masks_ptr,
    N_CZ_GATES: tl.constexpr,
):
    parity = tl.zeros_like(offset)
    for i in tl.static_range(N_CZ_GATES):
        cz_mask = tl.load(cz_masks_ptr + i)
        parity = parity^((cz_mask & offset)==cz_mask)    
    should_flip = parity==1
    
    flipped_real = -val_real
    flipped_imag = -val_imag
    
    final_real = tl.where(should_flip, flipped_real, val_real)
    final_imag = tl.where(should_flip, flipped_imag, val_imag)
    return final_real, final_imag

@triton.jit
def _fused_cz_layer_kernel(
    # --- Pointers ---
    state_vec_ptr,
    output_ptr,
    cz_masks_ptr, 
    # --- Metadata ---
    num_elements,
    # --- Compile-time Constants ---
    N_CZ_GATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Applies a sequence of CZ gates by calculating the final parity in a single fused step.
    This kernel is loop-free over the gates.
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_elements

    val_real_ptr = state_vec_ptr + 2 * offset
    val_imag_ptr = state_vec_ptr + 2 * offset + 1
    val_real = tl.load(val_real_ptr, mask=mask, other=0.0)
    val_imag = tl.load(val_imag_ptr, mask=mask, other=0.0)


    final_real, final_imag = _fused_cz_layer_device(
        val_real, val_imag, offset, cz_masks_ptr, N_CZ_GATES
    )
    
    out_real_ptr = output_ptr + 2 * offset
    out_imag_ptr = output_ptr + 2 * offset + 1
    tl.store(out_real_ptr, final_real, mask=mask)
    tl.store(out_imag_ptr, final_imag, mask=mask)

def apply_fused_cz_triton(state_vec: torch.Tensor, cz_masks_tensor: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Applies a sequence of CZ gates using a single fused Triton kernel."""
    batch_size, state_vec_dim = state_vec.shape
    num_elements = batch_size * state_vec_dim
    num_cz_gates = len(cz_masks_tensor)

    output_vec = torch.empty_like(state_vec)
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_elements, meta['BLOCK_SIZE']),)
    triton_kernel= _fused_cz_layer_kernel[grid](
        state_vec_fp,
        output_fp,
        cz_masks_tensor,
        num_elements,
        N_CZ_GATES=num_cz_gates,
        BLOCK_SIZE=block_size,
        num_warps=warp_size,
    )
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec


@triton.jit
def _fused_cnot_kernel_outofplace(
    # --- Pointers ---
    state_vec_ptr,
    output_ptr,
    control_masks_ptr, 
    target_masks_ptr, 
    # --- Metadata ---
    state_vec_dim,
    num_elements,
    # --- Compile-time Constants ---
    N_GATES, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_elements

    batch_idx = offset // state_vec_dim
    in_batch_idx = offset & (state_vec_dim-1)

    out_idx = in_batch_idx
    for i in range(N_GATES):
        idx = i.to(tl.int64)
        control_mask = tl.load(control_masks_ptr + idx)
        target_mask = tl.load(target_masks_ptr + idx)
        condition = (out_idx & control_mask) == control_mask
        out_idx = tl.where(condition, out_idx^target_mask, out_idx)
        
    val_real_ptr = state_vec_ptr + 2 * offset
    val_imag_ptr = state_vec_ptr + 2 * offset + 1
    val_real = tl.load(val_real_ptr, mask=mask, other=0.0)
    val_imag = tl.load(val_imag_ptr, mask=mask, other=0.0)
    
    out_global_idx = batch_idx * state_vec_dim + out_idx
    tl.store(output_ptr + 2 * out_global_idx, val_real, mask=mask)
    tl.store(output_ptr + 2 * out_global_idx + 1, val_imag, mask=mask)

def apply_fused_cnot_triton(state_vec: torch.Tensor, control_masks: torch.Tensor, target_masks: torch.Tensor, n_qubits: int):
    batch_size, state_vec_dim = state_vec.shape
    num_elements = batch_size * state_vec_dim
    n_cnot_gates = len(control_masks)

    output_vec = torch.empty_like(state_vec)
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_elements, meta['BLOCK_SIZE']),)    
    _fused_cnot_kernel_outofplace[grid](
        state_vec_fp,
        output_fp,
        control_masks, 
        target_masks, 
        state_vec_dim,
        num_elements,
        N_GATES=n_cnot_gates, 
        BLOCK_SIZE=block_size,
        num_warps=warp_size,
    )
    return output_vec
'''


# =================================================================
# t1 (小さい方の量子ビット) に1Qゲートを適用するラッパー
# [[ U_00,  U_01 ],  [ psi_00,    [ psi_00_new, 
#  [ U_10,  U_11 ]]    psi_01 ] =   psi_01_new ]
#  
# [[ U_00,  U_01 ],  [ psi_10,    [ psi_10_new, 
#  [ U_10,  U_11 ]]    psi_11 ] =   psi_11_new ]
# =================================================================
@triton.jit
def _apply_1q_gate_on_t1(
    psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    p00_r, p00_i, p01_r, p01_i = _apply_1q_gate(
        psi00_r, psi00_i, psi01_r, psi01_i, 
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    p10_r, p10_i, p11_r, p11_i = _apply_1q_gate(
        psi10_r, psi10_i, psi11_r, psi11_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    return p00_r, p00_i, p01_r, p01_i, p10_r, p10_i, p11_r, p11_i

# t1 用の対角ゲート (Rz) ラッパー
# =================================================================
# t1 (小さい方の量子ビット) に1Qゲートを適用するラッパー
# [[ U_00,     0 ],  [ psi_00,    [ psi_00_new, 
#  [    0,  U_11 ]]    psi_01 ] =   psi_01_new ]
#  
# [[ U_00,     0 ],  [ psi_10,    [ psi_10_new, 
#  [    0,  U_11 ]]    psi_11 ] =   psi_11_new ]
# =================================================================
@triton.jit
def _apply_1q_diag_gate_on_t1(
    psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
    U00_r, U00_i, U11_r, U11_i
):
    p00_r, p00_i, p01_r, p01_i = _apply_1q_diag_gate(
        psi00_r, psi00_i, psi01_r, psi01_i, U00_r, U00_i, U11_r, U11_i)
    p10_r, p10_i, p11_r, p11_i = _apply_1q_diag_gate(
        psi10_r, psi10_i, psi11_r, psi11_i, U00_r, U00_i, U11_r, U11_i)
    return p00_r, p00_i, p01_r, p01_i, p10_r, p10_i, p11_r, p11_i

# =================================================================
# t2 (大きい方の量子ビット) に1Qゲートを適用するラッパー
# [[ U_00,  U_01 ],  [ psi_00,    [ psi_00_new, 
#  [ U_10,  U_11 ]]    psi_10 ] =   psi_10_new ]
#
# [[ U_00,  U_01 ],  [ psi_01,    [ psi_01_new, 
#  [ U_10,  U_11 ]]    psi_11 ] =   psi_11_new ]
# =================================================================
@triton.jit
def _apply_1q_gate_on_t2(
    psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
    U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i
):
    p00_r, p00_i, p10_r, p10_i = _apply_1q_gate(
        psi00_r, psi00_i, psi10_r, psi10_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    p01_r, p01_i, p11_r, p11_i = _apply_1q_gate(
        psi01_r, psi01_i, psi11_r, psi11_i, U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i)
    return p00_r, p00_i, p01_r, p01_i, p10_r, p10_i, p11_r, p11_i

# t2 用の対角ゲート (Rz) ラッパー
# [[ U_00,     0 ],  [ psi_00,    [ psi_00_new, 
#  [    0,  U_11 ]]    psi_10 ] =   psi_10_new ]
#
# [[ U_00,     0 ],  [ psi_01,    [ psi_01_new, 
#  [    0,  U_11 ]]    psi_11 ] =   psi_11_new ]
@triton.jit
def _apply_1q_diag_gate_on_t2(
    psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i,
    U00_r, U00_i, U11_r, U11_i
):
    p00_r, p00_i, p10_r, p10_i = _apply_1q_diag_gate(
        psi00_r, psi00_i, psi10_r, psi10_i, U00_r, U00_i, U11_r, U11_i)
    p01_r, p01_i, p11_r, p11_i = _apply_1q_diag_gate(
        psi01_r, psi01_i, psi11_r, psi11_i, U00_r, U00_i, U11_r, U11_i)
    return p00_r, p00_i, p01_r, p01_i, p10_r, p10_i, p11_r, p11_i

'''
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
'''
@triton.jit
def _apply_n_1q2q_pauli_rotation_on_2q_device(
    # --- Input state ---
    psi00_real, psi00_imag, psi01_real, psi01_imag, 
    psi10_real, psi10_imag, psi11_real, psi11_imag,
    # --- Gate data ---
    theta, 
    current_gate
):
    if current_gate==0: # rx on t1
        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Rx_matrix(theta)
        # ゲートを適用
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate_on_t1(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    elif current_gate==1: # ry on t1
        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Ry_matrix(theta)
        # ゲートを適用
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate_on_t1(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    elif current_gate==2: # rz on t1
        # U_i をロード
        U_00_real, U_00_imag, U_11_real, U_11_imag = _create_Rz_diag_vec(theta)
        ## 対角ゲートを適用する
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_diag_gate_on_t1(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_11_real, U_11_imag
        )
    elif current_gate==3: # rx on t2
        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Rx_matrix(theta)
        # ゲートを適用
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate_on_t2(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    elif current_gate==4: # ry on t2
        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Ry_matrix(theta)
        # ゲートを適用
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate_on_t2(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    elif current_gate==5: # rz on t2
        # U_i をロード
        U_00_real, U_00_imag, U_11_real, U_11_imag = _create_Rz_diag_vec(theta)
        ## 対角ゲートを適用する
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_diag_gate_on_t2(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_11_real, U_11_imag
        )
    elif current_gate==6: # rxx
        # U_i をロード
        U00_real, U00_imag, U03_real, U03_imag, U11_real, U11_imag, U12_real, U12_imag, \
        U21_real, U21_imag, U22_real, U22_imag, U30_real, U30_imag, U33_real, U33_imag = _create_Rxx_matrix(theta)
        # ゲートを適用
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_2q_pauli_rotation_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U00_real, U00_imag, U03_real, U03_imag,
            U11_real, U11_imag, U12_real, U12_imag, 
            U21_real, U21_imag, U22_real, U22_imag, 
            U30_real, U30_imag, U33_real, U33_imag
        )
    elif current_gate==7: # ryy
        # U_i をロード
        U00_real, U00_imag, U03_real, U03_imag, U11_real, U11_imag, U12_real, U12_imag, \
        U21_real, U21_imag, U22_real, U22_imag, U30_real, U30_imag, U33_real, U33_imag = _create_Ryy_matrix(theta)
        # ゲートを適用
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_2q_pauli_rotation_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U00_real, U00_imag, U03_real, U03_imag,
            U11_real, U11_imag, U12_real, U12_imag, 
            U21_real, U21_imag, U22_real, U22_imag, 
            U30_real, U30_imag, U33_real, U33_imag
        )
    else: # if current_gate==8: # rzz
        # U_i をロード
        U00_real, U00_imag, U11_real, U11_imag, U22_real, U22_imag, U33_real, U33_imag = _create_Rzz_diag_vec(theta)
        ## 対角ゲートを適用する
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_2q_diag_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U00_real, U00_imag, U11_real, U11_imag, 
            U22_real, U22_imag, U33_real, U33_imag
        )
    # 更新された状態を返す
    return psi00_real, psi00_imag, psi01_real, psi01_imag, psi10_real, psi10_imag, psi11_real, psi11_imag


@triton.jit
def _apply_n_consecutive_1q2q_pauli_rotation_gates_on_2q_kernel(
    state_vec_ptr,
    theta_ptr, 
    gate_id_ptr, # gate IDs
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    smaller_target_qubit_t1, 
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
    transforms_per_batch = 1<<(n_qubits - 2)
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

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11
    psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

    accumlated_offset = 0
    for i in range(N_GATES):
        # 現在のゲートのU行列へのポインタを取得
        current_gate_ptr = gate_id_ptr + i
        current_gate = tl.load(current_gate_ptr)
        # このゲートがバッチ処理されるべきかフラグを確認
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + batch_idx * is_batched_int
        theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size
        psi00_real, psi00_imag, psi01_real, psi01_imag, \
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_n_1q2q_pauli_rotation_on_2q_device(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            theta, current_gate
        )

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out00_ptr = out_ptr + 2 * idx00
    out01_ptr = out_ptr + 2 * idx01
    out10_ptr = out_ptr + 2 * idx10
    out11_ptr = out_ptr + 2 * idx11
    
    tl.store(out00_ptr, psi00_real, mask=mask)
    tl.store(out00_ptr + 1, psi00_imag, mask=mask)
    tl.store(out01_ptr, psi01_real, mask=mask)
    tl.store(out01_ptr + 1, psi01_imag, mask=mask)
    tl.store(out10_ptr, psi10_real, mask=mask)
    tl.store(out10_ptr + 1, psi10_imag, mask=mask)
    tl.store(out11_ptr, psi11_real, mask=mask)
    tl.store(out11_ptr + 1, psi11_imag, mask=mask)

def functional_apply_n_1q2q_pauli_rotation_gate_sequence_on_2q_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        larger_target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    '''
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
    '''
    n_gates = len(gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 2)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    gate_id_tensor = torch.tensor(gate_id_list, device=state_vec.device, dtype=torch.int32).contiguous()

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    
    _apply_n_consecutive_1q2q_pauli_rotation_gates_on_2q_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        gate_id_tensor, 
        output_fp,
        n_qubits, 
        smaller_target_qubit, 
        larger_target_qubit, 
        batch_size, 
        N_GATES=n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        IN_PLACE=in_place,
        num_warps=warp_size,
    )
    return output_vec


@triton.jit
def _apply_fused_two_qubit_block_kernel(
    state_vec_ptr,
    theta_ptr, 
    gate_id_ptr, # gate IDs
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    smaller_target_qubit_t1, 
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
    transforms_per_batch = 1<<(n_qubits - 2)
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

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11
    psi00_r, psi00_i = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_r, psi01_i = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_r, psi10_i = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_r, psi11_i = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

    accumlated_offset = 0
    for gate_idx in range(N_GATES):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_gate_id = tl.load(gate_id_ptr + gate_idx)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size        
        if current_gate_id<=8:
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_n_1q2q_pauli_rotation_on_2q_device(
                    psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i, 
                    current_theta, current_gate_id
                )
        elif current_gate_id==12: # crx(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged
            # load  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            psi01_r, psi01_i, psi11_r, psi11_i = _apply_1q_gate(
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==13: # cry(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged 
            # Applying Ry on (psi01, psi11)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            psi01_r, psi01_i, psi11_r, psi11_i = _apply_1q_gate(
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==14: # crz(c1,t2) where c1<t2
            # psi00 and psi10 are unchanged, but required for calculating gradients
            # rz on (psi01, psi11)
            # reload  U
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            psi01_r, psi01_i, psi11_r, psi11_i = _apply_1q_diag_gate(
                psi01_r, psi01_i, psi11_r, psi11_i,
                U00_r, U00_i, U11_r, U11_i
            )
        elif current_gate_id==15: # crx(c2,t1) where c2>t1
            # psi00 and psi10 are unchanged 
            # load  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
            psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate(
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==16: # cry(c2,t1) where c2>t1
            # c2t1
            # psi00 and psi10 are unchanged 
            # Applying RY on (psi10, psi11)
            # reload  U
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)
            psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate(
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, U00_i, U01_r, U11_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==17: # crz(c2,t1) where c2>t1
            # psi00 and psi10 are unchanged, but required for calculating gradients
            # rz on (psi10, psi11)
            # reload  U
            U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
            psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_diag_gate(
                psi10_r, psi10_i, psi11_r, psi11_i,
                U00_r, U00_i, U11_r, U11_i
            )
        elif current_gate_id==18: # cp(t1,t2)
            psi11_r, psi11_i = _multiply_complex_numbers(psi11_r, psi11_i, tl.cos(current_theta), tl.sin(current_theta))
        elif current_gate_id==100: # x(t1) where t1<t2
            psi00_r, psi00_i, psi01_r, psi01_i = psi01_r, psi01_i, psi00_r, psi00_i
            psi10_r, psi10_i, psi11_r, psi11_i = psi11_r, psi11_i, psi10_r, psi10_i
        elif current_gate_id==101: # Y(t1) where t1<t2
            psi00_r, psi00_i, psi01_r, psi01_i = psi01_i, -psi01_r, -psi00_i, psi00_r
            psi10_r, psi10_i, psi11_r, psi11_i = psi11_i, -psi11_r, -psi10_i, psi10_r
        elif current_gate_id==102: # Z(t1) where t1<t2
            psi01_r, psi01_i = -psi01_r, -psi01_i
            psi11_r, psi11_i = -psi11_r, -psi11_i
        elif current_gate_id==103: # S(t1) where t1<t2
            psi01_r, psi01_i = -psi01_i, psi01_r
            psi11_r, psi11_i = -psi11_i, psi11_r
        elif current_gate_id==104: # Sdag(t1) where t1<t2
            psi01_r, psi01_i = psi01_i, -psi01_r
            psi11_r, psi11_i = psi11_i, -psi11_r
        elif current_gate_id==105: # T(t1) where t1<t2
            INV_SQRT2 = 0.7071067811865475
            psi01_r, psi01_i = INV_SQRT2*(psi01_r-psi01_i), INV_SQRT2*(psi01_r+psi01_i)
            psi11_r, psi11_i = INV_SQRT2*(psi11_r-psi11_i), INV_SQRT2*(psi11_r+psi11_i)
        elif current_gate_id==106: # Tdag(t1) where t1<t2
            INV_SQRT2 = 0.7071067811865475
            psi01_r, psi01_i = INV_SQRT2*( psi01_r+psi01_i), INV_SQRT2*(-psi01_r+psi01_i)
            psi11_r, psi11_i = INV_SQRT2*( psi11_r+psi11_i), INV_SQRT2*(-psi11_r+psi11_i)
        elif current_gate_id==107: # H(t1) where t1<t2
            INV_SQRT2 = 0.7071067811865475
            psi00_r, psi01_r = INV_SQRT2*(psi00_r+psi01_r), INV_SQRT2*(psi00_r-psi01_r)
            psi00_i, psi01_i = INV_SQRT2*(psi00_i+psi01_i), INV_SQRT2*(psi00_i-psi01_i)
            psi10_r, psi11_r = INV_SQRT2*(psi10_r+psi11_r), INV_SQRT2*(psi10_r-psi11_r)
            psi10_i, psi11_i = INV_SQRT2*(psi10_i+psi11_i), INV_SQRT2*(psi10_i-psi11_i)
        elif current_gate_id==108: # sqrtX(t1) where t1<t2
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t1(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==109: # sqrtXdag(t1) where t1<t2
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t1(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==110: # X(t2) where t2>t1
            psi00_r, psi00_i, psi10_r, psi10_i = psi10_r, psi10_i, psi00_r, psi00_i
            psi01_r, psi01_i, psi11_r, psi11_i = psi11_r, psi11_i, psi01_r, psi01_i
        elif current_gate_id==111: # Y(t2) where t2>t1
            psi00_r, psi00_i, psi10_r, psi10_i = psi10_i, -psi10_r, -psi00_i, psi00_r
            psi01_r, psi01_i, psi11_r, psi11_i = psi11_i, -psi11_r, -psi01_i, psi01_r
        elif current_gate_id==112: # Z(t2) where t2
            psi10_r, psi10_i = -psi10_r, -psi10_i
            psi11_r, psi11_i = -psi11_r, -psi11_i
        elif current_gate_id==113: # S(t2) where t2
            psi10_r, psi10_i = -psi10_i, psi10_r
            psi11_r, psi11_i = -psi11_i, psi11_r
        elif current_gate_id==114: # Sdag(t2) where t2
            psi10_r, psi10_i = psi10_i, -psi10_r
            psi11_r, psi11_i = psi11_i, -psi11_r
        elif current_gate_id==115: # T(t2)
            INV_SQRT2 = 0.7071067811865475
            psi10_r, psi10_i = INV_SQRT2*(psi10_r-psi10_i), INV_SQRT2*(psi10_r+psi10_i)
            psi11_r, psi11_i = INV_SQRT2*(psi11_r-psi11_i), INV_SQRT2*(psi11_r+psi11_i)
        elif current_gate_id==116: # Tdag(t2)
            INV_SQRT2 = 0.7071067811865475
            psi10_r, psi10_i = INV_SQRT2*( psi10_r+psi10_i), INV_SQRT2*(-psi10_r+psi10_i)
            psi11_r, psi11_i = INV_SQRT2*( psi11_r+psi11_i), INV_SQRT2*(-psi11_r+psi11_i)
        elif current_gate_id==117: # H(t2)
            INV_SQRT2 = 0.7071067811865475
            psi00_r, psi10_r = INV_SQRT2*(psi00_r+psi10_r), INV_SQRT2*(psi00_r-psi10_r)
            psi00_i, psi10_i = INV_SQRT2*(psi00_i+psi10_i), INV_SQRT2*(psi00_i-psi10_i)
            psi01_r, psi11_r = INV_SQRT2*(psi01_r+psi11_r), INV_SQRT2*(psi01_r-psi11_r)
            psi01_i, psi11_i = INV_SQRT2*(psi01_i+psi11_i), INV_SQRT2*(psi01_i-psi11_i)
        elif current_gate_id==118: # sqrtX(t2)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t2(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==119: # sqrtXdag(t2)
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            psi00_r, psi00_i, psi01_r, psi01_i, psi10_r, psi10_i, psi11_r, psi11_i = _apply_1q_gate_on_t2(
                psi00_r, psi00_i, psi01_r, psi01_i, 
                psi10_r, psi10_i, psi11_r, psi11_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        elif current_gate_id==120: # cnot(c1,t2) where c1<t2
            # swap 01 and 11
            psi01_r, psi01_i, psi11_r, psi11_i = psi11_r, psi11_i, psi01_r, psi01_i
        elif current_gate_id==121: # cnot(c2,t1) where c2>t1
            # swap 10 and 11
            psi10_r, psi10_i, psi11_r, psi11_i = psi11_r, psi11_i, psi10_r, psi10_i
        elif current_gate_id==122: # cz(c,t) 
            psi11_r, psi11_i = -psi11_r, -psi11_i
        else: #if current_gate_id==123: # swap(t1,t2)
            psi01_r, psi01_i, psi10_r, psi10_i = psi10_r, psi10_i, psi01_r, psi01_i
        
    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out00_ptr = out_ptr + 2 * idx00
    out01_ptr = out_ptr + 2 * idx01
    out10_ptr = out_ptr + 2 * idx10
    out11_ptr = out_ptr + 2 * idx11
    
    tl.store(out00_ptr, psi00_r, mask=mask)
    tl.store(out00_ptr + 1, psi00_i, mask=mask)
    tl.store(out01_ptr, psi01_r, mask=mask)
    tl.store(out01_ptr + 1, psi01_i, mask=mask)
    tl.store(out10_ptr, psi10_r, mask=mask)
    tl.store(out10_ptr + 1, psi10_i, mask=mask)
    tl.store(out11_ptr, psi11_r, mask=mask)
    tl.store(out11_ptr + 1, psi11_i, mask=mask)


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
     9: cnot(t1,t2)
    10: cnot(t2,t1)
    11: cz(t1,t2) and cz(t2,t1)
    12: crx(c1t2), c1<t2
    13: crx(c2t1), c2>t1
    14: cry(c1t2), c1<t2
    15: cry(c2t1), c2>t1
    16: crz(c1t2), c1<t2
    17: crz(c2t1), c2>t1 
    未実装: (cphase, ch)
'''
def functional_apply_fused_two_qubit_block_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        smaller_target_qubit: int, 
        larger_target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 2)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    gate_id_tensor = torch.tensor(gate_id_list, device=state_vec.device, dtype=torch.int32).contiguous()

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _apply_fused_two_qubit_block_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        gate_id_tensor, 
        output_fp,
        n_qubits, 
        smaller_target_qubit,
        larger_target_qubit,
        batch_size, 
        n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        num_warps=warp_size,      # This is a tunable parameter
    )
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec
