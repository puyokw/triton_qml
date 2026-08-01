import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import _load_unitary_matrix, _apply_1q_gate, _apply_1q_diag_gate
from triton_qml.utils_kernel import (
    _create_Rx_matrix, _create_Ry_matrix, _create_Rz_diag_vec, 
    _create_sqrtX_matrix, _create_sqrtXdag_matrix
)
from triton_qml.utils_autograd import get_block_and_warp_size


@triton.jit
def _apply_n_1q_pauli_rotation_device(
    psi0_real, psi0_imag, psi1_real, psi1_imag,
    theta, 
    current_gate_id, # 0: rx, 1: ry, 2: rz 
):
    if current_gate_id==0: # rx
        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Rx_matrix(theta)
        # ゲートを適用
        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    elif current_gate_id==1: # ry
        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Ry_matrix(theta)
        # ゲートを適用
        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    else: # if current_gate_id==2: # rz
        # U_i をロード
        U_00_real, U_00_imag, U_11_real, U_11_imag = _create_Rz_diag_vec(theta)
        ## 対角ゲートを適用する
        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_diag_gate(
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, U_00_imag, U_11_real, U_11_imag
        )
    # 更新された状態を返す
    return psi0_real, psi0_imag, psi1_real, psi1_imag

@triton.jit
def _apply_n_consecutive_1q_pauli_rotation_gates_kernel(
    state_vec_ptr,
    theta_ptr, 
    gate_id_ptr,  
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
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
    transforms_per_batch = 1<<(n_qubits-1)
    mask = offset < transforms_per_batch

    # in_batch_idx = offset    
    in_batch_idx = offset & (transforms_per_batch-1)

    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1)
    a_part = in_batch_idx >> target_qubit
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part

    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit)

    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)

    accumlated_offset = 0
    for i in range(N_GATES):
        gate_id = tl.load(gate_id_ptr + i)
        # このゲートがバッチ処理されるべきかフラグを確認
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + batch_idx * is_batched_int
        theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size

        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_n_1q_pauli_rotation_device(
            psi0_real, psi0_imag, psi1_real, psi1_imag,
            theta, gate_id
        )

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out0_ptr = out_ptr + 2 * idx0
    out1_ptr = out_ptr + 2 * idx1
    
    tl.store(out0_ptr, psi0_real, mask=mask)
    tl.store(out0_ptr + 1, psi0_imag, mask=mask)
    tl.store(out1_ptr, psi1_real, mask=mask)
    tl.store(out1_ptr + 1, psi1_imag, mask=mask)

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
'''
def functional_apply_n_1q_pauli_rotation_gate_sequence_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        axis_list: list[int], 
        n_qubits: int, 
        target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(axis_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits-1)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if getattr(theta_i, 'ndim', 0) > 0 and len(theta_i) == batch_size:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat([t.flatten() for t in theta_list]).contiguous()
    axis_tensor = torch.tensor(axis_list, device=state_vec.device, dtype=torch.int32).contiguous()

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
    _apply_n_consecutive_1q_pauli_rotation_gates_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        axis_tensor, 
        output_fp,
        n_qubits, 
        target_qubit, 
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
def _apply_n_consecutive_1q_gates_kernel(
    state_vec_ptr,
    theta_ptr, 
    gate_id_ptr, 
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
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
    transforms_per_batch = 1<<(n_qubits-1)
    mask = offset < transforms_per_batch

    # in_batch_idx = offset    
    in_batch_idx = offset & (transforms_per_batch-1)

    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1)
    a_part = in_batch_idx >> target_qubit
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part

    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit)

    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)

    accumlated_offset = 0
    for i in range(N_GATES):
        raw_gate_id = tl.load(gate_id_ptr + i)
        gate_id  = raw_gate_id & 0xFF
        # target = (raw_gate_id >> 8) & 0xFF # 
        
        # このゲートがバッチ処理されるべきかフラグを確認
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        current_theta_ptr = theta_ptr + accumlated_offset + batch_idx * is_batched_int
        theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        accumlated_offset += (1-is_batched_int) + is_batched_int*batch_size

        if gate_id<=2: # rx, ry, rz
            psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_n_1q_pauli_rotation_device(
                psi0_real, psi0_imag, psi1_real, psi1_imag,
                theta, gate_id
            )
        elif gate_id==100: # X
            psi0_real, psi0_imag, psi1_real, psi1_imag = psi1_real, psi1_imag, psi0_real, psi0_imag
        elif gate_id==101: # Y
            psi0_real, psi0_imag, psi1_real, psi1_imag = psi1_imag, -psi1_real, -psi0_imag, psi0_real
        elif gate_id==102: # Z
            psi1_real, psi1_imag = -psi1_real, -psi1_imag
        elif gate_id==103: # S
            psi1_real, psi1_imag = -psi1_imag, psi1_real
        elif gate_id==104: # Sdag
            psi1_real, psi1_imag = psi1_imag, -psi1_real
        elif gate_id==105: # T
            # INV_SQRT2*(1+i)*(a+ib)=INV_SQRT2*((a-b)+i(a+b))
            INV_SQRT2 = 0.7071067811865475
            # tmp_psi1_real = INV_SQRT2*(psi1_real-psi1_imag)
            # tmp_psi1_imag = INV_SQRT2*(psi1_real+psi1_imag)
            psi1_real, psi1_imag = INV_SQRT2*(psi1_real-psi1_imag), INV_SQRT2*(psi1_real+psi1_imag)
        elif gate_id==106: # Tdag
            # INV_SQRT2*(1-i)*(a+ib)=INV_SQRT2*((a+b)+i(-a+b))
            INV_SQRT2 = 0.7071067811865475
            # tmp_psi1_real = INV_SQRT2*( psi1_real+psi1_imag)
            # tmp_psi1_imag = INV_SQRT2*(-psi1_real+psi1_imag)
            psi1_real, psi1_imag = INV_SQRT2*( psi1_real+psi1_imag), INV_SQRT2*(-psi1_real+psi1_imag)
        elif gate_id==107: # H
            # sqrt(2)=1.4142135623730951
            # 1/sqrt(2)=0.7071067811865475
            INV_SQRT2 = 0.7071067811865475
            # tmp_psi0_real = INV_SQRT2*(psi0_real+psi1_real)
            # tmp_psi0_imag = INV_SQRT2*(psi0_imag+psi1_imag)
            # tmp_psi1_real = INV_SQRT2*(psi0_real-psi1_real)
            # tmp_psi1_imag = INV_SQRT2*(psi0_imag-psi1_imag)
            # psi0_real, psi0_imag, psi1_real, psi1_imag = tmp_psi0_real, tmp_psi0_imag, tmp_psi1_real, tmp_psi1_imag
            psi0_real, psi1_real = INV_SQRT2*(psi0_real+psi1_real), INV_SQRT2*(psi0_real-psi1_real)
            psi0_imag, psi1_imag = INV_SQRT2*(psi0_imag+psi1_imag), INV_SQRT2*(psi0_imag-psi1_imag)
        elif gate_id==108:
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
        else: # if gate_id==109:
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    out0_ptr = out_ptr + 2 * idx0
    out1_ptr = out_ptr + 2 * idx1
    
    tl.store(out0_ptr, psi0_real, mask=mask)
    tl.store(out0_ptr + 1, psi0_imag, mask=mask)
    tl.store(out1_ptr, psi1_real, mask=mask)
    tl.store(out1_ptr + 1, psi1_imag, mask=mask)


def functional_apply_n_single_qubit_gate_sequence_triton(
        state_vec: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(gate_id_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 1)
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
    _apply_n_consecutive_1q_gates_kernel[grid](
        state_vec_fp,
        theta_tensor, 
        gate_id_tensor, 
        output_fp,
        n_qubits, 
        target_qubit, 
        batch_size, 
        N_GATES=n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        IN_PLACE=in_place,
        num_warps=warp_size,
    )
    return output_vec

