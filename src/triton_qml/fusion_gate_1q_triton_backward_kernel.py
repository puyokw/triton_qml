import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import (
    _load_unitary_matrix, _multiply_complex_numbers_real, _multiply_complex_numbers_imag, 
    _apply_1q_gate, _apply_1q_diag_gate, 
    _create_Rx_matrix, _create_Ry_matrix, _create_Rz_diag_vec, 
    _create_sqrtX_matrix, _create_sqrtXdag_matrix, 
    _calculate_dU_dtheta_rx, _calculate_dU_dtheta_ry, _calculate_dU_dtheta_rz_vec
)
from triton_qml.utils_autograd import get_block_and_warp_size

@triton.jit
def _backward_step(
    grad_out0_real, grad_out0_imag, grad_out1_real, grad_out1_imag,
    psi_in0_real, psi_in0_imag, psi_in1_real, psi_in1_imag,
    U_00_real, U_00_imag, U_01_real, U_01_imag,
    U_10_real, U_10_imag, U_11_real, U_11_imag,
    dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag,
    dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
):
    """
    1ゲート分の逆伝播計算を実行します。
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    vec_prime_psi0_real, vec_prime_psi0_imag, vec_prime_psi1_real, vec_prime_psi1_imag = _apply_1q_gate(
        psi_in0_real, psi_in0_imag, psi_in1_real, psi_in1_imag,
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag,
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out0_real, -grad_out0_imag, vec_prime_psi0_real, vec_prime_psi0_imag) \
                     + _multiply_complex_numbers_real(grad_out1_real, -grad_out1_imag, vec_prime_psi1_real, vec_prime_psi1_imag)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_in0_real, grad_in0_imag, grad_in1_real, grad_in1_imag = _apply_1q_gate(
        grad_out0_real, grad_out0_imag, grad_out1_real, grad_out1_imag,
        U_00_real, -U_00_imag, U_10_real, -U_10_imag,
        U_01_real, -U_01_imag, U_11_real, -U_11_imag
    )
    
    return grad_in0_real, grad_in0_imag, grad_in1_real, grad_in1_imag, grad_theta_real

@triton.jit
def _backward_diag_step(
    grad_out0_real, grad_out0_imag, grad_out1_real, grad_out1_imag,
    psi_in0_real, psi_in0_imag, psi_in1_real, psi_in1_imag,
    U_00_real, U_00_imag, U_11_real, U_11_imag,
    dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
):
    """
    1ゲート分の逆伝播計算を実行します。especially for diagonal gate
    1. grad_theta = Re(<grad_out | dU/dtheta | psi_in>)
    2. |grad_in> = U^dagger |grad_out>
    を計算します。
    """
    # |vec_prime> = dU/dtheta |psi_in> を計算
    vec_prime_psi0_real, vec_prime_psi0_imag, vec_prime_psi1_real, vec_prime_psi1_imag = _apply_1q_diag_gate(
        psi_in0_real, psi_in0_imag, psi_in1_real, psi_in1_imag,
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
    )

    # grad_theta = Re(<grad_out | vec_prime>) を計算
    grad_theta_real = _multiply_complex_numbers_real(grad_out0_real, -grad_out0_imag, vec_prime_psi0_real, vec_prime_psi0_imag) \
                     + _multiply_complex_numbers_real(grad_out1_real, -grad_out1_imag, vec_prime_psi1_real, vec_prime_psi1_imag)

    # |grad_in> = U^dagger |grad_out> を計算
    # U^dagger は U の転置共役 (U_ij -> U_ji*)
    grad_in0_real, grad_in0_imag, grad_in1_real, grad_in1_imag = _apply_1q_diag_gate(
        grad_out0_real, grad_out0_imag, grad_out1_real, grad_out1_imag,
        U_00_real, -U_00_imag, U_11_real, -U_11_imag
    )
    return grad_in0_real, grad_in0_imag, grad_in1_real, grad_in1_imag, grad_theta_real


@triton.jit
def _n_1q_pauli_rotation_sequence_backward_device(
    psi0_r, psi0_i, psi1_r, psi1_i, 
    adj0_r, adj0_i, adj1_r, adj1_i, 
    current_gate_id, current_theta
):
    if current_gate_id==0: # rx 
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Rx_matrix(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi0_r, psi0_i, psi1_r, psi1_i = _apply_1q_gate(
            psi0_r, psi0_i, psi1_r, psi1_i, 
            U00_r, -U00_i, U10_r, -U10_i,
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj0_r, adj0_i, adj1_r, adj1_i, grad_theta_real = _backward_step(
            adj0_r, adj0_i, adj1_r, adj1_i, 
            psi0_r, psi0_i, psi1_r, psi1_i, 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    elif current_gate_id==1: # ry 
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
        # reload  U
        U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_Ry_matrix(current_theta)                
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi0_r, psi0_i, psi1_r, psi1_i = _apply_1q_gate(
            psi0_r, psi0_i, psi1_r, psi1_i, 
            U00_r, -U00_i, U10_r, -U10_i,
            U01_r, -U01_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj0_r, adj0_i, adj1_r, adj1_i, grad_theta_real = _backward_step(
            adj0_r, adj0_i, adj1_r, adj1_i, 
            psi0_r, psi0_i, psi1_r, psi1_i, 
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    else: # elif current_gate_id==2: # rz 
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
        # reload  U
        U00_r, U00_i, U11_r, U11_i = _create_Rz_diag_vec(current_theta)
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi0_r, psi0_i, psi1_r, psi1_i  = _apply_1q_diag_gate(
            psi0_r, psi0_i, psi1_r, psi1_i, 
            U00_r, -U00_i, U11_r, -U11_i
        )
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        adj0_r, adj0_i, adj1_r, adj1_i, grad_theta_real = _backward_diag_step(
            adj0_r, adj0_i, adj1_r, adj1_i, 
            psi0_r, psi0_i, psi1_r, psi1_i, 
            U00_r, U00_i, U11_r, U11_i, 
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
    return psi0_r, psi0_i, psi1_r, psi1_i, adj0_r, adj0_i, adj1_r, adj1_i, grad_theta_real

@triton.jit
def _n_1q_pauli_rotation_sequence_backward_kernel(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    output_adj_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    gate_id_ptrs, 
    target_qubit, 
    batch_size, 
    len_flattend_theta, 
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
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
    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1) # % div_factor  # Bits below target_qubit
    a_part = in_batch_idx >> target_qubit # // div_factor # Bits above target_qubit
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part

    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit) # The corresponding index where the target_qubit is 1

    # 3. --- Load data from VRAM ---
    # Since complex numbers are interleaved (real, imag), we multiply indices by 2.
    psi0_ptr = final_state_vec_ptr + 2 * idx0
    psi1_ptr = final_state_vec_ptr + 2 * idx1
    # load initial state |psi>
    psi0_r = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_i = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_r = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_i = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    final_adj_state_ptr0_ptr = final_adj_state_ptr + 2* idx0
    final_adj_state_ptr1_ptr = final_adj_state_ptr + 2* idx1
    adj0_r = tl.load(final_adj_state_ptr0_ptr, mask=mask, other=0.0)
    adj0_i = tl.load(final_adj_state_ptr0_ptr + 1, mask=mask, other=0.0)
    adj1_r = tl.load(final_adj_state_ptr1_ptr, mask=mask, other=0.0)
    adj1_i = tl.load(final_adj_state_ptr1_ptr + 1, mask=mask, other=0.0)

    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_gate_id = tl.load(gate_id_ptrs + gate_idx)
        # grad_theta_real = tl.arange(0, BLOCK_SIZE) + 0.0
        psi0_r, psi0_i, psi1_r, psi1_i, \
        adj0_r, adj0_i, adj1_r, adj1_i, grad_theta_real = _n_1q_pauli_rotation_sequence_backward_device(
            psi0_r, psi0_i, psi1_r, psi1_i, 
            adj0_r, adj0_i, adj1_r, adj1_i, 
            current_gate_id, current_theta
        )
        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = output_adj_state_vec_ptr + 2 * idx0
    out1_ptr = output_adj_state_vec_ptr + 2 * idx1
    tl.store(out0_ptr,     adj0_r, mask=mask)
    tl.store(out0_ptr + 1, adj0_i, mask=mask)
    tl.store(out1_ptr,     adj1_r, mask=mask)
    tl.store(out1_ptr + 1, adj1_i, mask=mask)

def get_n_1q_pauli_rotation_gate_sequence_backward(
        final_state_vec: torch.Tensor, 
        final_adj_state: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, target_qubit: int
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(final_adj_state)
    transforms_per_batch = 1<<(n_qubits-1)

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
        # ctype = torch.complex64
    elif final_state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128
    
    final_state_vec_fp = final_state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    final_adj_state_fp = final_adj_state.contiguous().view(dtype)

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
    triton_kernel = _n_1q_pauli_rotation_sequence_backward_kernel[grid](
        final_state_vec_fp, # input
        final_adj_state_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, # output
        theta_tensor, 
        gate_id_tensor, 
        target_qubit, 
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

@triton.jit
def _n_single_qubit_gate_sequence_backward_kernel(
    final_state_vec_ptr, # input
    final_adj_state_ptr, # input
    output_adjoint_state_ptr, # output adjoint state
    grad_params_theta_ptr, # output
    theta_ptr, 
    gate_id_ptr, 
    target_qubit, 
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
    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1) # % div_factor  # Bits below target_qubit
    a_part = in_batch_idx >> target_qubit # // div_factor # Bits above target_qubit
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part

    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit) # The corresponding index where the target_qubit is 1

    psi0_ptr = final_state_vec_ptr + 2 * idx0
    psi1_ptr = final_state_vec_ptr + 2 * idx1
    # load initial state |psi>
    psi0_r = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_i = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_r = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_i = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    final_adj_state_ptr0_ptr = final_adj_state_ptr + 2* idx0
    final_adj_state_ptr1_ptr = final_adj_state_ptr + 2* idx1
    adj0_r = tl.load(final_adj_state_ptr0_ptr, mask=mask, other=0.0)
    adj0_i = tl.load(final_adj_state_ptr0_ptr + 1, mask=mask, other=0.0)
    adj1_r = tl.load(final_adj_state_ptr1_ptr, mask=mask, other=0.0)
    adj1_i = tl.load(final_adj_state_ptr1_ptr + 1, mask=mask, other=0.0)
    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_gate_id = tl.load(gate_id_ptr + gate_idx)
        # grad_theta_real = tl.arange(0, BLOCK_SIZE) + 0.0
        if current_gate_id<=2: # rx, ry, rz
            psi0_r, psi0_i, psi1_r, psi1_i, \
            adj0_r, adj0_i, adj1_r, adj1_i, grad_theta_real = _n_1q_pauli_rotation_sequence_backward_device(
                psi0_r, psi0_i, psi1_r, psi1_i, 
                adj0_r, adj0_i, adj1_r, adj1_i, 
                current_gate_id, current_theta
            )
        elif current_gate_id==100: # X
            psi0_r, psi0_i, psi1_r, psi1_i = psi1_r, psi1_i, psi0_r, psi0_i
            adj0_r, adj0_i, adj1_r, adj1_i = adj1_r, adj1_i, adj0_r, adj0_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==101: # Y
            psi0_r, psi0_i, psi1_r, psi1_i = psi1_i, -psi1_r, -psi0_i, psi0_r
            adj0_r, adj0_i, adj1_r, adj1_i = adj1_i, -adj1_r, -adj0_i, adj0_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==102: # Z
            psi1_r, psi1_i = -psi1_r, -psi1_i
            adj1_r, adj1_i = -adj1_r, -adj1_i
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==103: # S
            # U^dagger|psi>=S^dagger|psi>
            psi1_r, psi1_i = psi1_i, -psi1_r
            adj1_r, adj1_i = adj1_i, -adj1_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==104: # Sdag
            # U^dagger|psi>=S|psi>
            psi1_r, psi1_i = -psi1_i, psi1_r
            adj1_r, adj1_i = -adj1_i, adj1_r
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==105: # T
            # U^dagger|psi>=T^dag|psi>
            INV_SQRT2 = 0.7071067811865475
            psi1_r, psi1_i = INV_SQRT2*(psi1_r+psi1_i), INV_SQRT2*(-psi1_r+psi1_i)
            adj1_r, adj1_i = INV_SQRT2*(adj1_r+adj1_i), INV_SQRT2*(-adj1_r+adj1_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==106: # Tdag
            # U^dagger|psi>=T|psi>
            INV_SQRT2 = 0.7071067811865475
            psi1_r, psi1_i = INV_SQRT2*(psi1_r-psi1_i), INV_SQRT2*(psi1_r+psi1_i)
            adj1_r, adj1_i = INV_SQRT2*(adj1_r-adj1_i), INV_SQRT2*(adj1_r+adj1_i)
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        elif current_gate_id==107: # H
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
            INV_SQRT2 = 0.7071067811865475
            psi0_r, psi1_r = INV_SQRT2*(psi0_r+psi1_r), INV_SQRT2*(psi0_r-psi1_r)
            psi0_i, psi1_i = INV_SQRT2*(psi0_i+psi1_i), INV_SQRT2*(psi0_i-psi1_i)
            adj0_r, adj1_r = INV_SQRT2*(adj0_r+adj1_r), INV_SQRT2*(adj0_r-adj1_r)
            adj0_i, adj1_i = INV_SQRT2*(adj0_i+adj1_i), INV_SQRT2*(adj0_i-adj1_i)
        elif current_gate_id==108: # sqrtX
            # U^dagger|psi>=sqrtX^dagger|psi>
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtXdag_matrix()
            psi0_r, psi0_i, psi1_r, psi1_i = _apply_1q_gate(
                psi0_r, psi0_i, psi1_r, psi1_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            adj0_r, adj0_i, adj1_r, adj1_i = _apply_1q_gate(
                adj0_r, adj0_i, adj1_r, adj1_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)
        else: # current_gate_id==109: # sqrtXdag
            # U^dagger|psi>=sqrtX|psi>
            U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i = _create_sqrtX_matrix()
            psi0_r, psi0_i, psi1_r, psi1_i = _apply_1q_gate(
                psi0_r, psi0_i, psi1_r, psi1_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            adj0_r, adj0_i, adj1_r, adj1_i = _apply_1q_gate(
                adj0_r, adj0_i, adj1_r, adj1_i, 
                U00_r, U00_i, U01_r, U01_i,
                U10_r, U10_i, U11_r, U11_i
            )
            grad_theta_real = tl.zeros_like(current_theta) # treat as a temporal variable (dummy variable)

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * batch_size + batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    out0_ptr = output_adjoint_state_ptr + 2 * idx0
    out1_ptr = output_adjoint_state_ptr + 2 * idx1
    tl.store(out0_ptr,     adj0_r, mask=mask)
    tl.store(out0_ptr + 1, adj0_i, mask=mask)
    tl.store(out1_ptr,     adj1_r, mask=mask)
    tl.store(out1_ptr + 1, adj1_i, mask=mask)

def get_n_single_qubit_gate_sequence_backward_triton(
        final_state_vec: torch.Tensor, # final state vec
        final_adj_state: torch.Tensor, # adjoint state
        theta_list: list[torch.Tensor], 
        gate_id_list: list[int], 
        n_qubits: int, 
        target_qubit: int
    ):
    n_gates = len(gate_id_list)
    batch_size = final_state_vec.shape[0]
    output_adj_state_vec = torch.empty_like(final_adj_state)
    transforms_per_batch = 1<<(n_qubits-1)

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
    output_adj_state_vec_fp = output_adj_state_vec.view(dtype)
    final_adj_state_fp = final_adj_state.contiguous().view(dtype)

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
    triton_kernel = _n_single_qubit_gate_sequence_backward_kernel[grid](
        final_state_vec_fp, # input
        final_adj_state_fp, # input
        output_adj_state_vec_fp, # output
        output_grad_params_theta_fp, 
        theta_tensor, 
        gate_id_tensor, 
        target_qubit, 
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
    return output_adj_state_vec, output_grad_params_theta
