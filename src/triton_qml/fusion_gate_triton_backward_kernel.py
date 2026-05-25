import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import (
    _load_unitary_matrix, _multiply_complex_numbers_real, _multiply_complex_numbers_imag, 
    _apply_1q_gate, _apply_1q_diag_gate, 
    _create_Rx_matrix, _create_Ry_matrix, _create_Rz_diag_vec, 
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

'''
@triton.jit
def _n_1q_pauli_rotation_sequence_backward_kernel(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    theta_ptr, 
    axis_ptrs, 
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
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)

    theta_offset = len_flattend_theta
    for gate_idx in range(N_GATES-1,-1,-1):
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        is_batched_int = is_batched.to(tl.int32)
        theta_offset -= (1-is_batched_int) + is_batched_int*batch_size
        current_theta_ptr = theta_ptr + theta_offset + is_batched_int*batch_idx
        current_theta = tl.load(current_theta_ptr, mask=mask, other=0.0)
        current_axis = tl.load(axis_ptrs + gate_idx)
        # grad_theta_real = tl.arange(0, BLOCK_SIZE) + 0.0
        if current_axis==0: # rx 
            # load dU/dtheta
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rx(current_theta)
            # reload  U
            U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Rx_matrix(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U_00_real, -U_00_imag, U_10_real, -U_10_imag,
                U_01_real, -U_01_imag, U_11_real, -U_11_imag
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag, grad_theta_real = \
            _backward_step(
                grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U_00_real, U_00_imag, U_01_real, U_01_imag, 
                U_10_real, U_10_imag, U_11_real, U_11_imag,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        elif current_axis==1: # ry 
            # load dU/dtheta
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_ry(current_theta)
            # reload  U
            U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = _create_Ry_matrix(current_theta)                
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U_00_real, -U_00_imag, U_10_real, -U_10_imag,
                U_01_real, -U_01_imag, U_11_real, -U_11_imag
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag, grad_theta_real = \
            _backward_step(
                grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U_00_real, U_00_imag, U_01_real, U_01_imag, 
                U_10_real, U_10_imag, U_11_real, U_11_imag,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
                dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        else: # elif current_axis==2: # rz 
            # load dU/dtheta
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = _calculate_dU_dtheta_rz_vec(current_theta)
            # reload  U
            U_00_real, U_00_imag, U_11_real, U_11_imag = _create_Rz_diag_vec(current_theta)
            # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
            psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_diag_gate(
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U_00_real, -U_00_imag, U_11_real, -U_11_imag
            )
            # calculate <grad_out| dU_dtheta |psi>
            # return |grad_in>=U^dagger |grad_out>, dL_dtheta
            grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag, grad_theta_real = \
            _backward_diag_step(
                grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
                psi0_real, psi0_imag, psi1_real, psi1_imag, 
                U_00_real, U_00_imag, U_11_real, U_11_imag,
                dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_11_real, dU_dtheta_11_imag
            )
        # current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        current_grad_params_theta_ptr = grad_params_theta_ptr + theta_offset + is_batched_int * batch_idx
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1
    tl.store(out0_ptr,     grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, grad_output0_imag, mask=mask)
    tl.store(out1_ptr,     grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, grad_output1_imag, mask=mask)

def get_n_1q_pauli_rotation_gate_sequence_backward(
        final_state_vec: torch.Tensor, grad_output: torch.Tensor, 
        theta_list: list[torch.Tensor], 
        axis_list: list[int], 
        n_qubits: int, target_qubit: int
    ):
    n_gates = len(axis_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-1)

    is_batched_flag = 0
    for i, theta_i in enumerate(theta_list):
        if len(theta_i)>1:
            is_batched_flag |= (1<<i)
    theta_tensor = torch.cat(theta_list).contiguous()
    axis_tensor = torch.tensor(axis_list, device=final_state_vec.device, dtype=torch.int32).contiguous()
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
    triton_kernel = _n_1q_pauli_rotation_sequence_backward_kernel[grid](
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, # output
        theta_tensor, 
        axis_tensor, 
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
'''

@triton.jit
def _n_single_qubit_gate_sequence_backward_kernel_v2(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    U_ptrs, 
    dU_dtheta_ptrs, 
    target_qubit, 
    stride_U_n,
    stride_U_b,
    stride_grad_params, 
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
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)

    for gate_idx in range(N_GATES-1,-1,-1):
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        
        # calculate input psi to the current gate: |psi_in>=U^dagger |psi_out>
        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag, grad_theta_real = \
        _backward_step(
            grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1    
    tl.store(out0_ptr,     grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, grad_output0_imag, mask=mask)
    tl.store(out1_ptr,     grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, grad_output1_imag, mask=mask)

def get_n_single_qubit_gate_sequence_backward_v2(
        final_state_vec: torch.Tensor, grad_output: torch.Tensor, 
        U_list: list[torch.Tensor], 
        dU_dtheta_list: list[torch.Tensor], 
        n_qubits: int, target_qubit: int
    ):
    n_gates = len(U_list)
    batch_size = final_state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-1)

    is_batched_flag = 0
    for i, U in enumerate(U_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)

    if is_batched_flag == 0:
        processed_U_list = [U.unsqueeze(0) for U in U_list]
    else:
        processed_U_list = [U if U.ndim == 3 else U.unsqueeze(0).expand(batch_size, 2, 2) for U in U_list]
    U_tensor = torch.stack(processed_U_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    if is_batched_flag == 0:
        processed_dU_dtheta_list = [dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_list]
    else:
        processed_dU_dtheta_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0).expand(batch_size, 2, 2) for dU_dtheta in dU_dtheta_list]
    dU_dtheta_tensor = torch.stack(processed_dU_dtheta_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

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
    U_fp_ptrs = U_tensor.contiguous().view(dtype)
    dU_dtheta_fp_ptrs = dU_dtheta_tensor.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    output_grad_params_theta = torch.zeros( (n_gates, batch_size, ), device=final_state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)
    
    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2
    stride_grad_params = output_grad_params_theta.stride(0)


    block_size, warp_size = get_block_and_warp_size(n_qubits)
    # (512, 8) or (256,4)
    #block_size = 1024
    #warp_size = 16
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _n_single_qubit_gate_sequence_backward_kernel_v2[grid](
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, # output
        U_fp_ptrs, 
        dU_dtheta_fp_ptrs, 
        target_qubit, 
        stride_U_n,
        stride_U_b,
        stride_grad_params, 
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
def _single_qubit_gate_backward_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    grad_output_ptr, 
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    U_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    dU_dtheta_ptr, 
    # --- Tensor Metadata ---
    n_qubits: tl.constexpr,           # Total number of qubits
    target_qubit: tl.constexpr,       # The qubit to apply the gate to
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U_batch: tl.constexpr,     # Stride for the batch dimension of U1
    # --- Compile-time Constants ---
    IS_BATCHED_U: tl.constexpr, # Flag to indicate if U1 is batched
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
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    init_psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    init_psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    init_psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    init_psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)
    
    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, \
    U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U_ptr, batch_idx, stride_U_batch, mask, IS_BATCHED_U)
    # input: |psi>, output: |grad_output>
    dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, \
    dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag  = _load_unitary_matrix(dU_dtheta_ptr, batch_idx, stride_U_batch, mask, IS_BATCHED_U)

    # --- 逆伝播計算 ---
    final_grad_output0_real, final_grad_output0_imag, final_grad_output1_real, final_grad_output1_imag, grad_theta_real = _backward_step(
        grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
        init_psi0_real, init_psi0_imag, init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag, 
        dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, 
        dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag
    )

    block_grad_theta = tl.sum(grad_theta_real, axis=0)
    tl.atomic_add(grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1

    tl.store(out0_ptr, final_grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, final_grad_output0_imag, mask=mask)
    tl.store(out1_ptr, final_grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, final_grad_output1_imag, mask=mask)


def get_single_qubit_gate_backward(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U: torch.Tensor, dU_dtheta: torch.Tensor, 
                                       n_qubits: int, target_qubit: int):
    batch_size = state_vec.shape[0]
    is_batched_U = U.ndim == 3
    stride_U_batch = U.stride(0) * 2 if is_batched_U else 0

    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-1)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U_fp = U.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU_dtheta_fp = dU_dtheta.contiguous().view(dtype)

    grad_params_theta = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta_fp = grad_params_theta.contiguous().view(dtype)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _single_qubit_gate_backward_kernel[grid]( # assuming the same target qubit
        state_vec_fp, 
        grad_output_fp, 
        output_grad_state_vec_fp, # output
        grad_params_theta_fp, 
        U_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        dU_dtheta_fp, 

        n_qubits=n_qubits,           # Total number of qubits
        target_qubit=target_qubit,       # The qubit to apply the gate to
        transforms_per_batch=transforms_per_batch, 
        stride_U_batch=stride_U_batch, 
        IS_BATCHED_U=is_batched_U, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    return output_grad_state_vec, grad_params_theta


@triton.jit
def _fused_two_qubit_block_backward_kernel_v3(
    ### list を一本化 & intermediate_psi を毎回再計算(init_psiはre-load)###
    # assuming the same two target qubits
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    U_ptrs, 
    dU_dtheta_ptrs, 
    smaller_target_qubit_t1, 
    larger_target_qubit_t2, 
    stride_U_n,
    stride_U_b,
    stride_grad_params, 
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES_t1, 
    N_GATES_t2, 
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
    psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)
    
    grad_output_ptr00_ptr = grad_output_ptr + 2* idx00
    grad_output_ptr01_ptr = grad_output_ptr + 2* idx01
    grad_output_ptr10_ptr = grad_output_ptr + 2* idx10
    grad_output_ptr11_ptr = grad_output_ptr + 2* idx11
    grad_output00_real, grad_output00_imag = tl.load(grad_output_ptr00_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr00_ptr + 1, mask=mask, other=0.0)
    grad_output01_real, grad_output01_imag = tl.load(grad_output_ptr01_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr01_ptr + 1, mask=mask, other=0.0)
    grad_output10_real, grad_output10_imag = tl.load(grad_output_ptr10_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr10_ptr + 1, mask=mask, other=0.0)
    grad_output11_real, grad_output11_imag = tl.load(grad_output_ptr11_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr11_ptr + 1, mask=mask, other=0.0)
    
    # calculating gradients
    # calculated_grad_theta_real_list = ()
    for gate_idx in range(N_GATES_t1+N_GATES_t2-1,N_GATES_t1-1,-1): # <= (n_gates_t2-1,-1,-1)
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, \
        U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        
        psi00_real, psi00_imag, psi10_real, psi10_imag = _apply_1q_gate(
            psi00_real, psi00_imag, psi10_real, psi10_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        psi01_real, psi01_imag, psi11_real, psi11_imag = _apply_1q_gate(
            psi01_real, psi01_imag, psi11_real, psi11_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output00_real, grad_output00_imag, grad_output10_real, grad_output10_imag, grad_theta_real_0 = \
        _backward_step(
            grad_output00_real, grad_output00_imag, grad_output10_real, grad_output10_imag,
            psi00_real, psi00_imag, psi10_real, psi10_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_output01_real, grad_output01_imag, grad_output11_real, grad_output11_imag, grad_theta_real_1 = \
        _backward_step(
            grad_output01_real, grad_output01_imag, grad_output11_real, grad_output11_imag,
            psi01_real, psi01_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_0 + grad_theta_real_1
        # calculated_grad_theta_real_list += (grad_theta_real,)

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    for gate_idx in range(N_GATES_t1-1,-1,-1):
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        

        # calculate the input quantum state: |psi_in>=U^dagger |psi_out>
        psi00_real, psi00_imag, psi01_real, psi01_imag = _apply_1q_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate(
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output00_real, grad_output00_imag, grad_output01_real, grad_output01_imag, grad_theta_real_0 = \
        _backward_step(
            grad_output00_real, grad_output00_imag, grad_output01_real, grad_output01_imag,
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_output10_real, grad_output10_imag, grad_output11_real, grad_output11_imag, grad_theta_real_1 = \
        _backward_step(
            grad_output10_real, grad_output10_imag, grad_output11_real, grad_output11_imag,
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_0 + grad_theta_real_1
        # calculated_grad_theta_real_list += (grad_theta_real,)

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
        
    out00_ptr = grad_state_vec_ptr + 2 * idx00
    out01_ptr = grad_state_vec_ptr + 2 * idx01
    out10_ptr = grad_state_vec_ptr + 2 * idx10
    out11_ptr = grad_state_vec_ptr + 2 * idx11
    tl.store(out00_ptr,     grad_output00_real, mask=mask)
    tl.store(out00_ptr + 1, grad_output00_imag, mask=mask)
    tl.store(out01_ptr,     grad_output01_real, mask=mask)
    tl.store(out01_ptr + 1, grad_output01_imag, mask=mask)
    tl.store(out10_ptr,     grad_output10_real, mask=mask)
    tl.store(out10_ptr + 1, grad_output10_imag, mask=mask)
    tl.store(out11_ptr,     grad_output11_real, mask=mask)
    tl.store(out11_ptr + 1, grad_output11_imag, mask=mask)

def get_fused_two_qubit_block_backward_triton_v3(final_state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U_t1_list: list[torch.Tensor], U_t2_list: list[torch.Tensor], 
                                       dU_dtheta_t1_list: list[torch.Tensor], dU_dtheta_t2_list: list[torch.Tensor], 
                                       n_qubits: int, smaller_target_qubit_t1: int, larger_target_qubit_t2: int):
    n_gates_t1 = len(U_t1_list)
    n_gates_t2 = len(U_t2_list)
    assert n_gates_t1>0 and n_gates_t2>0
    batch_size = final_state_vec.shape[0]

    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-2)

    is_batched_flag = 0
    for i, U in enumerate(U_t1_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)
    for i, U in enumerate(U_t2_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<(i+n_gates_t1))


    if is_batched_flag == 0:
        processed_U_t1_list = [U.unsqueeze(0) for U in U_t1_list]
        processed_U_t2_list = [U.unsqueeze(0) for U in U_t2_list]
    else:
        processed_U_t1_list = [U if U.ndim == 3 else U.unsqueeze(0).expand(batch_size, 2, 2) for U in U_t1_list]
        processed_U_t2_list = [U if U.ndim == 3 else U.unsqueeze(0).expand(batch_size, 2, 2) for U in U_t2_list]
    U_tensor = torch.stack(processed_U_t1_list+processed_U_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    if is_batched_flag == 0:
        processed_dU_dtheta_t1_list = [dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t1_list]
        processed_dU_dtheta_t2_list = [dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t2_list]
    else:
        processed_dU_dtheta_t1_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0).expand(batch_size, 2, 2) for dU_dtheta in dU_dtheta_t1_list]
        processed_dU_dtheta_t2_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0).expand(batch_size, 2, 2) for dU_dtheta in dU_dtheta_t2_list]
    dU_dtheta = torch.stack(processed_dU_dtheta_t1_list+processed_dU_dtheta_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    final_state_vec_materialized = final_state_vec.resolve_conj()
    if final_state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif final_state_vec.dtype==torch.complex128:
        dtype = torch.float64

    final_state_vec_fp = final_state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U_fp = U_tensor.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU_dtheta_fp = dU_dtheta.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    output_grad_params_theta = torch.zeros( (n_gates_t1+n_gates_t2, batch_size, ), device=final_state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)

    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2
    stride_grad_params = output_grad_params_theta.stride(0)

    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_two_qubit_block_backward_kernel_v3[grid]( # assuming the same target qubit
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, 
        U_fp, 
        dU_dtheta_fp, 
        smaller_target_qubit_t1, 
        larger_target_qubit_t2, 
        stride_U_n,
        stride_U_b,
        stride_grad_params, 
        IS_BATCHED_FLAGS=is_batched_flag, 
        N_GATES_t1=n_gates_t1,
        N_GATES_t2=n_gates_t2, 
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


@triton.jit
def _fused_three_qubit_block_backward_kernel(
    # --- Pointers to Tensors ---
    final_state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    U_ptrs, 
    dU_dtheta_ptrs, 
    smaller_target_qubit_t1, 
    mid_target_qubit_t2, 
    larger_target_qubit_t3, 
    stride_U_n,
    stride_U_b,
    stride_grad_params, 
    N_GATES_t1, 
    N_GATES_t2, 
    N_GATES_t3, 
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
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
    low_part = in_batch_idx & ((1 << smaller_target_qubit_t1) - 1)
    lower_mid_part = (in_batch_idx & ((1 << (mid_target_qubit_t2 - 1)) - 1)) >> smaller_target_qubit_t1
    higher_mid_part = (in_batch_idx & ((1 << (larger_target_qubit_t3 - 2)) - 1)) >> (mid_target_qubit_t2-1)
    high_part = in_batch_idx >> (larger_target_qubit_t3 - 2)
    idx000_in_batch = low_part | (lower_mid_part << (smaller_target_qubit_t1+1)) | (higher_mid_part << (mid_target_qubit_t2+1)) | (high_part << (larger_target_qubit_t3+1))
    # print(f"{in_batch_idx:b}: {idx00_in_batch:b}")

    state_vec_dim = 1 << n_qubits
    idx000 = batch_idx * state_vec_dim + idx000_in_batch
    idx001 = idx000 | (1 << smaller_target_qubit_t1)
    idx010 = idx000 | (1 << mid_target_qubit_t2)
    idx011 = idx001 | (1 << mid_target_qubit_t2)
    
    idx100 = idx000 | (1 << larger_target_qubit_t3)
    idx101 = idx001 | (1 << larger_target_qubit_t3)
    idx110 = idx010 | (1 << larger_target_qubit_t3)
    idx111 = idx011 | (1 << larger_target_qubit_t3)

    psi000_ptr = final_state_vec_ptr + 2 * idx000
    psi001_ptr = final_state_vec_ptr + 2 * idx001
    psi010_ptr = final_state_vec_ptr + 2 * idx010
    psi011_ptr = final_state_vec_ptr + 2 * idx011

    psi100_ptr = final_state_vec_ptr + 2 * idx100
    psi101_ptr = final_state_vec_ptr + 2 * idx101
    psi110_ptr = final_state_vec_ptr + 2 * idx110
    psi111_ptr = final_state_vec_ptr + 2 * idx111

    psi000_real, psi000_imag = tl.load(psi000_ptr, mask=mask, other=0.0), tl.load(psi000_ptr+1, mask=mask, other=0.0)
    psi001_real, psi001_imag = tl.load(psi001_ptr, mask=mask, other=0.0), tl.load(psi001_ptr+1, mask=mask, other=0.0)
    psi010_real, psi010_imag = tl.load(psi010_ptr, mask=mask, other=0.0), tl.load(psi010_ptr+1, mask=mask, other=0.0)
    psi011_real, psi011_imag = tl.load(psi011_ptr, mask=mask, other=0.0), tl.load(psi011_ptr+1, mask=mask, other=0.0)

    psi100_real, psi100_imag = tl.load(psi100_ptr, mask=mask, other=0.0), tl.load(psi100_ptr+1, mask=mask, other=0.0)
    psi101_real, psi101_imag = tl.load(psi101_ptr, mask=mask, other=0.0), tl.load(psi101_ptr+1, mask=mask, other=0.0)
    psi110_real, psi110_imag = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
    psi111_real, psi111_imag = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)

    
    grad_output_ptr000_ptr = grad_output_ptr + 2* idx000
    grad_output_ptr001_ptr = grad_output_ptr + 2* idx001
    grad_output_ptr010_ptr = grad_output_ptr + 2* idx010
    grad_output_ptr011_ptr = grad_output_ptr + 2* idx011

    grad_output_ptr100_ptr = grad_output_ptr + 2* idx100
    grad_output_ptr101_ptr = grad_output_ptr + 2* idx101
    grad_output_ptr110_ptr = grad_output_ptr + 2* idx110
    grad_output_ptr111_ptr = grad_output_ptr + 2* idx111

    grad_output000_real, grad_output000_imag = tl.load(grad_output_ptr000_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr000_ptr + 1, mask=mask, other=0.0)
    grad_output001_real, grad_output001_imag = tl.load(grad_output_ptr001_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr001_ptr + 1, mask=mask, other=0.0)
    grad_output010_real, grad_output010_imag = tl.load(grad_output_ptr010_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr010_ptr + 1, mask=mask, other=0.0)
    grad_output011_real, grad_output011_imag = tl.load(grad_output_ptr011_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr011_ptr + 1, mask=mask, other=0.0)

    grad_output100_real, grad_output100_imag = tl.load(grad_output_ptr100_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr100_ptr + 1, mask=mask, other=0.0)
    grad_output101_real, grad_output101_imag = tl.load(grad_output_ptr101_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr101_ptr + 1, mask=mask, other=0.0)
    grad_output110_real, grad_output110_imag = tl.load(grad_output_ptr110_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr110_ptr + 1, mask=mask, other=0.0)
    grad_output111_real, grad_output111_imag = tl.load(grad_output_ptr111_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr111_ptr + 1, mask=mask, other=0.0)
    
    # calculating gradients
    # calculated_grad_theta_real_list = ()
    for gate_idx in range(N_GATES_t1+N_GATES_t2+N_GATES_t3-1,N_GATES_t1+N_GATES_t2-1,-1): # <= (n_gates_t3-1,-1,-1)
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, \
        U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        
        # update psi(|psi_in>=U^dagger |psi_out>)
        # psi000, psi100
        psi000_real, psi000_imag, psi100_real, psi100_imag = _apply_1q_gate(
            psi000_real, psi000_imag, psi100_real, psi100_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi001, psi101 
        psi001_real, psi001_imag, psi101_real, psi101_imag = _apply_1q_gate(
            psi001_real, psi001_imag, psi101_real, psi101_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi010, psi110
        psi010_real, psi010_imag, psi110_real, psi110_imag = _apply_1q_gate(
            psi010_real, psi010_imag, psi110_real, psi110_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi011, psi111
        psi011_real, psi011_imag, psi111_real, psi111_imag = _apply_1q_gate(
            psi011_real, psi011_imag, psi111_real, psi111_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        # psi000, psi100
        grad_output000_real, grad_output000_imag, grad_output100_real, grad_output100_imag, grad_theta_real_00 = \
        _backward_step(
            grad_output000_real, grad_output000_imag, grad_output100_real, grad_output100_imag,
            psi000_real, psi000_imag, psi100_real, psi100_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi001, psi101
        grad_output001_real, grad_output001_imag, grad_output101_real, grad_output101_imag, grad_theta_real_01 = \
        _backward_step(
            grad_output001_real, grad_output001_imag, grad_output101_real, grad_output101_imag,
            psi001_real, psi001_imag, psi101_real, psi101_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi010, psi110
        grad_output010_real, grad_output010_imag, grad_output110_real, grad_output110_imag, grad_theta_real_10 = \
        _backward_step(
            grad_output010_real, grad_output010_imag, grad_output110_real, grad_output110_imag,
            psi010_real, psi010_imag, psi110_real, psi110_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi011, psi111
        grad_output011_real, grad_output011_imag, grad_output111_real, grad_output111_imag, grad_theta_real_11 = \
        _backward_step(
            grad_output011_real, grad_output011_imag, grad_output111_real, grad_output111_imag,
            psi011_real, psi011_imag, psi111_real, psi111_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
        # calculated_grad_theta_real_list += (grad_theta_real,)

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    for gate_idx in range(N_GATES_t1+N_GATES_t2-1,N_GATES_t1-1,-1): # <= (n_gates_t2-1,-1,-1)
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, \
        U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        
        # update psi(|psi_in>=U^dagger |psi_out>)
        # psi000, psi010
        psi000_real, psi000_imag, psi010_real, psi010_imag = _apply_1q_gate(
            psi000_real, psi000_imag, psi010_real, psi010_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi001, psi011
        psi001_real, psi001_imag, psi011_real, psi011_imag = _apply_1q_gate(
            psi001_real, psi001_imag, psi011_real, psi011_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi100, psi110
        psi100_real, psi100_imag, psi110_real, psi110_imag = _apply_1q_gate(
            psi100_real, psi100_imag, psi110_real, psi110_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi101, psi111
        psi101_real, psi101_imag, psi111_real, psi111_imag = _apply_1q_gate(
            psi101_real, psi101_imag, psi111_real, psi111_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        # psi000, psi010
        grad_output000_real, grad_output000_imag, grad_output010_real, grad_output010_imag, grad_theta_real_00 = \
        _backward_step(
            grad_output000_real, grad_output000_imag, grad_output010_real, grad_output010_imag,
            psi000_real, psi000_imag, psi010_real, psi010_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi001, psi011
        grad_output001_real, grad_output001_imag, grad_output011_real, grad_output011_imag, grad_theta_real_01 = \
        _backward_step(
            grad_output001_real, grad_output001_imag, grad_output011_real, grad_output011_imag,
            psi001_real, psi001_imag, psi011_real, psi011_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi100, psi110
        grad_output100_real, grad_output100_imag, grad_output110_real, grad_output110_imag, grad_theta_real_10 = \
        _backward_step(
            grad_output100_real, grad_output100_imag, grad_output110_real, grad_output110_imag,
            psi100_real, psi100_imag, psi110_real, psi110_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi101, psi111
        grad_output101_real, grad_output101_imag, grad_output111_real, grad_output111_imag, grad_theta_real_11 = \
        _backward_step(
            grad_output101_real, grad_output101_imag, grad_output111_real, grad_output111_imag,
            psi101_real, psi101_imag, psi111_real, psi111_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
        # calculated_grad_theta_real_list += (grad_theta_real,)

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    for gate_idx in range(N_GATES_t1-1,-1,-1):
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        
        # update psi(|psi_in>=U^dagger |psi_out>)
        # psi000, psi001
        psi000_real, psi000_imag, psi001_real, psi001_imag = _apply_1q_gate(
            psi000_real, psi000_imag, psi001_real, psi001_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi010, psi011
        psi010_real, psi010_imag, psi011_real, psi011_imag = _apply_1q_gate(
            psi010_real, psi010_imag, psi011_real, psi011_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi100, psi101
        psi100_real, psi100_imag, psi101_real, psi101_imag = _apply_1q_gate(
            psi100_real, psi100_imag, psi101_real, psi101_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        # psi110, psi111
        psi110_real, psi110_imag, psi111_real, psi111_imag = _apply_1q_gate(
            psi110_real, psi110_imag, psi111_real, psi111_imag, 
            U_00_real, -U_00_imag, U_10_real, -U_10_imag,
            U_01_real, -U_01_imag, U_11_real, -U_11_imag
        )
        
        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        # psi000, psi001
        grad_output000_real, grad_output000_imag, grad_output001_real, grad_output001_imag, grad_theta_real_00 = \
        _backward_step(
            grad_output000_real, grad_output000_imag, grad_output001_real, grad_output001_imag,
            psi000_real, psi000_imag, psi001_real, psi001_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi010, psi011
        grad_output010_real, grad_output010_imag, grad_output011_real, grad_output011_imag, grad_theta_real_01 = \
        _backward_step(
            grad_output010_real, grad_output010_imag, grad_output011_real, grad_output011_imag,
            psi010_real, psi010_imag, psi011_real, psi011_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi100, psi101
        grad_output100_real, grad_output100_imag, grad_output101_real, grad_output101_imag, grad_theta_real_10 = \
        _backward_step(
            grad_output100_real, grad_output100_imag, grad_output101_real, grad_output101_imag,
            psi100_real, psi100_imag, psi101_real, psi101_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        # psi110, psi111
        grad_output110_real, grad_output110_imag, grad_output111_real, grad_output111_imag, grad_theta_real_11 = \
        _backward_step(
            grad_output110_real, grad_output110_imag, grad_output111_real, grad_output111_imag,
            psi110_real, psi110_imag, psi111_real, psi111_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_00 + grad_theta_real_01 + grad_theta_real_10 + grad_theta_real_11
        # calculated_grad_theta_real_list += (grad_theta_real,)

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
        
    out000_ptr = grad_state_vec_ptr + 2 * idx000
    out001_ptr = grad_state_vec_ptr + 2 * idx001
    out010_ptr = grad_state_vec_ptr + 2 * idx010
    out011_ptr = grad_state_vec_ptr + 2 * idx011

    out100_ptr = grad_state_vec_ptr + 2 * idx100
    out101_ptr = grad_state_vec_ptr + 2 * idx101
    out110_ptr = grad_state_vec_ptr + 2 * idx110
    out111_ptr = grad_state_vec_ptr + 2 * idx111

    tl.store(out000_ptr,     grad_output000_real, mask=mask)
    tl.store(out000_ptr + 1, grad_output000_imag, mask=mask)
    tl.store(out001_ptr,     grad_output001_real, mask=mask)
    tl.store(out001_ptr + 1, grad_output001_imag, mask=mask)
    tl.store(out010_ptr,     grad_output010_real, mask=mask)
    tl.store(out010_ptr + 1, grad_output010_imag, mask=mask)
    tl.store(out011_ptr,     grad_output011_real, mask=mask)
    tl.store(out011_ptr + 1, grad_output011_imag, mask=mask)

    tl.store(out100_ptr,     grad_output100_real, mask=mask)
    tl.store(out100_ptr + 1, grad_output100_imag, mask=mask)
    tl.store(out101_ptr,     grad_output101_real, mask=mask)
    tl.store(out101_ptr + 1, grad_output101_imag, mask=mask)
    tl.store(out110_ptr,     grad_output110_real, mask=mask)
    tl.store(out110_ptr + 1, grad_output110_imag, mask=mask)
    tl.store(out111_ptr,     grad_output111_real, mask=mask)
    tl.store(out111_ptr + 1, grad_output111_imag, mask=mask)

def get_fused_three_qubit_block_backward_triton(final_state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U_t1_list: list[torch.Tensor], U_t2_list: list[torch.Tensor], U_t3_list: list[torch.Tensor], 
                                       dU_dtheta_t1_list: list[torch.Tensor], dU_dtheta_t2_list: list[torch.Tensor], dU_dtheta_t3_list: list[torch.Tensor], 
                                       n_qubits: int, smaller_target_qubit_t1: int, mid_target_qubit_t2: int, larger_target_qubit_t3: int):
    n_gates_t1 = len(U_t1_list)
    n_gates_t2 = len(U_t2_list)
    n_gates_t3 = len(U_t3_list)
    assert n_gates_t1>0 and n_gates_t2>0 and n_gates_t3>0
    batch_size = final_state_vec.shape[0]

    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-3)

    is_batched_flag = 0
    for i, U in enumerate(U_t1_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)
    for i, U in enumerate(U_t2_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<(i+n_gates_t1))
    for i, U in enumerate(U_t3_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<(i+n_gates_t1+n_gates_t2))

    if is_batched_flag==0:
        processed_U_t1_list =[U.unsqueeze(0) for U in U_t1_list]
        processed_U_t2_list =[U.unsqueeze(0) for U in U_t2_list]
        processed_U_t3_list =[U.unsqueeze(0) for U in U_t3_list]
    else:
        processed_U_t1_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t1_list]
        processed_U_t2_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t2_list]
        processed_U_t3_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t3_list]
    U_tensor = torch.stack(processed_U_t1_list + processed_U_t2_list + processed_U_t3_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    if is_batched_flag==0:
        processed_dU_dtheta_t1_list = [dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t1_list]
        processed_dU_dtheta_t2_list = [dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t2_list]
        processed_dU_dtheta_t3_list = [dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t3_list]
    else:
        processed_dU_dtheta_t1_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0).expand(batch_size, 2, 2) for dU_dtheta in dU_dtheta_t1_list]
        processed_dU_dtheta_t2_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0).expand(batch_size, 2, 2) for dU_dtheta in dU_dtheta_t2_list]
        processed_dU_dtheta_t3_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0).expand(batch_size, 2, 2) for dU_dtheta in dU_dtheta_t3_list]
    dU_dtheta = torch.stack(processed_dU_dtheta_t1_list + processed_dU_dtheta_t2_list + processed_dU_dtheta_t3_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    final_state_vec_materialized = final_state_vec.resolve_conj()
    if final_state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif final_state_vec.dtype==torch.complex128:
        dtype = torch.float64

    final_state_vec_fp = final_state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U_fp = U_tensor.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU_dtheta_fp = dU_dtheta.contiguous().view(dtype)

    output_grad_params_theta = torch.zeros( (n_gates_t1 + n_gates_t2 + n_gates_t3, batch_size, ), device=final_state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)

    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2
    stride_grad_params = output_grad_params_theta.stride(0)

    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    _, warp_size = get_block_and_warp_size(n_qubits)
    block_size = 512
    # warp_size = 4 if n_qubits<=10 else 16
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_three_qubit_block_backward_kernel[grid]( # assuming the same target qubit
        final_state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, 
        U_fp, 
        dU_dtheta_fp, 
        smaller_target_qubit_t1, 
        mid_target_qubit_t2, 
        larger_target_qubit_t3, 
        stride_U_n,
        stride_U_b,
        stride_grad_params, 
        N_GATES_t1=n_gates_t1,
        N_GATES_t2=n_gates_t2, 
        N_GATES_t3=n_gates_t3, 
        IS_BATCHED_FLAGS=is_batched_flag, 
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




#############################################################################################################

# old version
@triton.jit
def _n_single_qubit_gate_sequence_backward_kernel(
    # --- Pointers to Tensors ---
    state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    U_ptrs, 
    dU_dtheta_ptrs, 
    target_qubit, 
    stride_U_n,
    stride_U_b,
    stride_grad_params, 
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    # load initial state |psi>
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)
    
    # U_list = ()
    intermediate_state_list = (psi0_real, psi0_imag, psi1_real, psi1_imag)
    for i in range(N_GATES-1):
        current_U_ptr = U_ptrs + i * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        # U_list += (U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag)
        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        intermediate_state_list += (psi0_real, psi0_imag, psi1_real, psi1_imag)

    for gate_idx in range(N_GATES-1,-1,-1):
        # gate_idx = N_GATES-1-i
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)

        intermediate_psi0_real = intermediate_state_list[4*gate_idx+0]
        intermediate_psi0_imag = intermediate_state_list[4*gate_idx+1]
        intermediate_psi1_real = intermediate_state_list[4*gate_idx+2]
        intermediate_psi1_imag = intermediate_state_list[4*gate_idx+3]

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag, grad_theta_real = \
        _backward_step(
            grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
            intermediate_psi0_real, intermediate_psi0_imag, intermediate_psi1_real, intermediate_psi1_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1    
    tl.store(out0_ptr,     grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, grad_output0_imag, mask=mask)
    tl.store(out1_ptr,     grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, grad_output1_imag, mask=mask)

def get_n_single_qubit_gate_sequence_backward(
        state_vec: torch.Tensor, grad_output: torch.Tensor, 
        U_list: list[torch.Tensor], 
        dU_dtheta_list: list[torch.Tensor], 
        n_qubits: int, target_qubit: int
    ):
    n_gates = len(U_list)
    batch_size = state_vec.shape[0]
    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-1)

    processed_U_list = [U if U.ndim == 3 else U.unsqueeze(0) for U in U_list]
    U_tensor = torch.stack(processed_U_list, dim=0).contiguous() # (n_gates,b or 1,2,2)
    processed_dU_dtheta_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_list]
    dU_dtheta_tensor = torch.stack(processed_dU_dtheta_list, dim=0).contiguous() # (n_gates,b or 1,2,2)


    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
        # ctype = torch.complex64
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128
    
    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    U_fp_ptrs = U_tensor.contiguous().view(dtype)
    dU_dtheta_fp_ptrs = dU_dtheta_tensor.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    output_grad_params_theta = torch.zeros( (n_gates, batch_size, ), device=state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)
    
    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2
    stride_grad_params = output_grad_params_theta.stride(0)

    is_batched_flag = 0
    for i, U in enumerate(U_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    triton_kernel = _n_single_qubit_gate_sequence_backward_kernel[grid](
        state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, # output
        U_fp_ptrs, 
        dU_dtheta_fp_ptrs, 
        target_qubit, 
        stride_U_n,
        stride_U_b,
        stride_grad_params, 
        IS_BATCHED_FLAGS=is_batched_flag,
        N_GATES=n_gates,
        n_qubits=n_qubits,
        transforms_per_batch=transforms_per_batch,
        BLOCK_SIZE=block_size,
        n_warps=warp_size,
    )
    # with open(f'triton_PTX_{n_gates}gates_v2.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, output_grad_params_theta






@triton.jit
def _two_consequence_gates_backward_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    grad_output_ptr, 
    grad_state_vec_ptr, # output
    grad_params_theta1_ptr, # output
    grad_params_theta2_ptr, # output
    U1_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U2_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    dU1_dtheta1_ptr, 
    dU2_dtheta2_ptr, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    target_qubit: tl.constexpr,       # The qubit to apply the gate to
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1_batch: tl.constexpr,     # Stride for the batch dimension of U1
    stride_U2_batch: tl.constexpr,     # Stride for the batch dimension of U2
    IS_BATCHED_U1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2: tl.constexpr, # Flag to indicate if U2 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1    
    init_psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    init_psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    init_psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    init_psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)

    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)
    # U_1 |psi>
    intermediate_psi0_real, intermediate_psi0_imag, intermediate_psi1_real, intermediate_psi1_imag = _apply_1q_gate(
        init_psi0_real, init_psi0_imag, init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag)


    # input: U_1|psi>, output: grad_output
    dU2_dtheta2_00_real, dU2_dtheta2_00_imag, dU2_dtheta2_01_real, dU2_dtheta2_01_imag, \
    dU2_dtheta2_10_real, dU2_dtheta2_10_imag, dU2_dtheta2_11_real, dU2_dtheta2_11_imag  = _load_unitary_matrix(dU2_dtheta2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)
        
    U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, \
    U2_10_real, U2_10_imag, U2_11_real, U2_11_imag = _load_unitary_matrix(U2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)

    # --- 逆伝播ステップ2: U2を通過 ---
    intermediate_grad_output0_real, intermediate_grad_output0_imag, intermediate_grad_output1_real, intermediate_grad_output1_imag, grad_theta2_real = _backward_step(
        grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
        intermediate_psi0_real, intermediate_psi0_imag, intermediate_psi1_real, intermediate_psi1_imag, 
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag,
        dU2_dtheta2_00_real, dU2_dtheta2_00_imag, dU2_dtheta2_01_real, dU2_dtheta2_01_imag, 
        dU2_dtheta2_10_real, dU2_dtheta2_10_imag, dU2_dtheta2_11_real, dU2_dtheta2_11_imag
    )


    # grad_theta1を求める
    # input: |psi>, output: U_2 |grad_output>
    dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, \
    dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag  = _load_unitary_matrix(dU1_dtheta1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)

    # --- 逆伝播ステップ1: U1を通過 ---
    final_grad_output0_real, final_grad_output0_imag, final_grad_output1_real, final_grad_output1_imag, grad_theta1_real = _backward_step(
        intermediate_grad_output0_real, intermediate_grad_output0_imag, intermediate_grad_output1_real, intermediate_grad_output1_imag,
        init_psi0_real, init_psi0_imag, init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag, 
        dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, 
        dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag
    )

    block_grad_theta1 = tl.sum(grad_theta1_real, axis=0)
    block_grad_theta2 = tl.sum(grad_theta2_real, axis=0)
    tl.atomic_add(grad_params_theta1_ptr + batch_idx, block_grad_theta1, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta2_ptr + batch_idx, block_grad_theta2, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1    
    tl.store(out0_ptr, final_grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, final_grad_output0_imag, mask=mask)
    tl.store(out1_ptr, final_grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, final_grad_output1_imag, mask=mask)

def get_two_consequence_gates_backward(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U1: torch.Tensor, U2: torch.Tensor, 
                                       dU1_dtheta1: torch.Tensor, dU2_dtheta2: torch.Tensor, n_qubits: int, target_qubit: int):
    batch_size = state_vec.shape[0]
    is_batched_U1 = U1.ndim == 3
    is_batched_U2 = U2.ndim == 3
    stride_U1_batch = U1.stride(0) * 2 if is_batched_U1 else 0
    stride_U2_batch = U2.stride(0) * 2 if is_batched_U2 else 0

    output_grad_state_vec = torch.empty_like(grad_output)
    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    transforms_per_batch = 1<<(n_qubits-1)
    # num_transforms = batch_size * transforms_per_batch

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
        # ctype = torch.complex64
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U1_fp = U1.contiguous().view(dtype)
    U2_fp = U2.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU1_dtheta1_fp = dU1_dtheta1.contiguous().view(dtype)
    dU2_dtheta2_fp = dU2_dtheta2.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    grad_params_theta1 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta2 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta1_fp = grad_params_theta1.contiguous().view(dtype)
    grad_params_theta2_fp = grad_params_theta2.contiguous().view(dtype)
    
    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    _two_consequence_gates_backward_kernel[grid]( # assuming the same target qubit
        state_vec_fp, 
        grad_output_fp, 
        output_grad_state_vec_fp, # output
        grad_params_theta1_fp, 
        grad_params_theta2_fp,
        U1_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U2_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        dU1_dtheta1_fp, 
        dU2_dtheta2_fp, 

        n_qubits=n_qubits,           # Total number of qubits
        target_qubit=target_qubit,       # The qubit to apply the gate to
        # batch_size,         # Batch size
        transforms_per_batch=transforms_per_batch, 
        stride_U1_batch=stride_U1_batch, 
        stride_U2_batch=stride_U2_batch, 
        IS_BATCHED_U1=is_batched_U1, 
        IS_BATCHED_U2=is_batched_U2, 
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    return output_grad_state_vec, grad_params_theta1, grad_params_theta2


@triton.jit
def _three_consequence_gates_backward_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    grad_output_ptr, 
    grad_state_vec_ptr, # output
    grad_params_theta1_ptr, # output
    grad_params_theta2_ptr, # output
    grad_params_theta3_ptr, # output
    U1_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U2_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U3_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    dU1_dtheta1_ptr, 
    dU2_dtheta2_ptr, 
    dU3_dtheta3_ptr, 
    # --- Tensor Metadata ---
    n_qubits: tl.constexpr,           # Total number of qubits
    target_qubit: tl.constexpr,       # The qubit to apply the gate to
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1_batch: tl.constexpr,     # Stride for the batch dimension of U1
    stride_U2_batch: tl.constexpr,     # Stride for the batch dimension of U2
    stride_U3_batch: tl.constexpr,     # Stride for the batch dimension of U3
    # --- Compile-time Constants ---
    IS_BATCHED_U1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2: tl.constexpr, # Flag to indicate if U2 is batched
    IS_BATCHED_U3: tl.constexpr, # Flag to indicate if U3 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1    
    init_psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    init_psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    init_psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    init_psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)

    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, \
    U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)
    # U_1 |psi>
    intermediate_U1_psi0_real, intermediate_U1_psi0_imag, \
    intermediate_U1_psi1_real, intermediate_U1_psi1_imag = _apply_1q_gate(
        init_psi0_real, init_psi0_imag, 
        init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag)

    U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, \
    U2_10_real, U2_10_imag, U2_11_real, U2_11_imag = _load_unitary_matrix(U2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)
    # U_2 U_1 |psi>
    intermediate_U2U1_psi0_real, intermediate_U2U1_psi0_imag, intermediate_U2U1_psi1_real, intermediate_U2U1_psi1_imag = _apply_1q_gate(
        intermediate_U1_psi0_real, intermediate_U1_psi0_imag, 
        intermediate_U1_psi1_real, intermediate_U1_psi1_imag,
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag)

    # input: U_2 U_1|psi>, output: grad_output
    dU3_dtheta3_00_real, dU3_dtheta3_00_imag, dU3_dtheta3_01_real, dU3_dtheta3_01_imag, \
    dU3_dtheta3_10_real, dU3_dtheta3_10_imag, dU3_dtheta3_11_real, dU3_dtheta3_11_imag  = _load_unitary_matrix(dU3_dtheta3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)

    # to get  <grad_output| U_3^dagger
    U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, \
    U3_10_real, U3_10_imag, U3_11_real, U3_11_imag = _load_unitary_matrix(U3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)

    # --- 逆伝播ステップ3: U3を通過 ---
    intermediate_U3_grad_output0_real, intermediate_U3_grad_output0_imag, intermediate_U3_grad_output1_real, intermediate_U3_grad_output1_imag, grad_theta3_real = _backward_step(
        grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
        intermediate_U2U1_psi0_real, intermediate_U2U1_psi0_imag, intermediate_U2U1_psi1_real, intermediate_U2U1_psi1_imag, 
        U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, 
        U3_10_real, U3_10_imag, U3_11_real, U3_11_imag, 
        dU3_dtheta3_00_real, dU3_dtheta3_00_imag, dU3_dtheta3_01_real, dU3_dtheta3_01_imag, 
        dU3_dtheta3_10_real, dU3_dtheta3_10_imag, dU3_dtheta3_11_real, dU3_dtheta3_11_imag
    )

    # input: U_1|psi>, grad output: <grad_output| U_3^dagger
    dU2_dtheta2_00_real, dU2_dtheta2_00_imag, dU2_dtheta2_01_real, dU2_dtheta2_01_imag, \
    dU2_dtheta2_10_real, dU2_dtheta2_10_imag, dU2_dtheta2_11_real, dU2_dtheta2_11_imag  = _load_unitary_matrix(dU2_dtheta2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)

    # --- 逆伝播ステップ2: U2を通過 ---
    intermediate_U2U3_grad_output0_real, intermediate_U2U3_grad_output0_imag, intermediate_U2U3_grad_output1_real, intermediate_U2U3_grad_output1_imag, grad_theta2_real = _backward_step(
        intermediate_U3_grad_output0_real, intermediate_U3_grad_output0_imag, intermediate_U3_grad_output1_real, intermediate_U3_grad_output1_imag,
        intermediate_U1_psi0_real, intermediate_U1_psi0_imag, intermediate_U1_psi1_real, intermediate_U1_psi1_imag, 
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag,
        dU2_dtheta2_00_real, dU2_dtheta2_00_imag, dU2_dtheta2_01_real, dU2_dtheta2_01_imag, 
        dU2_dtheta2_10_real, dU2_dtheta2_10_imag, dU2_dtheta2_11_real, dU2_dtheta2_11_imag
    )

    # grad_theta1を求める
    # input: |psi>, grad output: <grad_output| U3^dagger U2^dagger
    dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, \
    dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag  = _load_unitary_matrix(dU1_dtheta1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)

    # --- 逆伝播ステップ1: U1を通過 ---
    final_grad_output0_real, final_grad_output0_imag, final_grad_output1_real, final_grad_output1_imag, grad_theta1_real = _backward_step(
        intermediate_U2U3_grad_output0_real, intermediate_U2U3_grad_output0_imag, intermediate_U2U3_grad_output1_real, intermediate_U2U3_grad_output1_imag,
        init_psi0_real, init_psi0_imag, init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag, 
        dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, 
        dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag
    )

    block_grad_theta1 = tl.sum(grad_theta1_real, axis=0)
    block_grad_theta2 = tl.sum(grad_theta2_real, axis=0)
    block_grad_theta3 = tl.sum(grad_theta3_real, axis=0)
    tl.atomic_add(grad_params_theta1_ptr + batch_idx, block_grad_theta1, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta2_ptr + batch_idx, block_grad_theta2, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta3_ptr + batch_idx, block_grad_theta3, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1    
    tl.store(out0_ptr, final_grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, final_grad_output0_imag, mask=mask)
    tl.store(out1_ptr, final_grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, final_grad_output1_imag, mask=mask)

def get_three_consequence_gates_backward(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U1: torch.Tensor, U2: torch.Tensor, U3: torch.Tensor, 
                                       dU1_dtheta1: torch.Tensor, dU2_dtheta2: torch.Tensor, dU3_dtheta3: torch.Tensor, 
                                       n_qubits: int, target_qubit: int):
    batch_size = state_vec.shape[0]
    is_batched_U1 = U1.ndim == 3
    is_batched_U2 = U2.ndim == 3
    is_batched_U3 = U3.ndim == 3
    stride_U1_batch = U1.stride(0) * 2 if is_batched_U1 else 0
    stride_U2_batch = U2.stride(0) * 2 if is_batched_U2 else 0
    stride_U3_batch = U3.stride(0) * 2 if is_batched_U3 else 0

    output_grad_state_vec = torch.empty_like(grad_output)
    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    transforms_per_batch = 1<<(n_qubits-1)
    # num_transforms = batch_size * transforms_per_batch

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
        # ctype = torch.complex64
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U1_fp = U1.contiguous().view(dtype)
    U2_fp = U2.contiguous().view(dtype)
    U3_fp = U3.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU1_dtheta1_fp = dU1_dtheta1.contiguous().view(dtype)
    dU2_dtheta2_fp = dU2_dtheta2.contiguous().view(dtype)
    dU3_dtheta3_fp = dU3_dtheta3.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    grad_params_theta1 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta2 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta3 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta1_fp = grad_params_theta1.contiguous().view(dtype)
    grad_params_theta2_fp = grad_params_theta2.contiguous().view(dtype)
    grad_params_theta3_fp = grad_params_theta3.contiguous().view(dtype)
    
    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    _three_consequence_gates_backward_kernel[grid]( # assuming the same target qubit
        state_vec_fp, 
        grad_output_fp, 
        output_grad_state_vec_fp, # output
        grad_params_theta1_fp, 
        grad_params_theta2_fp,
        grad_params_theta3_fp,
        U1_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U2_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U3_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        dU1_dtheta1_fp, 
        dU2_dtheta2_fp, 
        dU3_dtheta3_fp, 

        n_qubits=n_qubits,           # Total number of qubits
        target_qubit=target_qubit,       # The qubit to apply the gate to
        # batch_size,         # Batch size
        transforms_per_batch=transforms_per_batch, 
        stride_U1_batch=stride_U1_batch, 
        stride_U2_batch=stride_U2_batch, 
        stride_U3_batch=stride_U3_batch, 
        IS_BATCHED_U1=is_batched_U1, 
        IS_BATCHED_U2=is_batched_U2, 
        IS_BATCHED_U3=is_batched_U3, 
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    return output_grad_state_vec, grad_params_theta1, grad_params_theta2, grad_params_theta3


@triton.jit
def _four_consequence_gates_backward_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    grad_output_ptr, 
    grad_state_vec_ptr, # output
    grad_params_theta1_ptr, # output
    grad_params_theta2_ptr, # output
    grad_params_theta3_ptr, # output
    grad_params_theta4_ptr, # output
    U1_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U2_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U3_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U4_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    dU1_dtheta1_ptr, 
    dU2_dtheta2_ptr, 
    dU3_dtheta3_ptr, 
    dU4_dtheta4_ptr, 
    # --- Tensor Metadata ---
    n_qubits: tl.constexpr,           # Total number of qubits
    target_qubit: tl.constexpr,       # The qubit to apply the gate to
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1_batch: tl.constexpr,     # Stride for the batch dimension of U1
    stride_U2_batch: tl.constexpr,     # Stride for the batch dimension of U2
    stride_U3_batch: tl.constexpr,     # Stride for the batch dimension of U3
    stride_U4_batch: tl.constexpr,     # Stride for the batch dimension of U4
    # --- Compile-time Constants ---
    IS_BATCHED_U1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2: tl.constexpr, # Flag to indicate if U2 is batched
    IS_BATCHED_U3: tl.constexpr, # Flag to indicate if U3 is batched
    IS_BATCHED_U4: tl.constexpr, # Flag to indicate if U4 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1    
    init_psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    init_psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    init_psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    init_psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)
    
    grad_output_ptr0_ptr = grad_output_ptr + 2* idx0
    grad_output_ptr1_ptr = grad_output_ptr + 2* idx1
    grad_output0_real = tl.load(grad_output_ptr0_ptr, mask=mask, other=0.0)
    grad_output0_imag = tl.load(grad_output_ptr0_ptr + 1, mask=mask, other=0.0)
    grad_output1_real = tl.load(grad_output_ptr1_ptr, mask=mask, other=0.0)
    grad_output1_imag = tl.load(grad_output_ptr1_ptr + 1, mask=mask, other=0.0)

    # preparing intermediate states
    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, \
    U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)
    # U_1 |psi>
    intermediate_U1_psi0_real, intermediate_U1_psi0_imag, \
    intermediate_U1_psi1_real, intermediate_U1_psi1_imag = _apply_1q_gate(
        init_psi0_real, init_psi0_imag, 
        init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag)

    U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, \
    U2_10_real, U2_10_imag, U2_11_real, U2_11_imag = _load_unitary_matrix(U2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)
    # U_2 U_1 |psi>
    intermediate_U2U1_psi0_real, intermediate_U2U1_psi0_imag, \
    intermediate_U2U1_psi1_real, intermediate_U2U1_psi1_imag = _apply_1q_gate(
        intermediate_U1_psi0_real, intermediate_U1_psi0_imag, 
        intermediate_U1_psi1_real, intermediate_U1_psi1_imag,
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag)

    U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, \
    U3_10_real, U3_10_imag, U3_11_real, U3_11_imag = _load_unitary_matrix(U3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)
    # U_3 U_2 U_1 |psi>
    intermediate_U3U2U1_psi0_real, intermediate_U3U2U1_psi0_imag, \
    intermediate_U3U2U1_psi1_real, intermediate_U3U2U1_psi1_imag = _apply_1q_gate(
        intermediate_U2U1_psi0_real, intermediate_U2U1_psi0_imag, 
        intermediate_U2U1_psi1_real, intermediate_U2U1_psi1_imag,
        U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, 
        U3_10_real, U3_10_imag, U3_11_real, U3_11_imag)


    # input: U_3 U_2 U_1|psi>, output: grad_output
    dU4_dtheta4_00_real, dU4_dtheta4_00_imag, dU4_dtheta4_01_real, dU4_dtheta4_01_imag, \
    dU4_dtheta4_10_real, dU4_dtheta4_10_imag, dU4_dtheta4_11_real, dU4_dtheta4_11_imag  = _load_unitary_matrix(dU4_dtheta4_ptr, batch_idx, stride_U4_batch, mask, IS_BATCHED_U4)

    # to get  <grad_output| U_4^dagger
    U4_00_real, U4_00_imag, U4_01_real, U4_01_imag, \
    U4_10_real, U4_10_imag, U4_11_real, U4_11_imag = _load_unitary_matrix(U4_ptr, batch_idx, stride_U4_batch, mask, IS_BATCHED_U4)

    # --- 逆伝播ステップ3: U3を通過 ---
    intermediate_U4_grad_output0_real, intermediate_U4_grad_output0_imag, intermediate_U4_grad_output1_real, intermediate_U4_grad_output1_imag, grad_theta4_real = _backward_step(
        grad_output0_real, grad_output0_imag, grad_output1_real, grad_output1_imag,
        intermediate_U3U2U1_psi0_real, intermediate_U3U2U1_psi0_imag, intermediate_U3U2U1_psi1_real, intermediate_U3U2U1_psi1_imag, 
        U4_00_real, U4_00_imag, U4_01_real, U4_01_imag, 
        U4_10_real, U4_10_imag, U4_11_real, U4_11_imag, 
        dU4_dtheta4_00_real, dU4_dtheta4_00_imag, dU4_dtheta4_01_real, dU4_dtheta4_01_imag, 
        dU4_dtheta4_10_real, dU4_dtheta4_10_imag, dU4_dtheta4_11_real, dU4_dtheta4_11_imag
    )

    # input: U_2 U_1|psi>, output: <grad_output| U_4^dagger
    dU3_dtheta3_00_real, dU3_dtheta3_00_imag, dU3_dtheta3_01_real, dU3_dtheta3_01_imag, \
    dU3_dtheta3_10_real, dU3_dtheta3_10_imag, dU3_dtheta3_11_real, dU3_dtheta3_11_imag  = _load_unitary_matrix(dU3_dtheta3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)

    # to get  <grad_output| U_4^dagger U_3^dagger
    U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, \
    U3_10_real, U3_10_imag, U3_11_real, U3_11_imag = _load_unitary_matrix(U3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)

    # --- 逆伝播ステップ3: U3を通過 ---
    intermediate_U3U4_grad_output0_real, intermediate_U3U4_grad_output0_imag, intermediate_U3U4_grad_output1_real, intermediate_U3U4_grad_output1_imag, grad_theta3_real = _backward_step(
        intermediate_U4_grad_output0_real, intermediate_U4_grad_output0_imag, intermediate_U4_grad_output1_real, intermediate_U4_grad_output1_imag, 
        intermediate_U2U1_psi0_real, intermediate_U2U1_psi0_imag, intermediate_U2U1_psi1_real, intermediate_U2U1_psi1_imag, 
        U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, 
        U3_10_real, U3_10_imag, U3_11_real, U3_11_imag, 
        dU3_dtheta3_00_real, dU3_dtheta3_00_imag, dU3_dtheta3_01_real, dU3_dtheta3_01_imag, 
        dU3_dtheta3_10_real, dU3_dtheta3_10_imag, dU3_dtheta3_11_real, dU3_dtheta3_11_imag
    )

    # input: U_1|psi>, grad output: <grad_output| U_3^dagger
    dU2_dtheta2_00_real, dU2_dtheta2_00_imag, dU2_dtheta2_01_real, dU2_dtheta2_01_imag, \
    dU2_dtheta2_10_real, dU2_dtheta2_10_imag, dU2_dtheta2_11_real, dU2_dtheta2_11_imag  = _load_unitary_matrix(dU2_dtheta2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)

    # --- 逆伝播ステップ2: U2を通過 ---
    intermediate_U2U3U4_grad_output0_real, intermediate_U2U3U4_grad_output0_imag, intermediate_U2U3U4_grad_output1_real, intermediate_U2U3U4_grad_output1_imag, grad_theta2_real = _backward_step(
        intermediate_U3U4_grad_output0_real, intermediate_U3U4_grad_output0_imag, intermediate_U3U4_grad_output1_real, intermediate_U3U4_grad_output1_imag, 
        intermediate_U1_psi0_real, intermediate_U1_psi0_imag, intermediate_U1_psi1_real, intermediate_U1_psi1_imag, 
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag,
        dU2_dtheta2_00_real, dU2_dtheta2_00_imag, dU2_dtheta2_01_real, dU2_dtheta2_01_imag, 
        dU2_dtheta2_10_real, dU2_dtheta2_10_imag, dU2_dtheta2_11_real, dU2_dtheta2_11_imag
    )

    # grad_theta1を求める
    # input: |psi>, grad output: <grad_output| U4^dagger U3^dagger U2^dagger
    dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, \
    dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag  = _load_unitary_matrix(dU1_dtheta1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)

    # --- 逆伝播ステップ1: U1を通過 ---
    final_grad_output0_real, final_grad_output0_imag, final_grad_output1_real, final_grad_output1_imag, grad_theta1_real = _backward_step(
        intermediate_U2U3U4_grad_output0_real, intermediate_U2U3U4_grad_output0_imag, intermediate_U2U3U4_grad_output1_real, intermediate_U2U3U4_grad_output1_imag,
        init_psi0_real, init_psi0_imag, init_psi1_real, init_psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag, 
        dU1_dtheta1_00_real, dU1_dtheta1_00_imag, dU1_dtheta1_01_real, dU1_dtheta1_01_imag, 
        dU1_dtheta1_10_real, dU1_dtheta1_10_imag, dU1_dtheta1_11_real, dU1_dtheta1_11_imag
    )

    block_grad_theta1 = tl.sum(grad_theta1_real, axis=0)
    block_grad_theta2 = tl.sum(grad_theta2_real, axis=0)
    block_grad_theta3 = tl.sum(grad_theta3_real, axis=0)
    block_grad_theta4 = tl.sum(grad_theta4_real, axis=0)
    tl.atomic_add(grad_params_theta1_ptr + batch_idx, block_grad_theta1, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta2_ptr + batch_idx, block_grad_theta2, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta3_ptr + batch_idx, block_grad_theta3, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta4_ptr + batch_idx, block_grad_theta4, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out0_ptr = grad_state_vec_ptr + 2 * idx0
    out1_ptr = grad_state_vec_ptr + 2 * idx1    
    tl.store(out0_ptr, final_grad_output0_real, mask=mask)
    tl.store(out0_ptr + 1, final_grad_output0_imag, mask=mask)
    tl.store(out1_ptr, final_grad_output1_real, mask=mask)
    tl.store(out1_ptr + 1, final_grad_output1_imag, mask=mask)

def get_four_consequence_gates_backward(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U1: torch.Tensor, U2: torch.Tensor, U3: torch.Tensor, U4: torch.Tensor, 
                                       dU1_dtheta1: torch.Tensor, dU2_dtheta2: torch.Tensor, dU3_dtheta3: torch.Tensor, dU4_dtheta4: torch.Tensor, 
                                       n_qubits: int, target_qubit: int):
    batch_size = state_vec.shape[0]
    is_batched_U1 = U1.ndim == 3
    is_batched_U2 = U2.ndim == 3
    is_batched_U3 = U3.ndim == 3
    is_batched_U4 = U4.ndim == 3
    stride_U1_batch = U1.stride(0) * 2 if is_batched_U1 else 0
    stride_U2_batch = U2.stride(0) * 2 if is_batched_U2 else 0
    stride_U3_batch = U3.stride(0) * 2 if is_batched_U3 else 0
    stride_U4_batch = U4.stride(0) * 2 if is_batched_U4 else 0

    output_grad_state_vec = torch.empty_like(grad_output)
    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    transforms_per_batch = 1<<(n_qubits-1)
    # num_transforms = batch_size * transforms_per_batch

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
        # ctype = torch.complex64
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U1_fp = U1.contiguous().view(dtype)
    U2_fp = U2.contiguous().view(dtype)
    U3_fp = U3.contiguous().view(dtype)
    U4_fp = U4.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU1_dtheta1_fp = dU1_dtheta1.contiguous().view(dtype)
    dU2_dtheta2_fp = dU2_dtheta2.contiguous().view(dtype)
    dU3_dtheta3_fp = dU3_dtheta3.contiguous().view(dtype)
    dU4_dtheta4_fp = dU4_dtheta4.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    grad_params_theta1 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta2 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta3 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta4 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta1_fp = grad_params_theta1.contiguous().view(dtype)
    grad_params_theta2_fp = grad_params_theta2.contiguous().view(dtype)
    grad_params_theta3_fp = grad_params_theta3.contiguous().view(dtype)
    grad_params_theta4_fp = grad_params_theta4.contiguous().view(dtype)
    
    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    triton_kernel = _four_consequence_gates_backward_kernel[grid]( # assuming the same target qubit
        state_vec_fp, 
        grad_output_fp, 
        output_grad_state_vec_fp, # output
        grad_params_theta1_fp, 
        grad_params_theta2_fp,
        grad_params_theta3_fp,
        grad_params_theta4_fp,
        U1_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U2_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U3_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U4_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        dU1_dtheta1_fp, 
        dU2_dtheta2_fp, 
        dU3_dtheta3_fp, 
        dU4_dtheta4_fp, 

        n_qubits=n_qubits,           # Total number of qubits
        target_qubit=target_qubit,       # The qubit to apply the gate to
        # batch_size,         # Batch size
        transforms_per_batch=transforms_per_batch, 
        stride_U1_batch=stride_U1_batch, 
        stride_U2_batch=stride_U2_batch, 
        stride_U3_batch=stride_U3_batch, 
        stride_U4_batch=stride_U4_batch, 
        IS_BATCHED_U1=is_batched_U1, 
        IS_BATCHED_U2=is_batched_U2, 
        IS_BATCHED_U3=is_batched_U3, 
        IS_BATCHED_U4=is_batched_U4, 
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    # with open('triton_PTX.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, grad_params_theta1, grad_params_theta2, grad_params_theta3, grad_params_theta4

@triton.jit
def _fused_2qubit_block_backward_kernel_old(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    grad_output_ptr, 
    grad_state_vec_ptr, # output
    grad_params_theta1t1_ptr, # output
    grad_params_theta2t1_ptr, # output
    grad_params_theta1t2_ptr, # output
    grad_params_theta2t2_ptr, # output
    U1t1_ptr,         # Pointer to the list of 2x2 unitary matrices on target i (complex64, viewed as float32)
    U2t1_ptr,         # Pointer to the list of 2x2 unitary matrices on target i (complex64, viewed as float32)
    U1t2_ptr,         # Pointer to the list of 2x2 unitary matrices on target j (complex64, viewed as float32)
    U2t2_ptr,         # Pointer to the list of 2x2 unitary matrices on target j (complex64, viewed as float32)
    dU1t1_dtheta1t1_ptr, 
    dU2t1_dtheta2t1_ptr, 
    dU1t2_dtheta1t2_ptr, 
    dU2t2_dtheta2t2_ptr, 
    # --- Tensor Metadata ---
    n_qubits: tl.constexpr,           # Total number of qubits
    smaller_target_qubit_t1: tl.constexpr,       # The qubit to apply the gate to
    larger_target_qubit_t2: tl.constexpr,       # The qubit to apply the gate to
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1t1_batch,     # Stride for the batch dimension of U1
    stride_U2t1_batch,     # Stride for the batch dimension of U2
    stride_U1t2_batch,     # Stride for the batch dimension of U1
    stride_U2t2_batch,     # Stride for the batch dimension of U2
    # --- Compile-time Constants ---
    IS_BATCHED_U1t1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2t1: tl.constexpr, # Flag to indicate if U2 is batched
    IS_BATCHED_U1t2: tl.constexpr, # Flag to indicate if U3 is batched
    IS_BATCHED_U2t2: tl.constexpr, # Flag to indicate if U4 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11
    init_psi00_real, init_psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    init_psi01_real, init_psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    init_psi10_real, init_psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    init_psi11_real, init_psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)
    
    grad_output_ptr00_ptr = grad_output_ptr + 2* idx00
    grad_output_ptr01_ptr = grad_output_ptr + 2* idx01
    grad_output_ptr10_ptr = grad_output_ptr + 2* idx10
    grad_output_ptr11_ptr = grad_output_ptr + 2* idx11
    grad_output00_real, grad_output00_imag = tl.load(grad_output_ptr00_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr00_ptr + 1, mask=mask, other=0.0)
    grad_output01_real, grad_output01_imag = tl.load(grad_output_ptr01_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr01_ptr + 1, mask=mask, other=0.0)
    grad_output10_real, grad_output10_imag = tl.load(grad_output_ptr10_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr10_ptr + 1, mask=mask, other=0.0)
    grad_output11_real, grad_output11_imag = tl.load(grad_output_ptr11_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr11_ptr + 1, mask=mask, other=0.0)

    # preparing intermediate states
    U1t1_00_real, U1t1_00_imag, U1t1_01_real, U1t1_01_imag, \
    U1t1_10_real, U1t1_10_imag, U1t1_11_real, U1t1_11_imag = _load_unitary_matrix(U1t1_ptr, batch_idx, stride_U1t1_batch, mask, IS_BATCHED_U1t1)
    # U1_t1 |psi>
    intermediate_U1_psi00_real, intermediate_U1_psi00_imag, \
    intermediate_U1_psi01_real, intermediate_U1_psi01_imag = _apply_1q_gate(
        init_psi00_real, init_psi00_imag, 
        init_psi01_real, init_psi01_imag,
        U1t1_00_real, U1t1_00_imag, U1t1_01_real, U1t1_01_imag, 
        U1t1_10_real, U1t1_10_imag, U1t1_11_real, U1t1_11_imag)

    intermediate_U1_psi10_real, intermediate_U1_psi10_imag, \
    intermediate_U1_psi11_real, intermediate_U1_psi11_imag = _apply_1q_gate(
        init_psi10_real, init_psi10_imag, 
        init_psi11_real, init_psi11_imag,
        U1t1_00_real, U1t1_00_imag, U1t1_01_real, U1t1_01_imag, 
        U1t1_10_real, U1t1_10_imag, U1t1_11_real, U1t1_11_imag)
    
    # load U2_t1 
    U2t1_00_real, U2t1_00_imag, U2t1_01_real, U2t1_01_imag, \
    U2t1_10_real, U2t1_10_imag, U2t1_11_real, U2t1_11_imag = _load_unitary_matrix(U2t1_ptr, batch_idx, stride_U2t1_batch, mask, IS_BATCHED_U2t1)
    # U2_t1 U1_t1 |psi>
    intermediate_U2U1_psi00_real, intermediate_U2U1_psi00_imag, \
    intermediate_U2U1_psi01_real, intermediate_U2U1_psi01_imag = _apply_1q_gate(
        intermediate_U1_psi00_real, intermediate_U1_psi00_imag, 
        intermediate_U1_psi01_real, intermediate_U1_psi01_imag,
        U2t1_00_real, U2t1_00_imag, U2t1_01_real, U2t1_01_imag, 
        U2t1_10_real, U2t1_10_imag, U2t1_11_real, U2t1_11_imag)

    intermediate_U2U1_psi10_real, intermediate_U2U1_psi10_imag, \
    intermediate_U2U1_psi11_real, intermediate_U2U1_psi11_imag = _apply_1q_gate(
        intermediate_U1_psi10_real, intermediate_U1_psi10_imag, 
        intermediate_U1_psi11_real, intermediate_U1_psi11_imag,
        U2t1_00_real, U2t1_00_imag, U2t1_01_real, U2t1_01_imag, 
        U2t1_10_real, U2t1_10_imag, U2t1_11_real, U2t1_11_imag)
    
    # load U1_t2
    U1t2_00_real, U1t2_00_imag, U1t2_01_real, U1t2_01_imag, \
    U1t2_10_real, U1t2_10_imag, U1t2_11_real, U1t2_11_imag = _load_unitary_matrix(U1t2_ptr, batch_idx, stride_U1t2_batch, mask, IS_BATCHED_U1t2)
    # (U1_t2) (U2_t1 U1_t1) |psi>
    intermediate_U1t2_U2U1t1_psi00_real, intermediate_U1t2_U2U1t1_psi00_imag, \
    intermediate_U1t2_U2U1t1_psi10_real, intermediate_U1t2_U2U1t1_psi10_imag = _apply_1q_gate(
        intermediate_U2U1_psi00_real, intermediate_U2U1_psi00_imag, 
        intermediate_U2U1_psi10_real, intermediate_U2U1_psi10_imag,
        U1t2_00_real, U1t2_00_imag, U1t2_01_real, U1t2_01_imag, 
        U1t2_10_real, U1t2_10_imag, U1t2_11_real, U1t2_11_imag)

    intermediate_U1t2_U2U1t1_psi01_real, intermediate_U1t2_U2U1t1_psi01_imag, \
    intermediate_U1t2_U2U1t1_psi11_real, intermediate_U1t2_U2U1t1_psi11_imag = _apply_1q_gate(
        intermediate_U2U1_psi01_real, intermediate_U2U1_psi01_imag, 
        intermediate_U2U1_psi11_real, intermediate_U2U1_psi11_imag,
        U1t2_00_real, U1t2_00_imag, U1t2_01_real, U1t2_01_imag, 
        U1t2_10_real, U1t2_10_imag, U1t2_11_real, U1t2_11_imag)
    
    # === calculate gradients ===#
    # input (U1_t2) (U2_t1 U1_t1) |psi>, output: grad_output
    dU2t2_dtheta2t2_00_real, dU2t2_dtheta2t2_00_imag, dU2t2_dtheta2t2_01_real, dU2t2_dtheta2t2_01_imag, \
    dU2t2_dtheta2t2_10_real, dU2t2_dtheta2t2_10_imag, dU2t2_dtheta2t2_11_real, dU2t2_dtheta2t2_11_imag  = _load_unitary_matrix(dU2t2_dtheta2t2_ptr, batch_idx, stride_U2t2_batch, mask, IS_BATCHED_U2t2)
    # to get  <grad_output| U_4^dagger
    U2t2_00_real, U2t2_00_imag, U2t2_01_real, U2t2_01_imag, \
    U2t2_10_real, U2t2_10_imag, U2t2_11_real, U2t2_11_imag = _load_unitary_matrix(U2t2_ptr, batch_idx, stride_U2t2_batch, mask, IS_BATCHED_U2t2)

    # --- 逆伝播ステップ3: U2t2を通過 ---
    intermediate_U2t2_grad_output00_real, intermediate_U2t2_grad_output00_imag, \
    intermediate_U2t2_grad_output10_real, intermediate_U2t2_grad_output10_imag, grad_theta2t2_real_0 = _backward_step(
        grad_output00_real, grad_output00_imag, 
        grad_output10_real, grad_output10_imag,
        intermediate_U1t2_U2U1t1_psi00_real, intermediate_U1t2_U2U1t1_psi00_imag, 
        intermediate_U1t2_U2U1t1_psi10_real, intermediate_U1t2_U2U1t1_psi10_imag, 
        U2t2_00_real, U2t2_00_imag, U2t2_01_real, U2t2_01_imag, 
        U2t2_10_real, U2t2_10_imag, U2t2_11_real, U2t2_11_imag, 
        dU2t2_dtheta2t2_00_real, dU2t2_dtheta2t2_00_imag, dU2t2_dtheta2t2_01_real, dU2t2_dtheta2t2_01_imag, 
        dU2t2_dtheta2t2_10_real, dU2t2_dtheta2t2_10_imag, dU2t2_dtheta2t2_11_real, dU2t2_dtheta2t2_11_imag
    )

    intermediate_U2t2_grad_output01_real, intermediate_U2t2_grad_output01_imag, \
    intermediate_U2t2_grad_output11_real, intermediate_U2t2_grad_output11_imag, grad_theta2t2_real_1 = _backward_step(
        grad_output01_real, grad_output01_imag, 
        grad_output11_real, grad_output11_imag,
        intermediate_U1t2_U2U1t1_psi01_real, intermediate_U1t2_U2U1t1_psi01_imag, 
        intermediate_U1t2_U2U1t1_psi11_real, intermediate_U1t2_U2U1t1_psi11_imag, 
        U2t2_00_real, U2t2_00_imag, U2t2_01_real, U2t2_01_imag, 
        U2t2_10_real, U2t2_10_imag, U2t2_11_real, U2t2_11_imag, 
        dU2t2_dtheta2t2_00_real, dU2t2_dtheta2t2_00_imag, dU2t2_dtheta2t2_01_real, dU2t2_dtheta2t2_01_imag, 
        dU2t2_dtheta2t2_10_real, dU2t2_dtheta2t2_10_imag, dU2t2_dtheta2t2_11_real, dU2t2_dtheta2t2_11_imag
    )
    grad_theta2t2_real = grad_theta2t2_real_0 + grad_theta2t2_real_1

    # input: U_2 U_1|psi>, output: <grad_output| U_4^dagger
    dU1t2_dtheta1t2_00_real, dU1t2_dtheta1t2_00_imag, dU1t2_dtheta1t2_01_real, dU1t2_dtheta1t2_01_imag, \
    dU1t2_dtheta1t2_10_real, dU1t2_dtheta1t2_10_imag, dU1t2_dtheta1t2_11_real, dU1t2_dtheta1t2_11_imag  = _load_unitary_matrix(dU1t2_dtheta1t2_ptr, batch_idx, stride_U1t2_batch, mask, IS_BATCHED_U1t2)
    U1t2_00_real, U1t2_00_imag, U1t2_01_real, U1t2_01_imag, \
    U1t2_10_real, U1t2_10_imag, U1t2_11_real, U1t2_11_imag = _load_unitary_matrix(U1t2_ptr, batch_idx, stride_U1t2_batch, mask, IS_BATCHED_U1t2)

    # --- 逆伝播ステップU1t2: U1t2を通過 ---
    intermediate_U1U2t2_grad_output00_real, intermediate_U1U2t2_grad_output00_imag, \
    intermediate_U1U2t2_grad_output10_real, intermediate_U1U2t2_grad_output10_imag, grad_theta1t2_real_0 = _backward_step(
        intermediate_U2t2_grad_output00_real, intermediate_U2t2_grad_output00_imag, 
        intermediate_U2t2_grad_output10_real, intermediate_U2t2_grad_output10_imag, 
        intermediate_U2U1_psi00_real, intermediate_U2U1_psi00_imag, 
        intermediate_U2U1_psi10_real, intermediate_U2U1_psi10_imag, 
        U1t2_00_real, U1t2_00_imag, U1t2_01_real, U1t2_01_imag, 
        U1t2_10_real, U1t2_10_imag, U1t2_11_real, U1t2_11_imag, 
        dU1t2_dtheta1t2_00_real, dU1t2_dtheta1t2_00_imag, dU1t2_dtheta1t2_01_real, dU1t2_dtheta1t2_01_imag, 
        dU1t2_dtheta1t2_10_real, dU1t2_dtheta1t2_10_imag, dU1t2_dtheta1t2_11_real, dU1t2_dtheta1t2_11_imag
    )

    intermediate_U1U2t2_grad_output01_real, intermediate_U1U2t2_grad_output01_imag, \
    intermediate_U1U2t2_grad_output11_real, intermediate_U1U2t2_grad_output11_imag, grad_theta1t2_real_1 = _backward_step(
        intermediate_U2t2_grad_output01_real, intermediate_U2t2_grad_output01_imag, 
        intermediate_U2t2_grad_output11_real, intermediate_U2t2_grad_output11_imag, 
        intermediate_U2U1_psi01_real, intermediate_U2U1_psi01_imag, 
        intermediate_U2U1_psi11_real, intermediate_U2U1_psi11_imag, 
        U1t2_00_real, U1t2_00_imag, U1t2_01_real, U1t2_01_imag, 
        U1t2_10_real, U1t2_10_imag, U1t2_11_real, U1t2_11_imag, 
        dU1t2_dtheta1t2_00_real, dU1t2_dtheta1t2_00_imag, dU1t2_dtheta1t2_01_real, dU1t2_dtheta1t2_01_imag, 
        dU1t2_dtheta1t2_10_real, dU1t2_dtheta1t2_10_imag, dU1t2_dtheta1t2_11_real, dU1t2_dtheta1t2_11_imag
    )
    grad_theta1t2_real = grad_theta1t2_real_0 + grad_theta1t2_real_1

    # input: U_1|psi>, grad output: <grad_output| U2t2^dagger U1t2^dagger
    dU2t1_dtheta2t1_00_real, dU2t1_dtheta2t1_00_imag, dU2t1_dtheta2t1_01_real, dU2t1_dtheta2t1_01_imag, \
    dU2t1_dtheta2t1_10_real, dU2t1_dtheta2t1_10_imag, dU2t1_dtheta2t1_11_real, dU2t1_dtheta2t1_11_imag  = _load_unitary_matrix(dU2t1_dtheta2t1_ptr, batch_idx, stride_U2t1_batch, mask, IS_BATCHED_U2t1)

    # --- 逆伝播ステップ2t1: U2t1を通過 ---
    intermediate_U2t1_U1U2t2_grad_output00_real, intermediate_U2t1_U1U2t2_grad_output00_imag, \
    intermediate_U2t1_U1U2t2_grad_output01_real, intermediate_U2t1_U1U2t2_grad_output01_imag, grad_theta2t1_real_0 = _backward_step(
        intermediate_U1U2t2_grad_output00_real, intermediate_U1U2t2_grad_output00_imag, 
        intermediate_U1U2t2_grad_output01_real, intermediate_U1U2t2_grad_output01_imag, 
        intermediate_U1_psi00_real, intermediate_U1_psi00_imag, 
        intermediate_U1_psi01_real, intermediate_U1_psi01_imag, 
        U2t1_00_real, U2t1_00_imag, U2t1_01_real, U2t1_01_imag, 
        U2t1_10_real, U2t1_10_imag, U2t1_11_real, U2t1_11_imag,
        dU2t1_dtheta2t1_00_real, dU2t1_dtheta2t1_00_imag, dU2t1_dtheta2t1_01_real, dU2t1_dtheta2t1_01_imag, 
        dU2t1_dtheta2t1_10_real, dU2t1_dtheta2t1_10_imag, dU2t1_dtheta2t1_11_real, dU2t1_dtheta2t1_11_imag
    )

    intermediate_U2t1_U1U2t2_grad_output10_real, intermediate_U2t1_U1U2t2_grad_output10_imag, \
    intermediate_U2t1_U1U2t2_grad_output11_real, intermediate_U2t1_U1U2t2_grad_output11_imag, grad_theta2t1_real_1 = _backward_step(
        intermediate_U1U2t2_grad_output10_real, intermediate_U1U2t2_grad_output10_imag, 
        intermediate_U1U2t2_grad_output11_real, intermediate_U1U2t2_grad_output11_imag, 
        intermediate_U1_psi10_real, intermediate_U1_psi10_imag, 
        intermediate_U1_psi11_real, intermediate_U1_psi11_imag, 
        U2t1_00_real, U2t1_00_imag, U2t1_01_real, U2t1_01_imag, 
        U2t1_10_real, U2t1_10_imag, U2t1_11_real, U2t1_11_imag,
        dU2t1_dtheta2t1_00_real, dU2t1_dtheta2t1_00_imag, dU2t1_dtheta2t1_01_real, dU2t1_dtheta2t1_01_imag, 
        dU2t1_dtheta2t1_10_real, dU2t1_dtheta2t1_10_imag, dU2t1_dtheta2t1_11_real, dU2t1_dtheta2t1_11_imag
    )
    grad_theta2t1_real = grad_theta2t1_real_0 + grad_theta2t1_real_1

    # grad_theta1を求める
    # input: |psi>, grad output: <grad_output| U4^dagger U3^dagger U2^dagger
    dU1t1_dtheta1t1_00_real, dU1t1_dtheta1t1_00_imag, dU1t1_dtheta1t1_01_real, dU1t1_dtheta1t1_01_imag, \
    dU1t1_dtheta1t1_10_real, dU1t1_dtheta1t1_10_imag, dU1t1_dtheta1t1_11_real, dU1t1_dtheta1t1_11_imag  = _load_unitary_matrix(dU1t1_dtheta1t1_ptr, batch_idx, stride_U1t1_batch, mask, IS_BATCHED_U1t1)

    # --- 逆伝播ステップ1: U1を通過 ---
    final_grad_output00_real, final_grad_output00_imag, \
    final_grad_output01_real, final_grad_output01_imag, grad_theta1t1_real_0 = _backward_step(
        intermediate_U2t1_U1U2t2_grad_output00_real, intermediate_U2t1_U1U2t2_grad_output00_imag, \
        intermediate_U2t1_U1U2t2_grad_output01_real, intermediate_U2t1_U1U2t2_grad_output01_imag,
        init_psi00_real, init_psi00_imag, 
        init_psi01_real, init_psi01_imag,
        U1t1_00_real, U1t1_00_imag, U1t1_01_real, U1t1_01_imag, 
        U1t1_10_real, U1t1_10_imag, U1t1_11_real, U1t1_11_imag, 
        dU1t1_dtheta1t1_00_real, dU1t1_dtheta1t1_00_imag, dU1t1_dtheta1t1_01_real, dU1t1_dtheta1t1_01_imag, 
        dU1t1_dtheta1t1_10_real, dU1t1_dtheta1t1_10_imag, dU1t1_dtheta1t1_11_real, dU1t1_dtheta1t1_11_imag
    )

    final_grad_output10_real, final_grad_output10_imag, \
    final_grad_output11_real, final_grad_output11_imag, grad_theta1t1_real_1 = _backward_step(
        intermediate_U2t1_U1U2t2_grad_output10_real, intermediate_U2t1_U1U2t2_grad_output10_imag, \
        intermediate_U2t1_U1U2t2_grad_output11_real, intermediate_U2t1_U1U2t2_grad_output11_imag,
        init_psi10_real, init_psi10_imag, 
        init_psi11_real, init_psi11_imag,
        U1t1_00_real, U1t1_00_imag, U1t1_01_real, U1t1_01_imag, 
        U1t1_10_real, U1t1_10_imag, U1t1_11_real, U1t1_11_imag, 
        dU1t1_dtheta1t1_00_real, dU1t1_dtheta1t1_00_imag, dU1t1_dtheta1t1_01_real, dU1t1_dtheta1t1_01_imag, 
        dU1t1_dtheta1t1_10_real, dU1t1_dtheta1t1_10_imag, dU1t1_dtheta1t1_11_real, dU1t1_dtheta1t1_11_imag
    )
    grad_theta1t1_real = grad_theta1t1_real_0 + grad_theta1t1_real_1

    block_grad_theta1t1 = tl.sum(grad_theta1t1_real, axis=0)
    block_grad_theta2t1 = tl.sum(grad_theta2t1_real, axis=0)
    block_grad_theta1t2 = tl.sum(grad_theta1t2_real, axis=0)
    block_grad_theta2t2 = tl.sum(grad_theta2t2_real, axis=0)
    tl.atomic_add(grad_params_theta1t1_ptr + batch_idx, block_grad_theta1t1, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta2t1_ptr + batch_idx, block_grad_theta2t1, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta1t2_ptr + batch_idx, block_grad_theta1t2, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    tl.atomic_add(grad_params_theta2t2_ptr + batch_idx, block_grad_theta2t2, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    out00_ptr = grad_state_vec_ptr + 2 * idx00
    out01_ptr = grad_state_vec_ptr + 2 * idx01
    out10_ptr = grad_state_vec_ptr + 2 * idx10
    out11_ptr = grad_state_vec_ptr + 2 * idx11
    tl.store(out00_ptr,     final_grad_output00_real, mask=mask)
    tl.store(out00_ptr + 1, final_grad_output00_imag, mask=mask)
    tl.store(out01_ptr,     final_grad_output01_real, mask=mask)
    tl.store(out01_ptr + 1, final_grad_output01_imag, mask=mask)
    tl.store(out10_ptr,     final_grad_output10_real, mask=mask)
    tl.store(out10_ptr + 1, final_grad_output10_imag, mask=mask)
    tl.store(out11_ptr,     final_grad_output11_real, mask=mask)
    tl.store(out11_ptr + 1, final_grad_output11_imag, mask=mask)

# old
def get_fused_2qubit_block_backward_kernel_backward(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U1t1: torch.Tensor, U2t1: torch.Tensor, U1t2: torch.Tensor, U2t2: torch.Tensor, 
                                       dU1t1_dtheta1t1: torch.Tensor, dU2t1_dtheta2t1: torch.Tensor, dU1t2_dtheta1t2: torch.Tensor, dU2t2_dtheta2t2: torch.Tensor, 
                                       n_qubits: int, smaller_target_qubit_t1: int, larger_target_qubit_t2: int):
    batch_size = state_vec.shape[0]
    is_batched_U1t1 = U1t1.ndim == 3
    is_batched_U2t1 = U2t1.ndim == 3
    is_batched_U1t2 = U1t2.ndim == 3
    is_batched_U2t2 = U2t2.ndim == 3
    stride_U1t1_batch = U1t1.stride(0) * 2 if is_batched_U1t1 else 0
    stride_U2t1_batch = U2t1.stride(0) * 2 if is_batched_U2t1 else 0
    stride_U1t2_batch = U1t2.stride(0) * 2 if is_batched_U1t2 else 0
    stride_U2t2_batch = U2t2.stride(0) * 2 if is_batched_U2t2 else 0

    output_grad_state_vec = torch.empty_like(grad_output)
    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    transforms_per_batch = 1<<(n_qubits-2)
    # num_transforms = batch_size * transforms_per_batch

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
        # ctype = torch.complex64
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
        # ctype = torch.complex128

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U1t1_fp = U1t1.contiguous().view(dtype)
    U2t1_fp = U2t1.contiguous().view(dtype)
    U1t2_fp = U1t2.contiguous().view(dtype)
    U2t2_fp = U2t2.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU1t1_dtheta1t1_fp = dU1t1_dtheta1t1.contiguous().view(dtype)
    dU2t1_dtheta2t1_fp = dU2t1_dtheta2t1.contiguous().view(dtype)
    dU1t2_dtheta1t2_fp = dU1t2_dtheta1t2.contiguous().view(dtype)
    dU2t2_dtheta2t2_fp = dU2t2_dtheta2t2.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    grad_params_theta1t1 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta2t1 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta1t2 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta2t2 = torch.zeros( (batch_size, ), device=state_vec.device, dtype=dtype)
    grad_params_theta1t1_fp = grad_params_theta1t1.contiguous().view(dtype)
    grad_params_theta2t1_fp = grad_params_theta2t1.contiguous().view(dtype)
    grad_params_theta1t2_fp = grad_params_theta1t2.contiguous().view(dtype)
    grad_params_theta2t2_fp = grad_params_theta2t2.contiguous().view(dtype)
    
    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    triton_kernel = _fused_2qubit_block_backward_kernel_old[grid]( # assuming the same target qubit
        state_vec_fp, 
        grad_output_fp, 
        output_grad_state_vec_fp, # output
        grad_params_theta1t1_fp, 
        grad_params_theta2t1_fp,
        grad_params_theta1t2_fp,
        grad_params_theta2t2_fp,
        U1t1_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U2t1_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U1t2_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        U2t2_fp,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
        dU1t1_dtheta1t1_fp, 
        dU2t1_dtheta2t1_fp, 
        dU1t2_dtheta1t2_fp, 
        dU2t2_dtheta2t2_fp, 

        n_qubits=n_qubits,           # Total number of qubits
        smaller_target_qubit_t1=smaller_target_qubit_t1,       # The qubit to apply the gate to
        larger_target_qubit_t2=larger_target_qubit_t2,       # The qubit to apply the gate to
        # batch_size,         # Batch size
        transforms_per_batch=transforms_per_batch, 
        stride_U1t1_batch=stride_U1t1_batch, 
        stride_U2t1_batch=stride_U2t1_batch, 
        stride_U1t2_batch=stride_U1t2_batch, 
        stride_U2t2_batch=stride_U2t2_batch, 
        IS_BATCHED_U1t1=is_batched_U1t1, 
        IS_BATCHED_U2t1=is_batched_U2t1, 
        IS_BATCHED_U1t2=is_batched_U1t2, 
        IS_BATCHED_U2t2=is_batched_U2t2, 
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    # with open('triton_PTX_old.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, grad_params_theta1t1, grad_params_theta2t1, grad_params_theta1t2, grad_params_theta2t2

@triton.jit
def _fused_2qubit_block_backward_kernel(
    # assuming the same two target qubits
    # --- Pointers to Tensors ---
    state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_t1_ptr, # output
    grad_params_theta_t2_ptr, # output
    U_t1_ptrs, 
    U_t2_ptrs, 
    dU_t1_dtheta_ptrs, 
    dU_t2_dtheta_ptrs, 
    smaller_target_qubit_t1, 
    larger_target_qubit_t2, 
    stride_U_n_t1,
    stride_U_b_t1,
    stride_U_n_t2,
    stride_U_b_t2,
    stride_grad_params_t1, 
    stride_grad_params_t2, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    IS_BATCHED_FLAGS_t1: tl.constexpr, # Flag to indicate if U is batched
    IS_BATCHED_FLAGS_t2: tl.constexpr, # Flag to indicate if U is batched
    N_GATES_t1: tl.constexpr, 
    N_GATES_t2: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11
    psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)
    
    grad_output_ptr00_ptr = grad_output_ptr + 2* idx00
    grad_output_ptr01_ptr = grad_output_ptr + 2* idx01
    grad_output_ptr10_ptr = grad_output_ptr + 2* idx10
    grad_output_ptr11_ptr = grad_output_ptr + 2* idx11
    grad_output00_real, grad_output00_imag = tl.load(grad_output_ptr00_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr00_ptr + 1, mask=mask, other=0.0)
    grad_output01_real, grad_output01_imag = tl.load(grad_output_ptr01_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr01_ptr + 1, mask=mask, other=0.0)
    grad_output10_real, grad_output10_imag = tl.load(grad_output_ptr10_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr10_ptr + 1, mask=mask, other=0.0)
    grad_output11_real, grad_output11_imag = tl.load(grad_output_ptr11_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr11_ptr + 1, mask=mask, other=0.0)

    # preparing intermediate states
    intermediate_state_list = (psi00_real, psi00_imag, psi01_real, psi01_imag,
                               psi10_real, psi10_imag, psi11_real, psi11_imag)
    for i in tl.static_range(N_GATES_t1):
        current_U_ptr = U_t1_ptrs + i * stride_U_n_t1
        is_batched = ((IS_BATCHED_FLAGS_t1 >> i) & 1) == 1
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b_t1, mask, is_batched)
        psi00_real, psi00_imag, psi01_real, psi01_imag = _apply_1q_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate(
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        intermediate_state_list += (psi00_real, psi00_imag, psi01_real, psi01_imag)
        intermediate_state_list += (psi10_real, psi10_imag, psi11_real, psi11_imag)

    for i in tl.static_range(N_GATES_t2-1):
        current_U_ptr = U_t2_ptrs + i * stride_U_n_t2
        is_batched = ((IS_BATCHED_FLAGS_t2 >> i) & 1) == 1
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b_t2, mask, is_batched)
        psi00_real, psi00_imag, psi10_real, psi10_imag = _apply_1q_gate(
            psi00_real, psi00_imag, psi10_real, psi10_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        psi01_real, psi01_imag, psi11_real, psi11_imag = _apply_1q_gate(
            psi01_real, psi01_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        intermediate_state_list += (psi00_real, psi00_imag, psi01_real, psi01_imag)
        intermediate_state_list += (psi10_real, psi10_imag, psi11_real, psi11_imag)
    
    # calculating gradients
    for gate_idx in tl.static_range(N_GATES_t2-1,-1,-1):
        current_dU_dtheta_ptr = dU_t2_dtheta_ptrs + gate_idx * stride_U_n_t2
        is_batched = ((IS_BATCHED_FLAGS_t2 >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b_t2, mask, is_batched)
        # reload  U
        current_U_ptr = U_t2_ptrs + gate_idx * stride_U_n_t2
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b_t2, mask, is_batched)

        intermediate_psi00_real = intermediate_state_list[8*(gate_idx+N_GATES_t1)+0]
        intermediate_psi00_imag = intermediate_state_list[8*(gate_idx+N_GATES_t1)+1]
        intermediate_psi01_real = intermediate_state_list[8*(gate_idx+N_GATES_t1)+2]
        intermediate_psi01_imag = intermediate_state_list[8*(gate_idx+N_GATES_t1)+3]
        intermediate_psi10_real = intermediate_state_list[8*(gate_idx+N_GATES_t1)+4]
        intermediate_psi10_imag = intermediate_state_list[8*(gate_idx+N_GATES_t1)+5]
        intermediate_psi11_real = intermediate_state_list[8*(gate_idx+N_GATES_t1)+6]
        intermediate_psi11_imag = intermediate_state_list[8*(gate_idx+N_GATES_t1)+7]

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output00_real, grad_output00_imag, grad_output10_real, grad_output10_imag, grad_theta_real_0 = \
        _backward_step(
            grad_output00_real, grad_output00_imag, grad_output10_real, grad_output10_imag,
            intermediate_psi00_real, intermediate_psi00_imag, intermediate_psi10_real, intermediate_psi10_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_output01_real, grad_output01_imag, grad_output11_real, grad_output11_imag, grad_theta_real_1 = \
        _backward_step(
            grad_output01_real, grad_output01_imag, grad_output11_real, grad_output11_imag,
            intermediate_psi01_real, intermediate_psi01_imag, intermediate_psi11_real, intermediate_psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_0 + grad_theta_real_1

        current_grad_params_theta_ptr = grad_params_theta_t2_ptr + gate_idx * stride_grad_params_t2
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    for gate_idx in tl.static_range(N_GATES_t1-1,-1,-1):
        current_dU_dtheta_ptr = dU_t1_dtheta_ptrs + gate_idx * stride_U_n_t1
        is_batched = ((IS_BATCHED_FLAGS_t1 >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b_t1, mask, is_batched)
        # reload  U
        current_U_ptr = U_t1_ptrs + gate_idx * stride_U_n_t1
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b_t1, mask, is_batched)

        intermediate_psi00_real = intermediate_state_list[8*gate_idx+0]
        intermediate_psi00_imag = intermediate_state_list[8*gate_idx+1]
        intermediate_psi01_real = intermediate_state_list[8*gate_idx+2]
        intermediate_psi01_imag = intermediate_state_list[8*gate_idx+3]
        intermediate_psi10_real = intermediate_state_list[8*gate_idx+4]
        intermediate_psi10_imag = intermediate_state_list[8*gate_idx+5]
        intermediate_psi11_real = intermediate_state_list[8*gate_idx+6]
        intermediate_psi11_imag = intermediate_state_list[8*gate_idx+7]

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output00_real, grad_output00_imag, grad_output01_real, grad_output01_imag, grad_theta_real_0 = \
        _backward_step(
            grad_output00_real, grad_output00_imag, grad_output01_real, grad_output01_imag,
            intermediate_psi00_real, intermediate_psi00_imag, intermediate_psi01_real, intermediate_psi01_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_output10_real, grad_output10_imag, grad_output11_real, grad_output11_imag, grad_theta_real_1 = \
        _backward_step(
            grad_output10_real, grad_output10_imag, grad_output11_real, grad_output11_imag,
            intermediate_psi10_real, intermediate_psi10_imag, intermediate_psi11_real, intermediate_psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_0 + grad_theta_real_1

        current_grad_params_theta_ptr = grad_params_theta_t1_ptr + gate_idx * stride_grad_params_t1
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    
    out00_ptr = grad_state_vec_ptr + 2 * idx00
    out01_ptr = grad_state_vec_ptr + 2 * idx01
    out10_ptr = grad_state_vec_ptr + 2 * idx10
    out11_ptr = grad_state_vec_ptr + 2 * idx11
    tl.store(out00_ptr,     grad_output00_real, mask=mask)
    tl.store(out00_ptr + 1, grad_output00_imag, mask=mask)
    tl.store(out01_ptr,     grad_output01_real, mask=mask)
    tl.store(out01_ptr + 1, grad_output01_imag, mask=mask)
    tl.store(out10_ptr,     grad_output10_real, mask=mask)
    tl.store(out10_ptr + 1, grad_output10_imag, mask=mask)
    tl.store(out11_ptr,     grad_output11_real, mask=mask)
    tl.store(out11_ptr + 1, grad_output11_imag, mask=mask)

def get_fused_2qubit_block_backward_triton(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U_t1_list: list[torch.Tensor], U_t2_list: list[torch.Tensor], 
                                       dU_dtheta_t1_list: list[torch.Tensor], dU_dtheta_t2_list: list[torch.Tensor], 
                                       n_qubits: int, smaller_target_qubit_t1: int, larger_target_qubit_t2: int):
    n_gates_t1 = len(U_t1_list)
    n_gates_t2 = len(U_t2_list)
    batch_size = state_vec.shape[0]

    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-2)

    processed_U_t1_list = [U if U.ndim == 3 else U.unsqueeze(0) for U in U_t1_list]
    U_t1 = torch.stack(processed_U_t1_list, dim=0).contiguous() # (n_gates,b or 1,2,2)
    processed_U_t2_list = [U if U.ndim == 3 else U.unsqueeze(0) for U in U_t2_list]
    U_t2 = torch.stack(processed_U_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    processed_dU_dtheta_t1_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t1_list]
    dU_dtheta_t1 = torch.stack(processed_dU_dtheta_t1_list, dim=0).contiguous() # (n_gates,b or 1,2,2)
    processed_dU_dtheta_t2_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t2_list]
    dU_dtheta_t2 = torch.stack(processed_dU_dtheta_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U_t1_fp = U_t1.contiguous().view(dtype)
    U_t2_fp = U_t2.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU_dtheta_t1_fp = dU_dtheta_t1.contiguous().view(dtype)
    dU_dtheta_t2_fp = dU_dtheta_t2.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    output_grad_params_theta_t1 = torch.zeros( (n_gates_t1, batch_size, ), device=state_vec.device, dtype=dtype)
    output_grad_params_theta_t2 = torch.zeros( (n_gates_t2, batch_size, ), device=state_vec.device, dtype=dtype)
    output_grad_params_theta_t1_fp = output_grad_params_theta_t1.contiguous().view(dtype)
    output_grad_params_theta_t2_fp = output_grad_params_theta_t2.contiguous().view(dtype)

    stride_U_n_t1 = U_t1.stride(0) * 2
    stride_U_b_t1 = U_t1.stride(1) * 2
    stride_U_n_t2 = U_t2.stride(0) * 2
    stride_U_b_t2 = U_t2.stride(1) * 2
    stride_grad_params_t1 = output_grad_params_theta_t1.stride(0)
    stride_grad_params_t2 = output_grad_params_theta_t2.stride(0)

    is_batched_flag_t1 = 0
    for i, U in enumerate(U_t1_list):
        if U.ndim == 3:
            is_batched_flag_t1 |= (1<<i)

    is_batched_flag_t2 = 0
    for i, U in enumerate(U_t2_list):
        if U.ndim == 3:
            is_batched_flag_t2 |= (1<<i)

    # Configure and launch the Triton kernel
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    triton_kernel = _fused_2qubit_block_backward_kernel[grid]( # assuming the same target qubit
        state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_t1_fp, 
        output_grad_params_theta_t2_fp,
        U_t1_fp, 
        U_t2_fp, 
        dU_dtheta_t1_fp, 
        dU_dtheta_t2_fp, 
        smaller_target_qubit_t1, 
        larger_target_qubit_t2, 
        stride_U_n_t1,
        stride_U_b_t1,
        stride_U_n_t2,
        stride_U_b_t2,
        stride_grad_params_t1, 
        stride_grad_params_t2, 
        # constants
        n_qubits=n_qubits,           # Total number of qubits
        transforms_per_batch=transforms_per_batch, 
        IS_BATCHED_FLAGS_t1=is_batched_flag_t1, 
        IS_BATCHED_FLAGS_t2=is_batched_flag_t2, 
        N_GATES_t1=n_gates_t1,
        N_GATES_t2=n_gates_t2, 
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    # with open('triton_PTX_new.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, output_grad_params_theta_t1, output_grad_params_theta_t2

@triton.jit
def _fused_2qubit_block_backward_kernel_v2(
    ### list を一本化 ###
    # assuming the same two target qubits
    # --- Pointers to Tensors ---
    state_vec_ptr, # input
    grad_output_ptr, # input
    grad_state_vec_ptr, # output
    grad_params_theta_ptr, # output
    U_ptrs, 
    dU_dtheta_ptrs, 
    smaller_target_qubit_t1, 
    larger_target_qubit_t2, 
    stride_U_n,
    stride_U_b,
    stride_grad_params, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    IS_BATCHED_FLAGS: tl.constexpr, # Flag to indicate if U is batched
    N_GATES_t1: tl.constexpr, 
    N_GATES_t2: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
):
    batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int32)
    pid = tl.program_id(axis=1)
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

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11
    psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)
    
    grad_output_ptr00_ptr = grad_output_ptr + 2* idx00
    grad_output_ptr01_ptr = grad_output_ptr + 2* idx01
    grad_output_ptr10_ptr = grad_output_ptr + 2* idx10
    grad_output_ptr11_ptr = grad_output_ptr + 2* idx11
    grad_output00_real, grad_output00_imag = tl.load(grad_output_ptr00_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr00_ptr + 1, mask=mask, other=0.0)
    grad_output01_real, grad_output01_imag = tl.load(grad_output_ptr01_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr01_ptr + 1, mask=mask, other=0.0)
    grad_output10_real, grad_output10_imag = tl.load(grad_output_ptr10_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr10_ptr + 1, mask=mask, other=0.0)
    grad_output11_real, grad_output11_imag = tl.load(grad_output_ptr11_ptr, mask=mask, other=0.0), tl.load(grad_output_ptr11_ptr + 1, mask=mask, other=0.0)

    # preparing intermediate states
    intermediate_state_list = (psi00_real, psi00_imag, psi01_real, psi01_imag,
                               psi10_real, psi10_imag, psi11_real, psi11_imag)
    for i in tl.static_range(N_GATES_t1):
        current_U_ptr = U_ptrs + i * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        psi00_real, psi00_imag, psi01_real, psi01_imag = _apply_1q_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        intermediate_state_list += (psi00_real, psi00_imag, psi01_real, psi01_imag)

        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_1q_gate(
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        intermediate_state_list += (psi10_real, psi10_imag, psi11_real, psi11_imag)

    for i in tl.static_range(N_GATES_t2-1):
        gate_idx = i+N_GATES_t1
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        psi00_real, psi00_imag, psi10_real, psi10_imag = _apply_1q_gate(
            psi00_real, psi00_imag, psi10_real, psi10_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        psi01_real, psi01_imag, psi11_real, psi11_imag = _apply_1q_gate(
            psi01_real, psi01_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
        intermediate_state_list += (psi00_real, psi00_imag, psi01_real, psi01_imag,
                                    psi10_real, psi10_imag, psi11_real, psi11_imag)
    
    # calculating gradients
    for gate_idx in tl.static_range(N_GATES_t1+N_GATES_t2-1,N_GATES_t1-1,-1):
        # gate_idx = idx + N_GATES_t1
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)

        psi00_real = intermediate_state_list[8*gate_idx+0]
        psi00_imag = intermediate_state_list[8*gate_idx+1]
        psi01_real = intermediate_state_list[8*gate_idx+2]
        psi01_imag = intermediate_state_list[8*gate_idx+3]
        psi10_real = intermediate_state_list[8*gate_idx+4]
        psi10_imag = intermediate_state_list[8*gate_idx+5]
        psi11_real = intermediate_state_list[8*gate_idx+6]
        psi11_imag = intermediate_state_list[8*gate_idx+7]

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output00_real, grad_output00_imag, grad_output10_real, grad_output10_imag, grad_theta_real_0 = \
        _backward_step(
            grad_output00_real, grad_output00_imag, grad_output10_real, grad_output10_imag,
            psi00_real, psi00_imag, psi10_real, psi10_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_output01_real, grad_output01_imag, grad_output11_real, grad_output11_imag, grad_theta_real_1 = \
        _backward_step(
            grad_output01_real, grad_output01_imag, grad_output11_real, grad_output11_imag,
            psi01_real, psi01_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_0 + grad_theta_real_1

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))

    for gate_idx in tl.static_range(N_GATES_t1-1,-1,-1):
        current_dU_dtheta_ptr = dU_dtheta_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1
        # load dU/dtheta
        dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, \
        dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag  = \
            _load_unitary_matrix(current_dU_dtheta_ptr, batch_idx, stride_U_b, mask, is_batched)
        # reload  U
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)

        psi00_real = intermediate_state_list[8*gate_idx+0]
        psi00_imag = intermediate_state_list[8*gate_idx+1]
        psi01_real = intermediate_state_list[8*gate_idx+2]
        psi01_imag = intermediate_state_list[8*gate_idx+3]
        psi10_real = intermediate_state_list[8*gate_idx+4]
        psi10_imag = intermediate_state_list[8*gate_idx+5]
        psi11_real = intermediate_state_list[8*gate_idx+6]
        psi11_imag = intermediate_state_list[8*gate_idx+7]

        # calculate <grad_out| dU_dtheta |psi>
        # return |grad_in>=U^dagger |grad_out>, dL_dtheta
        grad_output00_real, grad_output00_imag, grad_output01_real, grad_output01_imag, grad_theta_real_0 = \
        _backward_step(
            grad_output00_real, grad_output00_imag, grad_output01_real, grad_output01_imag,
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_output10_real, grad_output10_imag, grad_output11_real, grad_output11_imag, grad_theta_real_1 = \
        _backward_step(
            grad_output10_real, grad_output10_imag, grad_output11_real, grad_output11_imag,
            psi10_real, psi10_imag, psi11_real, psi11_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag,
            dU_dtheta_00_real, dU_dtheta_00_imag, dU_dtheta_01_real, dU_dtheta_01_imag, 
            dU_dtheta_10_real, dU_dtheta_10_imag, dU_dtheta_11_real, dU_dtheta_11_imag
        )
        grad_theta_real = grad_theta_real_0 + grad_theta_real_1

        current_grad_params_theta_ptr = grad_params_theta_ptr + gate_idx * stride_grad_params
        block_grad_theta = tl.sum(grad_theta_real, axis=0)
        tl.atomic_add(current_grad_params_theta_ptr + batch_idx, block_grad_theta, mask=(tl.arange(0, BLOCK_SIZE) == 0))
    
    out00_ptr = grad_state_vec_ptr + 2 * idx00
    out01_ptr = grad_state_vec_ptr + 2 * idx01
    out10_ptr = grad_state_vec_ptr + 2 * idx10
    out11_ptr = grad_state_vec_ptr + 2 * idx11
    tl.store(out00_ptr,     grad_output00_real, mask=mask)
    tl.store(out00_ptr + 1, grad_output00_imag, mask=mask)
    tl.store(out01_ptr,     grad_output01_real, mask=mask)
    tl.store(out01_ptr + 1, grad_output01_imag, mask=mask)
    tl.store(out10_ptr,     grad_output10_real, mask=mask)
    tl.store(out10_ptr + 1, grad_output10_imag, mask=mask)
    tl.store(out11_ptr,     grad_output11_real, mask=mask)
    tl.store(out11_ptr + 1, grad_output11_imag, mask=mask)

def get_fused_2qubit_block_backward_triton_v2(state_vec: torch.Tensor, grad_output: torch.Tensor,
                                       U_t1_list: list[torch.Tensor], U_t2_list: list[torch.Tensor], 
                                       dU_dtheta_t1_list: list[torch.Tensor], dU_dtheta_t2_list: list[torch.Tensor], 
                                       n_qubits: int, smaller_target_qubit_t1: int, larger_target_qubit_t2: int):
    n_gates_t1 = len(U_t1_list)
    n_gates_t2 = len(U_t2_list)
    batch_size = state_vec.shape[0]

    output_grad_state_vec = torch.empty_like(grad_output)
    transforms_per_batch = 1<<(n_qubits-2)

    processed_U_t1_list = [U if U.ndim == 3 else U.unsqueeze(0) for U in U_t1_list]
    processed_U_t2_list = [U if U.ndim == 3 else U.unsqueeze(0) for U in U_t2_list]
    U_tensor = torch.stack(processed_U_t1_list+processed_U_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    processed_dU_dtheta_t1_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t1_list]
    processed_dU_dtheta_t2_list = [dU_dtheta if dU_dtheta.ndim == 3 else dU_dtheta.unsqueeze(0) for dU_dtheta in dU_dtheta_t2_list]
    dU_dtheta = torch.stack(processed_dU_dtheta_t1_list+processed_dU_dtheta_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64

    state_vec_fp = state_vec_materialized.view(dtype)
    output_grad_state_vec_fp = output_grad_state_vec.view(dtype)
    U_fp = U_tensor.contiguous().view(dtype)
    grad_output_fp = grad_output.contiguous().view(dtype)
    dU_dtheta_fp = dU_dtheta.contiguous().view(dtype)

    # n_elem_grad = 1 if n_qubits<=11 else 1<<(n_qubits-11)
    output_grad_params_theta = torch.zeros( (n_gates_t1+n_gates_t2, batch_size, ), device=state_vec.device, dtype=dtype)
    output_grad_params_theta_fp = output_grad_params_theta.contiguous().view(dtype)

    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2
    stride_grad_params = output_grad_params_theta.stride(0)

    is_batched_flag = 0
    for i, U in enumerate(U_t1_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)

    for i, U in enumerate(U_t2_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<(i+n_gates_t1))

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    # grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']),) # 2d grid
    triton_kernel = _fused_2qubit_block_backward_kernel_v2[grid]( # assuming the same target qubit
        state_vec_fp, # input
        grad_output_fp, # input
        output_grad_state_vec_fp, # output
        output_grad_params_theta_fp, 
        U_fp, 
        dU_dtheta_fp, 
        smaller_target_qubit_t1, 
        larger_target_qubit_t2, 
        stride_U_n,
        stride_U_b,
        stride_grad_params, 
        # constants
        n_qubits=n_qubits,           # Total number of qubits
        transforms_per_batch=transforms_per_batch, 
        IS_BATCHED_FLAGS=is_batched_flag, 
        N_GATES_t1=n_gates_t1,
        N_GATES_t2=n_gates_t2, 
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    # with open('triton_PTX_new_v2.ptx', 'w') as f:
    #     print(triton_kernel.asm['ptx'], file=f)
    return output_grad_state_vec, output_grad_params_theta
