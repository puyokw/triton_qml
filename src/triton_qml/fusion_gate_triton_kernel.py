import torch
import triton
import triton.language as tl
from triton_qml.utils_kernel import _load_unitary_matrix, _apply_gate
from triton_qml.utils_autograd import get_block_and_warp_size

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


@triton.jit
def _apply_n_gates_device(
    # --- Input state ---
    psi0_real, psi0_imag, psi1_real, psi1_imag,
    # --- Gate data ---
    U_ptrs,
    batch_idx,
    mask,
    # --- Strides & Flags ---
    stride_U_n,
    stride_U_b,
    IS_BATCHED_FLAGS,
    N_GATES
):
    for i in range(N_GATES):
        # 現在のゲートのU行列へのポインタを取得
        current_U_ptr = U_ptrs + i * stride_U_n
        # このゲートがバッチ処理されるべきかフラグを確認
        is_batched = ((IS_BATCHED_FLAGS >> i) & 1) == 1

        # U_i をロード
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        
        # ゲートを適用
        psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_gate(
            psi0_real, psi0_imag, psi1_real, psi1_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag,
            U_10_real, U_10_imag, U_11_real, U_11_imag
        )
    
    # 更新された状態を返す
    return psi0_real, psi0_imag, psi1_real, psi1_imag

@triton.jit
def _apply_n_consecutive_gates_kernel(
    state_vec_ptr,
    U_ptrs, 
    output_ptr,
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
    stride_U_n,
    stride_U_b,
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

    psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_n_gates_device(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U_ptrs,
        batch_idx,
        mask,
        stride_U_n,
        stride_U_b,
        IS_BATCHED_FLAGS,
        N_GATES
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
        U_list: list[torch.Tensor], 
        n_qubits: int, 
        target_qubit: int, 
        in_place: bool = False
    ) -> torch.Tensor:
    n_gates = len(U_list)
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 1)
    output_vec = state_vec if in_place else torch.empty_like(state_vec)

    is_batched_flag = 0
    for i, U in enumerate(U_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)
    if is_batched_flag == 0:
        processed_U_list =[U.unsqueeze(0) for U in U_list]
    else:
        processed_U_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_list]
    U_tensor = torch.stack(processed_U_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        U_fp_ptrs = U_tensor.contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        U_fp_ptrs = U_tensor.contiguous().view(torch.float64)

    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    _apply_n_consecutive_gates_kernel[grid](
        state_vec_fp,
        U_fp_ptrs, 
        output_fp,
        n_qubits, 
        target_qubit, 
        stride_U_n,
        stride_U_b,
        N_GATES=n_gates, 
        IS_BATCHED_FLAGS=is_batched_flag,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, 
        IN_PLACE=in_place,
        num_warps=warp_size,
    )
    return output_vec

@triton.jit
def _fused_two_qubit_block_kernel(
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U_ptrs, 
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    smaller_target_qubit_t1, 
    larger_target_qubit_t2, 
    stride_U_n,
    stride_U_b,
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES_t1, 
    N_GATES_t2, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    IN_PLACE: tl.constexpr,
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

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11
    psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

    for i in range(N_GATES_t1):
        gate_idx = i.to(tl.int64)
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1

        # load U_i
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        # apply U_i on t1
        # psi00 and psi01
        psi00_real, psi00_imag, psi01_real, psi01_imag = _apply_gate(
            psi00_real, psi00_imag, psi01_real, psi01_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi10 and psi11
        psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_gate(
            psi10_real, psi10_imag, psi11_real, psi11_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)

    for i in range(N_GATES_t2):
        gate_idx = i.to(tl.int64) + N_GATES_t1
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1

        # load U_i
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        # apply U_i on t2
        # psi00 and psi10
        psi00_real, psi00_imag, psi10_real, psi10_imag = _apply_gate(
            psi00_real, psi00_imag, psi10_real, psi10_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi01 and psi11
        psi01_real, psi01_imag, psi11_real, psi11_imag = _apply_gate(
            psi01_real, psi01_imag, psi11_real, psi11_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)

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

def functional_apply_fused_two_qubit_block_triton(
        state_vec: torch.Tensor, 
        U_t1_list: torch.Tensor, 
        U_t2_list: torch.Tensor, 
        n_qubits: int, 
        smaller_target_qubit_t1: int, 
        larger_target_qubit_t2: int, 
        in_place: bool = False) -> torch.Tensor:
    n_gates_t1 = len(U_t1_list)
    n_gates_t2 = len(U_t2_list)
    assert n_gates_t1>0 and n_gates_t2>0
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    transforms_per_batch = 1<<(n_qubits - 2)

    is_batched_flag = 0
    for i, U in enumerate(U_t1_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<i)
    for i, U in enumerate(U_t2_list):
        if U.ndim == 3:
            is_batched_flag |= (1<<(i+n_gates_t1))

    if is_batched_flag == 0:
        processed_U_t1_list =[U.unsqueeze(0) for U in U_t1_list]
        processed_U_t2_list =[U.unsqueeze(0) for U in U_t2_list]
    else:
        processed_U_t1_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t1_list]
        processed_U_t2_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t2_list]

    U_tensor = torch.stack(processed_U_t1_list+processed_U_t2_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64

    state_vec_fp = state_vec_materialized.view(dtype)
    output_fp = output_vec.view(dtype)
    U_fp_ptrs = U_tensor.contiguous().view(dtype)

    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_two_qubit_block_kernel[grid]( # assuming the same target qubit
        state_vec_fp,
        U_fp_ptrs,
        output_fp, 
        smaller_target_qubit_t1,
        larger_target_qubit_t2,
        stride_U_n,
        stride_U_b,
        IS_BATCHED_FLAGS=is_batched_flag, 
        N_GATES_t1=n_gates_t1, 
        N_GATES_t2=n_gates_t2, 
        n_qubits=n_qubits,
        transforms_per_batch=transforms_per_batch, 
        IN_PLACE=in_place,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        num_warps=warp_size,      # This is a tunable parameter
    )
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec


@triton.jit
def _fused_three_qubit_block_kernel(
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U_ptrs, 
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    smaller_target_qubit_t1, 
    mid_target_qubit_t2, 
    larger_target_qubit_t3, 
    stride_U_n,
    stride_U_b,
    IS_BATCHED_FLAGS, # Flag to indicate if U is batched
    N_GATES_t1, 
    N_GATES_t2, 
    N_GATES_t3, 
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    transforms_per_batch: tl.constexpr,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    IN_PLACE: tl.constexpr,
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
    # in_batch_idx = 31
    # smaller_target_qubit_t1 = 0
    # mid_target_qubit_t2 = 2
    # larger_target_qubit_t3 = 4
    low_part = in_batch_idx & ((1 << smaller_target_qubit_t1) - 1)
    lower_mid_part = (in_batch_idx & ((1 << (mid_target_qubit_t2 - 1)) - 1)) >> smaller_target_qubit_t1
    higher_mid_part = (in_batch_idx & ((1 << (larger_target_qubit_t3 - 2)) - 1)) >> (mid_target_qubit_t2-1)
    high_part = in_batch_idx >> (larger_target_qubit_t3 - 2)
    idx000_in_batch = low_part | (lower_mid_part << (smaller_target_qubit_t1+1)) | (higher_mid_part << (mid_target_qubit_t2+1)) | (high_part << (larger_target_qubit_t3+1))
    # print(f"{in_batch_idx:b}: {idx000_in_batch:b}")

    state_vec_dim = 1 << n_qubits
    idx000 = batch_idx * state_vec_dim + idx000_in_batch
    idx001 = idx000 | (1 << smaller_target_qubit_t1)
    idx010 = idx000 | (1 << mid_target_qubit_t2)
    idx011 = idx001 | (1 << mid_target_qubit_t2)
    
    idx100 = idx000 | (1 << larger_target_qubit_t3)
    idx101 = idx001 | (1 << larger_target_qubit_t3)
    idx110 = idx010 | (1 << larger_target_qubit_t3)
    idx111 = idx011 | (1 << larger_target_qubit_t3)

    psi000_ptr = state_vec_ptr + 2 * idx000
    psi001_ptr = state_vec_ptr + 2 * idx001
    psi010_ptr = state_vec_ptr + 2 * idx010
    psi011_ptr = state_vec_ptr + 2 * idx011

    psi100_ptr = state_vec_ptr + 2 * idx100
    psi101_ptr = state_vec_ptr + 2 * idx101
    psi110_ptr = state_vec_ptr + 2 * idx110
    psi111_ptr = state_vec_ptr + 2 * idx111

    psi000_real, psi000_imag = tl.load(psi000_ptr, mask=mask, other=0.0), tl.load(psi000_ptr+1, mask=mask, other=0.0)
    psi001_real, psi001_imag = tl.load(psi001_ptr, mask=mask, other=0.0), tl.load(psi001_ptr+1, mask=mask, other=0.0)
    psi010_real, psi010_imag = tl.load(psi010_ptr, mask=mask, other=0.0), tl.load(psi010_ptr+1, mask=mask, other=0.0)
    psi011_real, psi011_imag = tl.load(psi011_ptr, mask=mask, other=0.0), tl.load(psi011_ptr+1, mask=mask, other=0.0)

    psi100_real, psi100_imag = tl.load(psi100_ptr, mask=mask, other=0.0), tl.load(psi100_ptr+1, mask=mask, other=0.0)
    psi101_real, psi101_imag = tl.load(psi101_ptr, mask=mask, other=0.0), tl.load(psi101_ptr+1, mask=mask, other=0.0)
    psi110_real, psi110_imag = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
    psi111_real, psi111_imag = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)

    for i in range(N_GATES_t1):
        gate_idx = i.to(tl.int64)
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1

        # load U_i
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        # apply U_i on t1
        # psi000 and psi001
        psi000_real, psi000_imag, psi001_real, psi001_imag = _apply_gate(
            psi000_real, psi000_imag, psi001_real, psi001_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi010 and psi011
        psi010_real, psi010_imag, psi011_real, psi011_imag = _apply_gate(
            psi010_real, psi010_imag, psi011_real, psi011_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi100 and psi101
        psi100_real, psi100_imag, psi101_real, psi101_imag = _apply_gate(
            psi100_real, psi100_imag, psi101_real, psi101_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi110 and psi111
        psi110_real, psi110_imag, psi111_real, psi111_imag = _apply_gate(
            psi110_real, psi110_imag, psi111_real, psi111_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)

    for i in range(N_GATES_t2):
        gate_idx = i.to(tl.int64) + N_GATES_t1
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1

        # load U_i
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        # apply U_i on t2
        # psi000 and psi010
        psi000_real, psi000_imag, psi010_real, psi010_imag = _apply_gate(
            psi000_real, psi000_imag, psi010_real, psi010_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi001 and psi011
        psi001_real, psi001_imag, psi011_real, psi011_imag = _apply_gate(
            psi001_real, psi001_imag, psi011_real, psi011_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi100 and psi110
        psi100_real, psi100_imag, psi110_real, psi110_imag = _apply_gate(
            psi100_real, psi100_imag, psi110_real, psi110_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi101 and psi111
        psi101_real, psi101_imag, psi111_real, psi111_imag = _apply_gate(
            psi101_real, psi101_imag, psi111_real, psi111_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)

    for i in range(N_GATES_t3):
        gate_idx = i.to(tl.int64) + N_GATES_t1 + N_GATES_t2
        current_U_ptr = U_ptrs + gate_idx * stride_U_n
        is_batched = ((IS_BATCHED_FLAGS >> gate_idx) & 1) == 1

        # load U_i
        U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
            _load_unitary_matrix(current_U_ptr, batch_idx, stride_U_b, mask, is_batched)
        # apply U_i on t2
        # psi000 and psi100
        psi000_real, psi000_imag, psi100_real, psi100_imag = _apply_gate(
            psi000_real, psi000_imag, psi100_real, psi100_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi001 and psi101
        psi001_real, psi001_imag, psi101_real, psi101_imag = _apply_gate(
            psi001_real, psi001_imag, psi101_real, psi101_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi010 and psi110
        psi010_real, psi010_imag, psi110_real, psi110_imag = _apply_gate(
            psi010_real, psi010_imag, psi110_real, psi110_imag, 
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)
        # psi011 and psi111
        psi011_real, psi011_imag, psi111_real, psi111_imag = _apply_gate(
            psi011_real, psi011_imag, psi111_real, psi111_imag,
            U_00_real, U_00_imag, U_01_real, U_01_imag, 
            U_10_real, U_10_imag, U_11_real, U_11_imag)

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

    tl.store(out000_ptr,     psi000_real, mask=mask)
    tl.store(out000_ptr + 1, psi000_imag, mask=mask)
    tl.store(out001_ptr,     psi001_real, mask=mask)
    tl.store(out001_ptr + 1, psi001_imag, mask=mask)
    tl.store(out010_ptr,     psi010_real, mask=mask)
    tl.store(out010_ptr + 1, psi010_imag, mask=mask)
    tl.store(out011_ptr,     psi011_real, mask=mask)
    tl.store(out011_ptr + 1, psi011_imag, mask=mask)

    tl.store(out100_ptr,     psi100_real, mask=mask)
    tl.store(out100_ptr + 1, psi100_imag, mask=mask)
    tl.store(out101_ptr,     psi101_real, mask=mask)
    tl.store(out101_ptr + 1, psi101_imag, mask=mask)
    tl.store(out110_ptr,     psi110_real, mask=mask)
    tl.store(out110_ptr + 1, psi110_imag, mask=mask)
    tl.store(out111_ptr,     psi111_real, mask=mask)
    tl.store(out111_ptr + 1, psi111_imag, mask=mask)


def functional_apply_fused_three_qubit_block_triton(
        state_vec: torch.Tensor, 
        U_t1_list: torch.Tensor, 
        U_t2_list: torch.Tensor, 
        U_t3_list: torch.Tensor, 
        n_qubits: int, 
        smaller_target_qubit_t1: int, 
        mid_target_qubit_t2: int, 
        larger_target_qubit_t3: int, 
        in_place: bool = False) -> torch.Tensor:
    n_gates_t1 = len(U_t1_list)
    n_gates_t2 = len(U_t2_list)
    n_gates_t3 = len(U_t3_list)
    assert n_gates_t1>0 and n_gates_t2>0 and n_gates_t3>0
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    transforms_per_batch = 1<<(n_qubits - 3)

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

    if is_batched_flag == 0:
        processed_U_t1_list =[U.unsqueeze(0) for U in U_t1_list]
        processed_U_t2_list =[U.unsqueeze(0) for U in U_t2_list]
        processed_U_t3_list =[U.unsqueeze(0) for U in U_t3_list]
    else:
        processed_U_t1_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t1_list]
        processed_U_t2_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t2_list]
        processed_U_t3_list =[U.unsqueeze(0).expand(batch_size, 2, 2) if U.ndim == 2 else U for U in U_t3_list]
    
    U_tensor = torch.stack(processed_U_t1_list + processed_U_t2_list + processed_U_t3_list, dim=0).contiguous() # (n_gates,b or 1,2,2)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64

    state_vec_fp = state_vec_materialized.view(dtype)
    output_fp = output_vec.view(dtype)
    U_fp_ptrs = U_tensor.contiguous().view(dtype)

    stride_U_n = U_tensor.stride(0) * 2
    stride_U_b = U_tensor.stride(1) * 2

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)

    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    triton_kernel = _fused_three_qubit_block_kernel[grid]( # assuming the same target qubit
        state_vec_fp,
        U_fp_ptrs,
        output_fp, 
        smaller_target_qubit_t1,
        mid_target_qubit_t2,
        larger_target_qubit_t3,
        stride_U_n,
        stride_U_b,
        IS_BATCHED_FLAGS=is_batched_flag, 
        N_GATES_t1=n_gates_t1, 
        N_GATES_t2=n_gates_t2, 
        N_GATES_t3=n_gates_t3, 
        n_qubits=n_qubits,
        transforms_per_batch=transforms_per_batch, 
        IN_PLACE=in_place,
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        num_warps=warp_size,      # This is a tunable parameter
    )
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec



########################################################################################################################################################
@triton.jit
def _apply_two_consequence_gates_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U1_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U2_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
    # batch_size,         # Batch size
    num_transforms,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1_batch,     # Stride for the batch dimension of U1
    stride_U2_batch,     # Stride for the batch dimension of U2
    # --- Compile-time Constants ---
    IS_BATCHED_U1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2: tl.constexpr, # Flag to indicate if U2 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
):
    """
    Triton kernel to apply a single-qubit gate U to a target_qubit.
    This kernel fuses the reshape, einsum, and reshape operations into one.
    """
    # 1. --- Determine which transform this program instance will handle ---
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    # 2. --- Calculate indices for the state vector ---
    # This is the core logic that replaces the `view` operation.
    # We map the 1D `offset` to the pair of indices that the gate connects.
    
    # Decompose the transform index into batch and in-batch indices
    # num_transforms = batch_size * (2**(n_qubits - 1))
    transforms_per_batch = 1<<(n_qubits-1) # num_transforms // batch_size
    batch_idx = offset >> (n_qubits-1) # // transforms_per_batch
    in_batch_idx = offset & (transforms_per_batch-1) # % transforms_per_batch

    # Create the index `idx0` where the target_qubit is 0
    # This bit manipulation trick reconstructs the index without reshaping.
    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1) # % div_factor  # Bits below target_qubit
    a_part = in_batch_idx >> target_qubit # // div_factor # Bits above target_qubit
    # Reconstruct the index `idx0` where the target_qubit's bit is 0
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part
    
    # Calculate the final flat indices for the state vector
    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit) # The corresponding index where the target_qubit is 1

    # 3. --- Load data from VRAM ---
    # Since complex numbers are interleaved (real, imag), we multiply indices by 2.
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)

    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)
    psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag)

    U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, U2_10_real, U2_10_imag, U2_11_real, U2_11_imag = _load_unitary_matrix(U2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)
    psi0_real,  psi0_imag,  psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag)

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    # 5. --- Store the results back to VRAM ---
    out0_ptr = out_ptr + 2 * idx0
    out1_ptr = out_ptr + 2 * idx1
    
    tl.store(out0_ptr, psi0_real, mask=mask)
    tl.store(out0_ptr + 1, psi0_imag, mask=mask)
    tl.store(out1_ptr, psi1_real, mask=mask)
    tl.store(out1_ptr + 1, psi1_imag, mask=mask)

def functional_apply_two_single_qubit_gate_sequence_triton(state_vec: torch.Tensor, U1: torch.Tensor, U2: torch.Tensor, n_qubits: int, target_qubit: int, in_place: bool = False) -> torch.Tensor:
    """
    Applies a single-qubit gate U1 and U2 to a state vector using a custom Triton kernel.

    Args:
        state_vec (torch.Tensor): The input state vector of shape (batch_size, 2**n_qubits) and dtype torch.complex64.
        U_tensor (torch.Tensor): The unitary matrices of shape (n_gates, 1 or batch_size, 2, 2) and dtype torch.complex64.
        n_qubits (int): The total number of qubits.
        target_qubit (int): The qubit index to apply the gate to.

    Returns:
        torch.Tensor: The output state vector after applying the gate.
    """
    # assert state_vec.is_cuda and U1.is_cuda and U2.is_cuda, "Tensors must be on a CUDA device"
    # assert state_vec.dtype == torch.complex64 and U.dtype == torch.complex64, "Tensors must be of dtype complex64"
    
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    # output_vec = torch.empty_like(state_vec)

    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    num_transforms = batch_size * (2**(n_qubits - 1))

    # PyTorch complex tensors are interleaved (real, imag). We create a float32 view for Triton.
    # state_vec_fp32 = state_vec.view(torch.float32)
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        U1_fp = U1.contiguous().view(torch.float32)
        U2_fp = U2.contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        U1_fp = U1.contiguous().view(torch.float64)
        U2_fp = U2.contiguous().view(torch.float64)

    is_batched_U1 = U1.ndim == 3
    is_batched_U2 = U2.ndim == 3
    stride_U1_batch = U1.stride(0) * 2 if is_batched_U1 else 0
    stride_U2_batch = U2.stride(0) * 2 if is_batched_U2 else 0

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    _apply_two_consequence_gates_kernel[grid]( # assuming the same target qubit
        state_vec_fp,
        U1_fp,
        U2_fp,
        output_fp,
        n_qubits,
        target_qubit,
        # batch_size,
        num_transforms,
        stride_U1_batch,
        stride_U2_batch,
        is_batched_U1,
        is_batched_U2,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        num_warps=warp_size,      # This is a tunable parameter
    )
    return output_vec

@triton.jit
def _apply_three_single_qubit_consequence_gates_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U1_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U2_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U3_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
    # batch_size,         # Batch size
    num_transforms,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1_batch,     # Stride for the batch dimension of U1
    stride_U2_batch,     # Stride for the batch dimension of U2
    stride_U3_batch,     # Stride for the batch dimension of U3
    # --- Compile-time Constants ---
    IS_BATCHED_U1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2: tl.constexpr, # Flag to indicate if U2 is batched
    IS_BATCHED_U3: tl.constexpr, # Flag to indicate if U3 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
):
    """
    Triton kernel to apply a single-qubit gate U to a target_qubit.
    This kernel fuses the reshape, einsum, and reshape operations into one.
    """
    # 1. --- Determine which transform this program instance will handle ---
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    # 2. --- Calculate indices for the state vector ---
    # This is the core logic that replaces the `view` operation.
    # We map the 1D `offset` to the pair of indices that the gate connects.
    
    # Decompose the transform index into batch and in-batch indices
    # num_transforms = batch_size * (2**(n_qubits - 1))
    transforms_per_batch = 1<<(n_qubits-1) # num_transforms // batch_size
    batch_idx = offset >> (n_qubits-1) # // transforms_per_batch
    in_batch_idx = offset & (transforms_per_batch-1) # % transforms_per_batch

    # Create the index `idx0` where the target_qubit is 0
    # This bit manipulation trick reconstructs the index without reshaping.
    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1) # % div_factor  # Bits below target_qubit
    a_part = in_batch_idx >> target_qubit # // div_factor # Bits above target_qubit
    # Reconstruct the index `idx0` where the target_qubit's bit is 0
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part
    
    # Calculate the final flat indices for the state vector
    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit) # The corresponding index where the target_qubit is 1

    # 3. --- Load data from VRAM ---
    # Since complex numbers are interleaved (real, imag), we multiply indices by 2.
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)

    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)
    psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag)

    U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, U2_10_real, U2_10_imag, U2_11_real, U2_11_imag = _load_unitary_matrix(U2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)
    psi0_real,  psi0_imag,  psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag)

    U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, U3_10_real, U3_10_imag, U3_11_real, U3_11_imag = _load_unitary_matrix(U3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)
    psi0_real,  psi0_imag,  psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, 
        U3_10_real, U3_10_imag, U3_11_real, U3_11_imag)

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    # 5. --- Store the results back to VRAM ---
    out0_ptr = out_ptr + 2 * idx0
    out1_ptr = out_ptr + 2 * idx1
    
    tl.store(out0_ptr, psi0_real, mask=mask)
    tl.store(out0_ptr + 1, psi0_imag, mask=mask)
    tl.store(out1_ptr, psi1_real, mask=mask)
    tl.store(out1_ptr + 1, psi1_imag, mask=mask)

def functional_apply_three_single_qubit_gate_sequence_triton(state_vec: torch.Tensor, U1: torch.Tensor, U2: torch.Tensor, U3: torch.Tensor, 
                                                           n_qubits: int, target_qubit: int, in_place: bool = False) -> torch.Tensor:
    """
    Applies a single-qubit gate U1 and U2 to a state vector using a custom Triton kernel.

    Args:
        state_vec (torch.Tensor): The input state vector of shape (batch_size, 2**n_qubits) and dtype torch.complex64.
        U_tensor (torch.Tensor): The unitary matrices of shape (n_gates, 1 or batch_size, 2, 2) and dtype torch.complex64.
        n_qubits (int): The total number of qubits.
        target_qubit (int): The qubit index to apply the gate to.

    Returns:
        torch.Tensor: The output state vector after applying the gate.
    """
    # assert state_vec.is_cuda and U1.is_cuda and U2.is_cuda, "Tensors must be on a CUDA device"
    # assert state_vec.dtype == torch.complex64 and U.dtype == torch.complex64, "Tensors must be of dtype complex64"
    
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    # output_vec = torch.empty_like(state_vec)

    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    num_transforms = batch_size * (2**(n_qubits - 1))

    # PyTorch complex tensors are interleaved (real, imag). We create a float32 view for Triton.
    # state_vec_fp32 = state_vec.view(torch.float32)
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        U1_fp = U1.contiguous().view(torch.float32)
        U2_fp = U2.contiguous().view(torch.float32)
        U3_fp = U3.contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        U1_fp = U1.contiguous().view(torch.float64)
        U2_fp = U2.contiguous().view(torch.float64)
        U3_fp = U3.contiguous().view(torch.float64)


    is_batched_U1 = U1.ndim == 3
    is_batched_U2 = U2.ndim == 3
    is_batched_U3 = U3.ndim == 3
    stride_U1_batch = U1.stride(0) * 2 if is_batched_U1 else 0
    stride_U2_batch = U2.stride(0) * 2 if is_batched_U2 else 0
    stride_U3_batch = U3.stride(0) * 2 if is_batched_U3 else 0

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    _apply_three_single_qubit_consequence_gates_kernel[grid]( # assuming the same target qubit
        state_vec_fp,
        U1_fp,
        U2_fp,
        U3_fp,
        output_fp,
        n_qubits,
        target_qubit,
        # batch_size,
        num_transforms,
        stride_U1_batch,
        stride_U2_batch,
        stride_U3_batch,
        is_batched_U1,
        is_batched_U2,
        is_batched_U3,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        num_warps=warp_size,      # This is a tunable parameter
    )
    return output_vec

@triton.jit
def _apply_four_single_qubit_consequence_gates_kernel(
    # assuming the same target qubit
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U1_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U2_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U3_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    U4_ptr,         # Pointer to the list of 2x2 unitary matrices (complex64, viewed as float32)
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
    # batch_size,         # Batch size
    num_transforms,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U1_batch,     # Stride for the batch dimension of U1
    stride_U2_batch,     # Stride for the batch dimension of U2
    stride_U3_batch,     # Stride for the batch dimension of U3
    stride_U4_batch,     # Stride for the batch dimension of U4
    # --- Compile-time Constants ---
    IS_BATCHED_U1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2: tl.constexpr, # Flag to indicate if U2 is batched
    IS_BATCHED_U3: tl.constexpr, # Flag to indicate if U3 is batched
    IS_BATCHED_U4: tl.constexpr, # Flag to indicate if U4 is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
    # COMPUTE_TYPE: tl.constexpr
):
    """
    Triton kernel to apply a single-qubit gate U to a target_qubit.
    This kernel fuses the reshape, einsum, and reshape operations into one.
    """
    # 1. --- Determine which transform this program instance will handle ---
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    # 2. --- Calculate indices for the state vector ---
    # This is the core logic that replaces the `view` operation.
    # We map the 1D `offset` to the pair of indices that the gate connects.
    
    # Decompose the transform index into batch and in-batch indices
    # num_transforms = batch_size * (2**(n_qubits - 1))
    transforms_per_batch = 1<<(n_qubits-1)
    batch_idx = offset >> (n_qubits-1)
    in_batch_idx = offset & (transforms_per_batch-1)
    # transforms_per_batch = num_transforms // batch_size
    # batch_idx = offset // transforms_per_batch
    # in_batch_idx = offset % transforms_per_batch

    # Create the index `idx0` where the target_qubit is 0
    # This bit manipulation trick reconstructs the index without reshaping.
    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1)  # Bits below target_qubit
    a_part = in_batch_idx >> target_qubit # Bits above target_qubit
    # Reconstruct the index `idx0` where the target_qubit's bit is 0
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part
    
    # Calculate the final flat indices for the state vector
    state_vec_dim = 1 << n_qubits
    idx0 = batch_idx * state_vec_dim + idx0_in_batch
    idx1 = idx0 | (1 << target_qubit) # The corresponding index where the target_qubit is 1

    # 3. --- Load data from VRAM ---
    # Since complex numbers are interleaved (real, imag), we multiply indices by 2.
    psi0_ptr = state_vec_ptr + 2 * idx0
    psi1_ptr = state_vec_ptr + 2 * idx1
    
    psi0_real = tl.load(psi0_ptr, mask=mask, other=0.0)
    psi0_imag = tl.load(psi0_ptr + 1, mask=mask, other=0.0)
    psi1_real = tl.load(psi1_ptr, mask=mask, other=0.0)
    psi1_imag = tl.load(psi1_ptr + 1, mask=mask, other=0.0)

    U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, U1_10_real, U1_10_imag, U1_11_real, U1_11_imag = _load_unitary_matrix(U1_ptr, batch_idx, stride_U1_batch, mask, IS_BATCHED_U1)
    psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U1_00_real, U1_00_imag, U1_01_real, U1_01_imag, 
        U1_10_real, U1_10_imag, U1_11_real, U1_11_imag)

    U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, U2_10_real, U2_10_imag, U2_11_real, U2_11_imag = _load_unitary_matrix(U2_ptr, batch_idx, stride_U2_batch, mask, IS_BATCHED_U2)
    psi0_real,  psi0_imag,  psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U2_00_real, U2_00_imag, U2_01_real, U2_01_imag, 
        U2_10_real, U2_10_imag, U2_11_real, U2_11_imag)

    U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, U3_10_real, U3_10_imag, U3_11_real, U3_11_imag = _load_unitary_matrix(U3_ptr, batch_idx, stride_U3_batch, mask, IS_BATCHED_U3)
    psi0_real,  psi0_imag,  psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U3_00_real, U3_00_imag, U3_01_real, U3_01_imag, 
        U3_10_real, U3_10_imag, U3_11_real, U3_11_imag)

    U4_00_real, U4_00_imag, U4_01_real, U4_01_imag, U4_10_real, U4_10_imag, U4_11_real, U4_11_imag = _load_unitary_matrix(U4_ptr, batch_idx, stride_U4_batch, mask, IS_BATCHED_U4)
    psi0_real,  psi0_imag,  psi1_real, psi1_imag = _apply_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U4_00_real, U4_00_imag, U4_01_real, U4_01_imag, 
        U4_10_real, U4_10_imag, U4_11_real, U4_11_imag)

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    # 5. --- Store the results back to VRAM ---
    out0_ptr = out_ptr + 2 * idx0
    out1_ptr = out_ptr + 2 * idx1
    
    tl.store(out0_ptr, psi0_real, mask=mask)
    tl.store(out0_ptr + 1, psi0_imag, mask=mask)
    tl.store(out1_ptr, psi1_real, mask=mask)
    tl.store(out1_ptr + 1, psi1_imag, mask=mask)

def functional_apply_four_single_qubit_gate_sequence_triton(state_vec: torch.Tensor, U1: torch.Tensor, U2: torch.Tensor, U3: torch.Tensor, U4: torch.Tensor, 
                                                           n_qubits: int, target_qubit: int, in_place: bool = False) -> torch.Tensor:
    """
    Applies a single-qubit gate U1 and U2 to a state vector using a custom Triton kernel.

    Args:
        state_vec (torch.Tensor): The input state vector of shape (batch_size, 2**n_qubits) and dtype torch.complex64.
        U_tensor (torch.Tensor): The unitary matrices of shape (n_gates, 1 or batch_size, 2, 2) and dtype torch.complex64.
        n_qubits (int): The total number of qubits.
        target_qubit (int): The qubit index to apply the gate to.

    Returns:
        torch.Tensor: The output state vector after applying the gate.
    """
    # assert state_vec.is_cuda and U1.is_cuda and U2.is_cuda, "Tensors must be on a CUDA device"
    # assert state_vec.dtype == torch.complex64 and U.dtype == torch.complex64, "Tensors must be of dtype complex64"
    
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    # output_vec = torch.empty_like(state_vec)

    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    num_transforms = batch_size * (2**(n_qubits - 1))

    # PyTorch complex tensors are interleaved (real, imag). We create a float32 view for Triton.
    # state_vec_fp32 = state_vec.view(torch.float32)
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        U1_fp = U1.contiguous().view(torch.float32)
        U2_fp = U2.contiguous().view(torch.float32)
        U3_fp = U3.contiguous().view(torch.float32)
        U4_fp = U4.contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        U1_fp = U1.contiguous().view(torch.float64)
        U2_fp = U2.contiguous().view(torch.float64)
        U3_fp = U3.contiguous().view(torch.float64)
        U4_fp = U4.contiguous().view(torch.float64)
    

    is_batched_U1 = U1.ndim == 3
    is_batched_U2 = U2.ndim == 3
    is_batched_U3 = U3.ndim == 3
    is_batched_U4 = U4.ndim == 3
    stride_U1_batch = U1.stride(0) * 2 if is_batched_U1 else 0
    stride_U2_batch = U2.stride(0) * 2 if is_batched_U2 else 0
    stride_U3_batch = U3.stride(0) * 2 if is_batched_U3 else 0
    stride_U4_batch = U4.stride(0) * 2 if is_batched_U4 else 0

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    triton_kernel = _apply_four_single_qubit_consequence_gates_kernel[grid]( # assuming the same target qubit
        state_vec_fp,
        U1_fp,
        U2_fp,
        U3_fp,
        U4_fp,
        output_fp,
        n_qubits,
        target_qubit,
        # batch_size,
        num_transforms,
        stride_U1_batch,
        stride_U2_batch,
        stride_U3_batch,
        stride_U4_batch,
        is_batched_U1,
        is_batched_U2,
        is_batched_U3,
        is_batched_U4,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        num_warps=warp_size,      # This is a tunable parameter
    )
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec

@triton.jit
def _fused_2qubit_block_kernel_old(
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U1_t1_ptr,         # Pointer to the list of 2x2 unitary matrices on target i (complex64, viewed as float32)
    U2_t1_ptr,         # Pointer to the list of 2x2 unitary matrices on target i (complex64, viewed as float32)
    U1_t2_ptr,         # Pointer to the list of 2x2 unitary matrices on target j (complex64, viewed as float32)
    U2_t2_ptr,         # Pointer to the list of 2x2 unitary matrices on target j (complex64, viewed as float32)
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    # batch_size,         # Batch size
    num_transforms,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    smaller_target_qubit_t1,       # The qubit to apply the gate to
    larger_target_qubit_t2,       # The qubit to apply the gate to
    stride_U1_t1_batch,     # Stride for the batch dimension of U1
    stride_U2_t1_batch,     # Stride for the batch dimension of U2
    stride_U1_t2_batch,     # Stride for the batch dimension of U1
    stride_U2_t2_batch,     # Stride for the batch dimension of U2
    # --- Compile-time Constants ---
    n_qubits: tl.constexpr,           # Total number of qubits
    IS_BATCHED_U1_t1: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2_t1: tl.constexpr, # Flag to indicate if U2 is batched
    IS_BATCHED_U1_t2: tl.constexpr, # Flag to indicate if U1 is batched
    IS_BATCHED_U2_t2: tl.constexpr, # Flag to indicate if U2 is batched 
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    # num_transforms = batch_size * (2**(n_qubits - 2))
    transforms_per_batch = 1<<(n_qubits-2) # num_transforms // batch_size
    batch_idx = offset >> (n_qubits-2) # // transforms_per_batch
    in_batch_idx = offset & (transforms_per_batch-1) # % transforms_per_batch

    # 1 t2 0 0 t1 1
    # t1=1, t2=4 (0-index)
    #target_qubit1, target_qubit2 = 1, 4
    #in_batch_idx = 15 # 1111
    #smaller_qubit_index = target_qubit1 if target_qubit1 < target_qubit2 else target_qubit2 # tl.min(control_qubit, target_qubit)
    #larger_qubit_index = target_qubit1 if target_qubit1 > target_qubit2 else target_qubit2 # tl.max(control_qubit, target_qubit)
    low_part = in_batch_idx & ((1 << smaller_target_qubit_t1) - 1)
    high_part = in_batch_idx >> (larger_target_qubit_t2 - 1)
    mid_part = (in_batch_idx & ((1 << (larger_target_qubit_t2 - 1)) - 1)) >> smaller_target_qubit_t1
    idx00_in_batch = low_part | (mid_part << (smaller_target_qubit_t1+1)) | (high_part << (larger_target_qubit_t2+1))
    #print(f"low part: {low_part:b}, mid part: {mid_part:b}, high_part: {high_part:b}")
    #print(f"index00: {idx00_in_batch:b}")

    # 1 t2 0 0 t1 1
    # t1=1, t2=4 (0-index)
    #target_qubit1, target_qubit2 = 1, 4
    #in_batch_idx = 15 # 1111
    #low_part = in_batch_idx & ((1 << target_qubit1) - 1)
    #high_part = in_batch_idx >> (target_qubit2 - 1)
    #mid_part = (in_batch_idx & ((1 << (target_qubit2 - 1)) - 1)) >> target_qubit1
    #idx00_in_batch = low_part | (mid_part << (target_qubit1+1)) | (high_part << (target_qubit2+1))
    #print(f"low part: {low_part:b}, mid part: {mid_part:b}, high_part: {high_part:b}")
    #print(f"index00: {idx00_in_batch:b}")
    # Calculate the final flat indices for the state vector
    state_vec_dim = 1 << n_qubits
    idx00 = batch_idx * state_vec_dim + idx00_in_batch
    idx01 = idx00 | (1 << smaller_target_qubit_t1)
    idx10 = idx00 | (1 << larger_target_qubit_t2)
    idx11 = idx01 | (1 << larger_target_qubit_t2)

    psi00_ptr = state_vec_ptr + 2 * idx00
    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11

    # 2. 4つの複素数をVRAMから一度にロード
    psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

    # Load the 2x2 matrix U1_t1
    U1_t1_00_real, U1_t1_00_imag, U1_t1_01_real, U1_t1_01_imag, U1_t1_10_real, U1_t1_10_imag, U1_t1_11_real, U1_t1_11_imag = _load_unitary_matrix(U1_t1_ptr, batch_idx, stride_U1_t1_batch, mask, IS_BATCHED_U1_t1)
    # psi0_new = U00 * psi0 + U01 * psi1
    # psi1_new = U10 * psi0 + U11 * psi1
    # psi00 and psi01
    psi00_real, psi00_imag, psi01_real, psi01_imag = _apply_gate(
        psi00_real, psi00_imag, psi01_real, psi01_imag, 
        U1_t1_00_real, U1_t1_00_imag, U1_t1_01_real, U1_t1_01_imag, 
        U1_t1_10_real, U1_t1_10_imag, U1_t1_11_real, U1_t1_11_imag)
    # psi10 and psi11
    psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_gate(
        psi10_real, psi10_imag, psi11_real, psi11_imag,
        U1_t1_00_real, U1_t1_00_imag, U1_t1_01_real, U1_t1_01_imag, 
        U1_t1_10_real, U1_t1_10_imag, U1_t1_11_real, U1_t1_11_imag)

    # Load the 2x2 matrix U2_t1
    U2_t1_00_real, U2_t1_00_imag, U2_t1_01_real, U2_t1_01_imag, U2_t1_10_real, U2_t1_10_imag, U2_t1_11_real, U2_t1_11_imag = _load_unitary_matrix(U2_t1_ptr, batch_idx, stride_U2_t1_batch, mask, IS_BATCHED_U2_t1)
    
    # psi0_new = U00 * psi0 + U01 * psi1
    # psi1_new = U10 * psi0 + U11 * psi1
    psi00_real, psi00_imag, psi01_real, psi01_imag = _apply_gate(
        psi00_real, psi00_imag, psi01_real, psi01_imag,
        U2_t1_00_real, U2_t1_00_imag, U2_t1_01_real, U2_t1_01_imag, 
        U2_t1_10_real, U2_t1_10_imag, U2_t1_11_real, U2_t1_11_imag
    )
    psi10_real, psi10_imag, psi11_real, psi11_imag = _apply_gate(
        psi10_real, psi10_imag, psi11_real, psi11_imag,
        U2_t1_00_real, U2_t1_00_imag, U2_t1_01_real, U2_t1_01_imag, 
        U2_t1_10_real, U2_t1_10_imag, U2_t1_11_real, U2_t1_11_imag
    )

    # Load the 2x2 matrix U1_t2
    U1_t2_00_real, U1_t2_00_imag, U1_t2_01_real, U1_t2_01_imag, U1_t2_10_real, U1_t2_10_imag, U1_t2_11_real, U1_t2_11_imag = _load_unitary_matrix(U1_t2_ptr, batch_idx, stride_U1_t2_batch, mask, IS_BATCHED_U1_t2)
    # psi0_new = U00 * psi0 + U01 * psi1
    # psi1_new = U10 * psi0 + U11 * psi1
    # psi00 and psi01
    psi00_real, psi00_imag, psi10_real, psi10_imag = _apply_gate(
        psi00_real, psi00_imag, psi10_real, psi10_imag, 
        U1_t2_00_real, U1_t2_00_imag, U1_t2_01_real, U1_t2_01_imag, 
        U1_t2_10_real, U1_t2_10_imag, U1_t2_11_real, U1_t2_11_imag)
    # psi10 and psi11
    psi01_real, psi01_imag, psi11_real, psi11_imag = _apply_gate(
        psi01_real, psi01_imag, psi11_real, psi11_imag,
        U1_t2_00_real, U1_t2_00_imag, U1_t2_01_real, U1_t2_01_imag, 
        U1_t2_10_real, U1_t2_10_imag, U1_t2_11_real, U1_t2_11_imag)
    
    # Load the 2x2 matrix U2_t2
    # psi0_new = U00 * psi0 + U01 * psi1
    # psi1_new = U10 * psi0 + U11 * psi1
    U2_t2_00_real, U2_t2_00_imag, U2_t2_01_real, U2_t2_01_imag, U2_t2_10_real, U2_t2_10_imag, U2_t2_11_real, U2_t2_11_imag = _load_unitary_matrix(U2_t2_ptr, batch_idx, stride_U2_t2_batch, mask, IS_BATCHED_U2_t2)
    psi00_real, psi00_imag, psi10_real, psi10_imag = _apply_gate(
        psi00_real, psi00_imag, psi10_real, psi10_imag, 
        U2_t2_00_real, U2_t2_00_imag, U2_t2_01_real, U2_t2_01_imag, 
        U2_t2_10_real, U2_t2_10_imag, U2_t2_11_real, U2_t2_11_imag)
    # psi10 and psi11
    psi01_real, psi01_imag, psi11_real, psi11_imag = _apply_gate(
        psi01_real, psi01_imag, psi11_real, psi11_imag,
        U2_t2_00_real, U2_t2_00_imag, U2_t2_01_real, U2_t2_01_imag, 
        U2_t2_10_real, U2_t2_10_imag, U2_t2_11_real, U2_t2_11_imag)


    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr
    # 5. --- Store the results back to VRAM ---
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


def functional_apply_fused_2qubit_block_triton_old(state_vec: torch.Tensor, U1_t1: torch.Tensor, U2_t1: torch.Tensor, U1_t2: torch.Tensor, U2_t2: torch.Tensor, 
                                          n_qubits: int, smaller_target_qubit_t1: int, larger_target_qubit_t2: int, in_place: bool = False) -> torch.Tensor:
    """
    Applies a single-qubit gate U1_t1 and then U2_t1 on target_qubit1 to a state vector using a custom Triton kernel. 
    Also, Applies a single-qubit gate U1_t2 and then U2_t2 on target_qubit2 to a state vector using a custom Triton kernel. 
    """
    # assert state_vec.is_cuda and U1.is_cuda and U2.is_cuda, "Tensors must be on a CUDA device"
    # assert state_vec.dtype == torch.complex64 and U.dtype == torch.complex64, "Tensors must be of dtype complex64"
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    # output_vec = torch.empty_like(state_vec)

    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    num_transforms = batch_size * (2**(n_qubits - 2))

    # PyTorch complex tensors are interleaved (real, imag). We create a float32 view for Triton.
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        U1_t1_fp = U1_t1.contiguous().view(torch.float32)
        U2_t1_fp = U2_t1.contiguous().view(torch.float32)
        U1_t2_fp = U1_t2.contiguous().view(torch.float32)
        U2_t2_fp = U2_t2.contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        U1_t1_fp = U1_t1.contiguous().view(torch.float64)
        U2_t1_fp = U2_t1.contiguous().view(torch.float64)
        U1_t2_fp = U1_t2.contiguous().view(torch.float64)
        U2_t2_fp = U2_t2.contiguous().view(torch.float64)

    is_batched_U1_t1 = U1_t1.ndim == 3
    is_batched_U2_t1 = U2_t1.ndim == 3
    is_batched_U1_t2 = U1_t2.ndim == 3
    is_batched_U2_t2 = U2_t2.ndim == 3
    stride_U1_t1_batch = U1_t1.stride(0) * 2 if is_batched_U1_t1 else 0
    stride_U2_t1_batch = U2_t1.stride(0) * 2 if is_batched_U2_t1 else 0
    stride_U1_t2_batch = U1_t2.stride(0) * 2 if is_batched_U1_t2 else 0
    stride_U2_t2_batch = U2_t2.stride(0) * 2 if is_batched_U2_t2 else 0

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    triton_kernel = _fused_2qubit_block_kernel_old[grid]( # assuming the same target qubit
        state_vec_fp,
        U1_t1_fp,
        U2_t1_fp,
        U1_t2_fp,
        U2_t2_fp,
        output_fp,
        # batch_size,
        num_transforms,
        smaller_target_qubit_t1,
        larger_target_qubit_t2,
        stride_U1_t1_batch,
        stride_U2_t1_batch,
        stride_U1_t2_batch,
        stride_U2_t2_batch,
        n_qubits,
        is_batched_U1_t1,
        is_batched_U2_t1,
        is_batched_U1_t2,
        is_batched_U2_t2,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        num_warps=warp_size,      # This is a tunable parameter
    )
    #with open('triton_PTX.ptx', 'w') as f:
    #    print(triton_kernel.asm['ptx'], file=f)
    return output_vec

