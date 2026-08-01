import torch
import triton
import triton.language as tl
from torch.autograd import Function
from triton_qml.utils_autograd import _get_complex_dtype, get_block_and_warp_size
from triton_qml.utils_kernel import _apply_1q_gate, _apply_1q_diag_gate, _parity_jit # _load_unitary_matrix
from triton_qml.utils_kernel import _insert_zero

@triton.jit
def _load_unitary_matrix(
    U_ptr, batch_idx, stride_batch, mask,
    IS_BATCHED: tl.constexpr, 
    # COMPUTE_TYPE: tl.constexpr, 
):
    # U_typed_ptr = U_ptr.to(tl.pointer_type(COMPUTE_TYPE))
    if IS_BATCHED:
        U_batch_offset = batch_idx * stride_batch
        U_ptr += U_batch_offset
    
    if IS_BATCHED:
        U00_real = tl.load(U_ptr + 0, mask=mask, other=0.0)
        U00_imag = tl.load(U_ptr + 1, mask=mask, other=0.0)
        U01_real = tl.load(U_ptr + 2, mask=mask, other=0.0)
        U01_imag = tl.load(U_ptr + 3, mask=mask, other=0.0)
        U10_real = tl.load(U_ptr + 4, mask=mask, other=0.0)
        U10_imag = tl.load(U_ptr + 5, mask=mask, other=0.0)
        U11_real = tl.load(U_ptr + 6, mask=mask, other=0.0)
        U11_imag = tl.load(U_ptr + 7, mask=mask, other=0.0)
    else: # U is not batched
        U00_real = tl.load(U_ptr + 0)
        U00_imag = tl.load(U_ptr + 1)
        U01_real = tl.load(U_ptr + 2)
        U01_imag = tl.load(U_ptr + 3)
        U10_real = tl.load(U_ptr + 4)
        U10_imag = tl.load(U_ptr + 5)
        U11_real = tl.load(U_ptr + 6)
        U11_imag = tl.load(U_ptr + 7)
    
    return U00_real, U00_imag, U01_real, U01_imag, U10_real, U10_imag, U11_real, U11_imag

@triton.jit
def _apply_diagonal_gate_kernel(
    state_vec_ptr,      # complex64, viewed as float32
    output_ptr,         # complex64, viewed as float32
    diag_vec_ptr,       
    num_elements,       # Total elements in the batch
    target_qubit,
    n_qubits,           # n_qubits is needed to determine the in-batch index
    # --- Compile-time Constants ---
    IS_DIAG_BATCHED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_elements
    
    state_vec_dim = 1 << n_qubits
    batch_idx = offset >> n_qubits # state_vec_dim
    in_batch_idx = offset & (state_vec_dim-1)
    is_one_bit = ((in_batch_idx >> target_qubit) & 1)==1
    
    # --- Load diagonal elements ---
    if IS_DIAG_BATCHED:
        diag_batch_offset = batch_idx * 4  # Stride for (B, 2) complex tensor
        diag0_ptr = diag_vec_ptr + diag_batch_offset
        diag1_ptr = diag_vec_ptr + diag_batch_offset + 2
        diag0_real = tl.load(diag0_ptr, mask=mask, other=0.0)
        diag0_imag = tl.load(diag0_ptr + 1, mask=mask, other=0.0)
        diag1_real = tl.load(diag1_ptr, mask=mask, other=0.0)
        diag1_imag = tl.load(diag1_ptr + 1, mask=mask, other=0.0)
    else: # Not batched, broadcast
        diag0_ptr = diag_vec_ptr
        diag1_ptr = diag_vec_ptr + 2
        diag0_real = tl.load(diag0_ptr)
        diag0_imag = tl.load(diag0_ptr + 1)
        diag1_real = tl.load(diag1_ptr)
        diag1_imag = tl.load(diag1_ptr + 1)
        
    d_real = tl.where(is_one_bit, diag1_real, diag0_real)
    d_imag = tl.where(is_one_bit, diag1_imag, diag0_imag)

    val_real = tl.load(state_vec_ptr + 2 * offset, mask=mask, other=0.0)
    val_imag = tl.load(state_vec_ptr + 2 * offset + 1, mask=mask, other=0.0)
    out_real = val_real * d_real - val_imag * d_imag
    out_imag = val_real * d_imag + val_imag * d_real
    tl.store(output_ptr + 2 * offset, out_real, mask=mask)
    tl.store(output_ptr + 2 * offset + 1, out_imag, mask=mask)


def apply_diagonal_gate_triton(state_vec: torch.Tensor, diag_vec: torch.Tensor, n_qubits: int, target_qubit: int) -> torch.Tensor:
    """Python wrapper for the diagonal gate kernel."""
    batch_size = state_vec.shape[0]
    num_elements = batch_size * (2**n_qubits)
    output_vec = torch.empty_like(state_vec)
    
    is_diag_batched = diag_vec.ndim > 1
    
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        diag_vec_fp = diag_vec.resolve_conj().contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        diag_vec_fp = diag_vec.resolve_conj().contiguous().view(torch.float64)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_elements, meta['BLOCK_SIZE']),)
    _apply_diagonal_gate_kernel[grid](
        state_vec_fp, output_fp, diag_vec_fp,
        num_elements, target_qubit, n_qubits,
        is_diag_batched,
        BLOCK_SIZE=block_size, 
        num_warps=warp_size,
    )
    return output_vec

# U がnonbatchのときに、引数で与えて実行時間が変わるかどうか
# constant memory を使ってもよい
@triton.jit
def _apply_gate_kernel(
    # --- Pointers to Tensors ---
    state_vec_ptr,      # Pointer to the input state vector (complex64, viewed as float32)
    U_ptr,              # Pointer to the 2x2 unitary matrix (complex64, viewed as float32)
    output_ptr,         # Pointer to the output state vector (complex64, viewed as float32), used when in_place=False
    # --- Tensor Metadata ---
    n_qubits,           # Total number of qubits
    target_qubit,       # The qubit to apply the gate to
    batch_size,         # Batch size
    num_transforms,     # Total number of 2x2 transforms to perform (batch_size * 2**(n_qubits - 1))
    stride_U_batch,     # Stride for the batch dimension of U
    # --- Compile-time Constants ---
    IS_BATCHED: tl.constexpr, # Flag to indicate if U is batched
    BLOCK_SIZE: tl.constexpr, # Number of transforms each program instance handles
    IN_PLACE: tl.constexpr,
):
    """
    Triton kernel to apply a single-qubit gate U to a target_qubit.
    This kernel fuses the reshape, einsum, and reshape operations into one.
    """
    #state_vec_typed_ptr = state_vec_ptr.to(tl.pointer_type(COMPUTE_TYPE))
    #U_typed_ptr = U_ptr.to(tl.pointer_type(COMPUTE_TYPE))
    # 1. --- Determine which transform this program instance will handle ---
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    # 2. --- Calculate indices for the state vector ---
    # This is the core logic that replaces the `view` operation.
    # We map the 1D `offset` to the pair of indices that the gate connects.
    
    # Decompose the transform index into batch and in-batch indices
    transforms_per_batch = num_transforms // batch_size
    batch_idx = offset // transforms_per_batch
    in_batch_idx = offset % transforms_per_batch

    # Create the index `idx0` where the target_qubit is 0
    # This bit manipulation trick reconstructs the index without reshaping.
    #in_batch_idx=11
    #target_qubit = 2
    div_factor = 1 << target_qubit
    c_part = in_batch_idx & (div_factor-1)  # Bits below target_qubit
    a_part = in_batch_idx >> target_qubit # // div_factor # Bits above target_qubit
    # Reconstruct the index `idx0` where the target_qubit's bit is 0
    idx0_in_batch = (a_part << (target_qubit + 1)) | c_part
    #print(f"idx:{in_batch_idx:b}")
    #print(f"a_part: {a_part:b}, c_part: {c_part:b}, idx0: {idx0_in_batch:b}")    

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
    
    U_00_real, U_00_imag, U_01_real, U_01_imag, U_10_real, U_10_imag, U_11_real, U_11_imag = \
        _load_unitary_matrix(U_ptr, batch_idx, stride_U_batch, mask, IS_BATCHED)
    psi0_real, psi0_imag, psi1_real, psi1_imag = _apply_1q_gate(
        psi0_real, psi0_imag, psi1_real, psi1_imag,
        U_00_real, U_00_imag, U_01_real, U_01_imag, 
        U_10_real, U_10_imag, U_11_real, U_11_imag)
    
    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        out_ptr = output_ptr # .to(tl.pointer_type(COMPUTE_TYPE))
    # 5. --- Store the results back to VRAM ---
    out0_ptr = out_ptr + 2 * idx0
    out1_ptr = out_ptr + 2 * idx1
    
    tl.store(out0_ptr, psi0_real, mask=mask)
    tl.store(out0_ptr + 1, psi0_imag, mask=mask)
    tl.store(out1_ptr, psi1_real, mask=mask)
    tl.store(out1_ptr + 1, psi1_imag, mask=mask)


def functional_apply_gate_triton(state_vec: torch.Tensor, U: torch.Tensor, n_qubits: int, target_qubit: int, in_place: bool = False) -> torch.Tensor:
    """
    Applies a single-qubit gate U to a state vector using a custom Triton kernel.

    Args:
        state_vec (torch.Tensor): The input state vector of shape (batch_size, 2**n_qubits) and dtype torch.complex64.
        U (torch.Tensor): The unitary matrix of shape (2, 2) or (batch_size, 2, 2) and dtype torch.complex64.
        n_qubits (int): The total number of qubits.
        target_qubit (int): The qubit index to apply the gate to.

    Returns:
        torch.Tensor: The output state vector after applying the gate.
    """
    # assert state_vec.is_cuda and U.is_cuda, "Tensors must be on a CUDA device"
    # assert state_vec.dtype == torch.complex64 and U.dtype == torch.complex64, "Tensors must be of dtype complex64"
    
    batch_size = state_vec.shape[0]
    output_vec = state_vec if in_place else torch.empty_like(state_vec)
    # The number of independent 2x2 transforms is batch_size * 2^(n_qubits-1)
    num_transforms = batch_size * (2**(n_qubits - 1))

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
        U_fp = U.contiguous().view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
        U_fp = U.contiguous().view(torch.float64)

    is_batched = U.ndim == 3
    stride_U_batch = U.stride(0) * 2 if is_batched else 0

    # Configure and launch the Triton kernel
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    _apply_gate_kernel[grid](
        state_vec_fp,
        U_fp,
        output_fp,
        n_qubits,
        target_qubit,
        batch_size,
        num_transforms,
        stride_U_batch,
        IS_BATCHED=is_batched,
        BLOCK_SIZE=block_size, # This is a tunable parameter
        IN_PLACE=in_place,
        # COMPUTE_TYPE=COMPUTE_TYPE,
        num_warps=warp_size,      # This is a tunable parameter
    )
    return output_vec


@triton.jit
def _cz_kernel(
    # --- Pointers ---
    state_vec_ptr,      # complex64, viewed as float32
    output_ptr,         # complex64, viewed as float32
    # --- Metadata ---
    num_elements,       # Total number of elements: batch_size * 2**n_qubits
    control_qubit,      # The control qubit index
    target_qubit,       # The target qubit index
    # --- Compile-time Constants ---
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel to apply a CZ gate.
    This kernel is element-wise and avoids creating any intermediate tensors.
    """
    # 1. --- Determine which state vector element this program instance will handle ---
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_elements

    # 3. --- The core CZ logic ---
    # Check if both control and target bits are set in the index `offset`
    cz_mask = (1 << control_qubit) | (1 << target_qubit)
    should_flip = (offset & cz_mask) == cz_mask

    # 4. --- Load, Modify, Store ---
    # Load real and imaginary parts
    val_real_ptr = state_vec_ptr + 2 * offset
    val_imag_ptr = state_vec_ptr + 2 * offset + 1
    val_real = tl.load(val_real_ptr, mask=mask, other=0.0)
    val_imag = tl.load(val_imag_ptr, mask=mask, other=0.0)
    
    # Flip the sign if the condition is met (using tl.where for vectorized conditional)
    flipped_real = -val_real
    flipped_imag = -val_imag
    
    final_real = tl.where(should_flip, flipped_real, val_real)
    final_imag = tl.where(should_flip, flipped_imag, val_imag)

    # Store the result
    out_real_ptr = output_ptr + 2 * offset
    out_imag_ptr = output_ptr + 2 * offset + 1
    tl.store(out_real_ptr, final_real, mask=mask)
    tl.store(out_imag_ptr, final_imag, mask=mask)


def apply_cz_triton(state_vec: torch.Tensor, n_qubits: int, control_qubit: int, target_qubit: int) -> torch.Tensor:
    """Applies a CZ gate using a Triton kernel."""
    batch_size = state_vec.shape[0]
    num_elements = batch_size * (2**n_qubits)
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
    _cz_kernel[grid](
        state_vec_fp,
        output_fp,
        num_elements,
        control_qubit,
        target_qubit,
        BLOCK_SIZE=block_size, # Tunable
        num_warps=warp_size,     # Tunable
    )
    return output_vec

# kernels/specialized_kernels.py などに追加

@triton.jit
def _apply_cnot_kernel(
    state_vec_ptr,
    output_ptr,
    control_qubit,
    target_qubit,
    num_transforms,
    BLOCK_SIZE: tl.constexpr,
    IN_PLACE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    #smaller_qubit_index = control_qubit if control_qubit < target_qubit else target_qubit # tl.min(control_qubit, target_qubit)
    #larger_qubit_index = control_qubit if control_qubit > target_qubit else target_qubit # tl.max(control_qubit, target_qubit)
    # condition = control_qubit < target_qubit
    smaller_qubit_index = tl.minimum(control_qubit, target_qubit) # tl.where(condition, control_qubit, target_qubit)
    larger_qubit_index = tl.maximum(control_qubit, target_qubit) # tl.where(condition, target_qubit, control_qubit)
    low_part = offset & ((1 << smaller_qubit_index) - 1)
    high_part = offset >> (larger_qubit_index - 1)
    mid_part = (offset & ((1 << (larger_qubit_index - 1)) - 1)) >> smaller_qubit_index
    idx00 = low_part | (mid_part << (smaller_qubit_index+1)) | (high_part << (larger_qubit_index+1))
    idx01 = idx00 | (1 << target_qubit)
    idx10 = idx00 | (1 << control_qubit)
    idx11 = idx01 | (1 << control_qubit)

    psi10_ptr = state_vec_ptr + 2 * idx10
    psi11_ptr = state_vec_ptr + 2 * idx11

    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)
    psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)


    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        psi00_ptr = state_vec_ptr + 2 * idx00
        psi01_ptr = state_vec_ptr + 2 * idx01
        psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
        psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)

        out_ptr = output_ptr
        out00_ptr = out_ptr + 2 * idx00
        out01_ptr = out_ptr + 2 * idx01
        tl.store(out00_ptr, psi00_real, mask=mask)
        tl.store(out00_ptr + 1, psi00_imag, mask=mask)
        tl.store(out01_ptr, psi01_real, mask=mask)
        tl.store(out01_ptr + 1, psi01_imag, mask=mask)

    out10_ptr = out_ptr + 2 * idx10
    out11_ptr = out_ptr + 2 * idx11
    
    tl.store(out10_ptr, psi11_real, mask=mask)
    tl.store(out10_ptr + 1, psi11_imag, mask=mask)
    tl.store(out11_ptr, psi10_real, mask=mask)
    tl.store(out11_ptr + 1, psi10_imag, mask=mask)

def apply_cnot_triton(state_vec: torch.Tensor, n_qubits: int, control_qubit: int, target_qubit: int, inplace: bool = False) -> torch.Tensor:
    batch_size = state_vec.shape[0]
    num_transforms = batch_size * (2**(n_qubits-2))
    output_vec = torch.empty_like(state_vec)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)
    _apply_cnot_kernel[grid](
        state_vec_fp,
        output_fp,
        control_qubit,
        target_qubit,
        num_transforms,
        BLOCK_SIZE=block_size, # Tunable
        IN_PLACE=inplace, 
        num_warps=warp_size,     # Tunable
    )
    return output_vec

@triton.jit
def _apply_swap_kernel(
    state_vec_ptr,
    output_ptr,
    smaller_qubit_index,
    larger_qubit_index,
    num_transforms,
    BLOCK_SIZE: tl.constexpr,
    IN_PLACE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_transforms

    low_part = offset & ((1 << smaller_qubit_index) - 1)
    high_part = offset >> (larger_qubit_index - 1)
    mid_part = (offset & ((1 << (larger_qubit_index - 1)) - 1)) >> smaller_qubit_index
    idx00 = low_part | (mid_part << (smaller_qubit_index+1)) | (high_part << (larger_qubit_index+1))
    idx01 = idx00 | (1 << smaller_qubit_index)
    idx10 = idx00 | (1 << larger_qubit_index)
    idx11 = idx01 | (1 << larger_qubit_index)

    psi01_ptr = state_vec_ptr + 2 * idx01
    psi10_ptr = state_vec_ptr + 2 * idx10
    psi01_real, psi01_imag = tl.load(psi01_ptr, mask=mask, other=0.0), tl.load(psi01_ptr+1, mask=mask, other=0.0)
    psi10_real, psi10_imag = tl.load(psi10_ptr, mask=mask, other=0.0), tl.load(psi10_ptr+1, mask=mask, other=0.0)

    if IN_PLACE:
        out_ptr = state_vec_ptr
    else:
        psi00_ptr = state_vec_ptr + 2 * idx00
        psi11_ptr = state_vec_ptr + 2 * idx11
        psi00_real, psi00_imag = tl.load(psi00_ptr, mask=mask, other=0.0), tl.load(psi00_ptr+1, mask=mask, other=0.0)
        psi11_real, psi11_imag = tl.load(psi11_ptr, mask=mask, other=0.0), tl.load(psi11_ptr+1, mask=mask, other=0.0)

        out_ptr = output_ptr
        out00_ptr = out_ptr + 2 * idx00
        out11_ptr = out_ptr + 2 * idx11

        tl.store(out00_ptr, psi00_real, mask=mask)
        tl.store(out00_ptr + 1, psi00_imag, mask=mask)
        tl.store(out11_ptr, psi11_real, mask=mask)
        tl.store(out11_ptr + 1, psi11_imag, mask=mask)

    out01_ptr = out_ptr + 2 * idx01
    out10_ptr = out_ptr + 2 * idx10
    tl.store(out01_ptr, psi10_real, mask=mask)
    tl.store(out01_ptr + 1, psi10_imag, mask=mask)
    tl.store(out10_ptr, psi01_real, mask=mask)
    tl.store(out10_ptr + 1, psi01_imag, mask=mask)

def apply_swap_triton(state_vec: torch.Tensor, n_qubits: int, target_qubit1: int, target_qubit2: int, inplace: bool = False) -> torch.Tensor:
    batch_size = state_vec.shape[0]
    num_transforms = batch_size * (2**(n_qubits-2))
    output_vec = torch.empty_like(state_vec)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)


    grid = lambda meta: (triton.cdiv(num_transforms, meta['BLOCK_SIZE']),)

    smaller_qubit_index = target_qubit1 if target_qubit1 < target_qubit2 else target_qubit2
    larger_qubit_index = target_qubit1 if target_qubit1 > target_qubit2 else target_qubit2

    block_size, warp_size = get_block_and_warp_size(n_qubits)
    _apply_swap_kernel[grid](
        state_vec_fp,
        output_fp,
        smaller_qubit_index,
        larger_qubit_index,
        num_transforms,
        BLOCK_SIZE=block_size, # Tunable
        IN_PLACE=inplace, 
        num_warps=warp_size,     # Tunable
    )
    return output_vec

@triton.jit
def _apply_ccx_kernel(
    state_vec_ptr,
    out_ptr,
    t0, t1, t2, 
    control_qubit1,
    control_qubit2,
    target_qubit,
    n_qubits, 
    SWAP_AXIS: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr,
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
    in_batch_idx = _insert_zero(in_batch_idx, t0)
    in_batch_idx = _insert_zero(in_batch_idx, t1)
    in_batch_idx = _insert_zero(in_batch_idx, t2)
    # idx000_in_batch = in_batch_idx
    
    state_vec_dim = 1 << n_qubits
    idx000 = batch_idx * state_vec_dim + in_batch_idx

    if IN_PLACE:
        idx110 = idx000 | (1 << control_qubit1) | (1 << control_qubit2)
        idx111 = idx110 | (1 << target_qubit)
        psi110_ptr = state_vec_ptr + 2 * idx110
        psi111_ptr = state_vec_ptr + 2 * idx111
        psi110_r, psi110_i = tl.load(psi110_ptr, mask=mask, other=0.0), tl.load(psi110_ptr+1, mask=mask, other=0.0)
        psi111_r, psi111_i = tl.load(psi111_ptr, mask=mask, other=0.0), tl.load(psi111_ptr+1, mask=mask, other=0.0)
        tl.store(psi110_ptr,   psi111_r, mask=mask)
        tl.store(psi110_ptr+1, psi111_i, mask=mask)
        tl.store(psi111_ptr,   psi110_r, mask=mask)
        tl.store(psi111_ptr+1, psi110_i, mask=mask)
    else:
        idx001 = idx000 | (1 << target_qubit)
        idx010 = idx000 | (1 << control_qubit2)
        idx011 = idx001 | (1 << control_qubit2)
        idx100 = idx000 | (1 << control_qubit1)
        idx101 = idx100 | (1 << target_qubit)
        idx110 = idx100 | (1 << control_qubit2)
        idx111 = idx101 | (1 << control_qubit2)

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
        tl.store(out110_ptr,   psi111_r, mask=mask)
        tl.store(out110_ptr+1, psi111_i, mask=mask)
        tl.store(out111_ptr,   psi110_r, mask=mask)
        tl.store(out111_ptr+1, psi110_i, mask=mask)


def apply_ccx_triton(state_vec: torch.Tensor, control_qubit1: int, control_qubit2: int, target_qubit: int, n_qubits: int, inplace: bool = False) -> torch.Tensor:
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<(n_qubits - 3)
    output_vec = state_vec if inplace else torch.empty_like(state_vec)

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
        output_fp = output_vec.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
        output_fp = output_vec.view(torch.float64)
    
    t0, t1, t2 = sorted([control_qubit1, control_qubit2, target_qubit])
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    _apply_ccx_kernel[grid](
        state_vec_fp,
        output_fp,
        t0, t1, t2, 
        control_qubit1,
        control_qubit2,
        target_qubit,
        n_qubits, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size, # Tunable
        IN_PLACE=inplace, 
        num_warps=warp_size,     # Tunable
    )
    return output_vec

@triton.jit
def _apply_pauli_x_string_kernel_outofplace(
    state_vec_ptr,
    output_vec_ptr, 
    x_mask, 
    num_elements, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    source_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = source_idx < num_elements

    target_idx = source_idx ^ x_mask
    
    in_ptr = state_vec_ptr + source_idx * 2
    out_ptr = output_vec_ptr + target_idx * 2
    
    psi_real = tl.load(in_ptr, mask=mask)
    psi_imag = tl.load(in_ptr + 1, mask=mask)
    
    tl.store(out_ptr, psi_real, mask=mask)
    tl.store(out_ptr + 1, psi_imag, mask=mask)

@triton.jit
def _apply_pauli_x_string_kernel_inplace(
    state_vec_ptr, 
    x_mask, 
    num_elements, 
    n_qubits, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    source_idx_offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total_mask = source_idx_offset < num_elements

    elements_per_batch = 1 << n_qubits
    source_in_batch_idx = source_idx_offset % elements_per_batch
    target_in_batch_idx = source_in_batch_idx ^ x_mask
    
    # 自分のバッチ内インデックスが、相手のインデックスより小さい場合のみ処理を行う
    is_representative_mask = source_in_batch_idx < target_in_batch_idx
    # 最終的にこのスレッドが処理を行うべきかどうかを決定するマスク
    execution_mask = total_mask & is_representative_mask
    
    batch_idx = source_idx_offset // elements_per_batch
    source_offset = batch_idx * elements_per_batch + source_in_batch_idx
    target_offset = batch_idx * elements_per_batch + target_in_batch_idx

    source_ptr = state_vec_ptr + source_offset * 2
    target_ptr = state_vec_ptr + target_offset * 2
    
    s_real = tl.load(source_ptr, mask=execution_mask, other=0.0)
    s_imag = tl.load(source_ptr + 1, mask=execution_mask, other=0.0)
    t_real = tl.load(target_ptr, mask=execution_mask, other=0.0)
    t_imag = tl.load(target_ptr + 1, mask=execution_mask, other=0.0)
    
    tl.store(source_ptr, t_real, mask=execution_mask)
    tl.store(source_ptr + 1, t_imag, mask=execution_mask)
    tl.store(target_ptr, s_real, mask=execution_mask)
    tl.store(target_ptr + 1, s_imag, mask=execution_mask)

def functional_apply_pauli_x_string_triton(state_vec: torch.Tensor, n_qubits: int, x_mask: int, in_place: bool = False):
    batch_size = state_vec.shape[0]
    num_elements = batch_size * (2**n_qubits)
    
    state_vec_materialized = state_vec.resolve_conj()    
    if state_vec.dtype==torch.complex64:
        state_vec_fp = state_vec_materialized.view(torch.float32)
    elif state_vec.dtype==torch.complex128:
        state_vec_fp = state_vec_materialized.view(torch.float64)
    
    block_size, warp_size = get_block_and_warp_size(n_qubits)
    grid = lambda meta: (triton.cdiv(num_elements, meta['BLOCK_SIZE']),)
    if in_place:
        _apply_pauli_x_string_kernel_inplace[grid](
            state_vec_fp,
            x_mask,
            num_elements,
            n_qubits,
            BLOCK_SIZE=block_size,
            num_warps=warp_size,
        )
        return state_vec
    else:
        output_vec = torch.empty_like(state_vec)
        if state_vec.dtype==torch.complex64:
            output_fp = output_vec.view(torch.float32)
        elif state_vec.dtype==torch.complex128:
            output_fp = output_vec.view(torch.float64)

        _apply_pauli_x_string_kernel_outofplace[grid](
            state_vec_fp,
            output_fp,
            x_mask,
            num_elements,
            BLOCK_SIZE=block_size,
            num_warps=warp_size,
        )
        return output_vec


@triton.jit
def _apply_pauli_z_string_kernel(
    state_vec_ptr, 
    output_ptr, 
    z_mask, 
    num_elements, 
    n_qubits, 
    # --- Compile-time Constants ---
    BLOCK_SIZE: tl.constexpr,
    IN_PLACE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_elements

    elements_per_batch = 1 << n_qubits
    in_batch_idx = offset & (elements_per_batch-1)
    
    #popcount = _popc_jit(in_batch_idx & z_mask)
    #is_odd = (popcount & 1) == 1

    parity = _parity_jit(in_batch_idx.to(tl.int64) & z_mask)
    is_odd = parity == 1
    
    if IN_PLACE:
        modification_mask = mask & is_odd
        ptr = state_vec_ptr + offset * 2
        
        # real part
        val_real = tl.load(ptr, mask=modification_mask, other=0.0)
        tl.store(ptr, -val_real, mask=modification_mask)
        # imag part
        val_imag = tl.load(ptr + 1, mask=modification_mask, other=0.0)
        tl.store(ptr + 1, -val_imag, mask=modification_mask)

    else: # Out-of-place
        in_ptr = state_vec_ptr + offset * 2
        out_ptr = output_ptr + offset * 2

        # real part
        psi_real = tl.load(in_ptr, mask=mask, other=0.0)
        out_real = tl.where(is_odd, -psi_real, psi_real)
        tl.store(out_ptr, out_real, mask=mask)
        # imag part
        psi_imag = tl.load(in_ptr + 1, mask=mask, other=0.0)
        out_imag = tl.where(is_odd, -psi_imag, psi_imag)
        tl.store(out_ptr + 1, out_imag, mask=mask)


def functional_apply_pauli_z_string_triton(state_vec: torch.Tensor, n_qubits: int, z_mask: int, in_place: bool = False):
    batch_size = state_vec.shape[0]
    num_elements = batch_size * (2**n_qubits)
    
    if in_place:
        output_vec = state_vec
    else:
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
    _apply_pauli_z_string_kernel[grid](
        state_vec_fp,
        output_fp,
        z_mask,
        num_elements,
        n_qubits, 
        BLOCK_SIZE=block_size,
        IN_PLACE=in_place, 
        num_warps=warp_size,
    )
    return output_vec
