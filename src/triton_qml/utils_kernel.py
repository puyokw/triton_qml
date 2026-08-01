import torch
import triton
import triton.language as tl

import triton.language as tl

@triton.jit
def fast_sin(x):
    return tl.inline_asm_elementwise("sin.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def fast_cos(x):
    return tl.inline_asm_elementwise("cos.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _insert_zero(idx, t):
    # インデックス idx の下から t 番目の位置に '0' を1つ挿入する
    return (idx & ((1 << t) - 1)) | ((idx >> t) << (t + 1))

# cos(t/2)I-i sin(t/2)X = [[c,-i s], [-i s, c]]
@triton.jit
def _create_Rx_matrix(theta):
    c = tl.cos(theta/2)
    s = tl.sin(theta/2)
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = c, zero
    U01_real, U01_imag = zero, -s
    U10_real, U10_imag = zero, -s
    U11_real, U11_imag = c, zero
    return U00_real, U00_imag, U01_real, U01_imag, U10_real, U10_imag, U11_real, U11_imag

# cos(t/2)I -i sin(t/2) Y = [[c,-s],[s,c]]
@triton.jit
def _create_Ry_matrix(theta):
    c = tl.cos(theta/2)
    s = tl.sin(theta/2)
    zero = tl.zeros_like(theta)
    U00_real, U00_imag =  c, zero
    U01_real, U01_imag = -s, zero
    U10_real, U10_imag =  s, zero
    U11_real, U11_imag =  c, zero
    return U00_real, U00_imag, U01_real, U01_imag, U10_real, U10_imag, U11_real, U11_imag

# cos(t/2)I -i sin(t/2) Z = [[c-i s,0],[0,c+i s]]
@triton.jit
def _create_Rz_diag_vec(theta):
    c = tl.cos(theta/2)
    s = tl.sin(theta/2)
    U00_real, U00_imag =  c, -s
    U11_real, U11_imag =  c, s
    return U00_real, U00_imag, U11_real, U11_imag

@triton.jit
def _create_sqrtX_matrix():
    U00_r, U00_i = 0.5,  0.5
    U01_r, U01_i = 0.5, -0.5
    U10_r, U10_i = 0.5, -0.5
    U11_r, U11_i = 0.5,  0.5
    return U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i

@triton.jit
def _create_sqrtXdag_matrix():
    U00_r, U00_i = 0.5, -0.5
    U01_r, U01_i = 0.5,  0.5
    U10_r, U10_i = 0.5,  0.5
    U11_r, U11_i = 0.5, -0.5
    return U00_r, U00_i, U01_r, U01_i, U10_r, U10_i, U11_r, U11_i

@triton.jit
def _create_Rxx_matrix(theta):
    '''
    cos(t/2)II-i sin(t/2)XX = 
    [[c,  0,  0, -is], 
     [0,  c, -is, 0],
     [0, -is, c,  0],
     [-is, 0, 0,  c]]
    '''
    c = tl.cos(theta/2)
    s = tl.sin(theta/2)
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = c, zero
    U03_real, U03_imag = zero, -s
    U11_real, U11_imag = c, zero
    U12_real, U12_imag = zero, -s
    U21_real, U21_imag = zero, -s
    U22_real, U22_imag = c, zero
    U30_real, U30_imag = zero, -s
    U33_real, U33_imag = c, zero
    return U00_real, U00_imag, U03_real, U03_imag, U11_real, U11_imag, U12_real, U12_imag, \
           U21_real, U21_imag, U22_real, U22_imag, U30_real, U30_imag, U33_real, U33_imag

# cos(t/2)II -i sin(t/2) YY = [[c,-s],[s,c]]
# -i (-1, +1, +1, -1)=(i, -i, -i, i)
@triton.jit
def _create_Ryy_matrix(theta):
    '''
    cos(t/2)II-i sin(t/2)YY = 
    [[ c,  0,  0,is], 
     [ 0,  c,-is, 0],
     [ 0,-is,  c, 0],
     [is,  0,  0, c]]
    '''
    c = tl.cos(theta/2)
    s = tl.sin(theta/2)
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = c, zero
    U03_real, U03_imag = zero, s
    U11_real, U11_imag = c, zero
    U12_real, U12_imag = zero, -s
    U21_real, U21_imag = zero, -s
    U22_real, U22_imag = c, zero
    U30_real, U30_imag = zero, s
    U33_real, U33_imag = c, zero
    return U00_real, U00_imag, U03_real, U03_imag, U11_real, U11_imag, U12_real, U12_imag, \
           U21_real, U21_imag, U22_real, U22_imag, U30_real, U30_imag, U33_real, U33_imag

@triton.jit
def _create_Rzz_diag_vec(theta):
    '''
    cos(t/2)II-i sin(t/2)ZZ = 
    [[c-is, 0, 0, 0], 
     [0, c+is, 0, 0],
     [0, 0, c+is, 0],
     [0, 0, 0, c-is]]
    '''
    c = tl.cos(theta/2)
    s = tl.sin(theta/2)
    U00_real, U00_imag =  c, -s
    U11_real, U11_imag =  c, s
    U22_real, U22_imag =  c, s
    U33_real, U33_imag =  c, -s
    return U00_real, U00_imag, U11_real, U11_imag, U22_real, U22_imag, U33_real, U33_imag


# (-1/2)sin(t/2)I-i(1/2)cos(t/2)X = [[-s/2,-i c/2], [-i c/2,-s/2]]
@triton.jit
def _calculate_dU_dtheta_rx(theta):
    half_c = tl.cos(theta/2)/2
    half_s = tl.sin(theta/2)/2
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = -half_s, zero
    U01_real, U01_imag =    zero, -half_c
    U10_real, U10_imag =    zero, -half_c
    U11_real, U11_imag = -half_s, zero
    return U00_real, U00_imag, U01_real, U01_imag, U10_real, U10_imag, U11_real, U11_imag


# (-1/2)sin(t/2) I -i (1/2) cos(t/2) Y = [[-s/2,-c/2], [c/2,-s/2]]
@triton.jit
def _calculate_dU_dtheta_ry(theta):
    half_c = tl.cos(theta/2)/2
    half_s = tl.sin(theta/2)/2
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = -half_s, zero
    U01_real, U01_imag = -half_c, zero
    U10_real, U10_imag =  half_c, zero
    U11_real, U11_imag = -half_s, zero
    return U00_real, U00_imag, U01_real, U01_imag, U10_real, U10_imag, U11_real, U11_imag

# (-1/2)sin(t/2)I -i(1/2) cos(t/2) Z = [[-s/2-i(c/2),0],[0,-s/2+i(c/2)]]
@triton.jit
def _calculate_dU_dtheta_rz_vec(theta):
    half_c = tl.cos(theta/2)/2
    half_s = tl.sin(theta/2)/2
    U00_real, U00_imag =  -half_s, -half_c
    U11_real, U11_imag =  -half_s, half_c
    return U00_real, U00_imag, U11_real, U11_imag

@triton.jit
def _calculate_dU_dtheta_rxx(theta):
    '''
    (-1/2)sin(t/2)II -i(1/2)cos(t/2)XX = 
    [[-s/2,  0,  0, -ic/2], 
     [0,  -s/2, -ic/2, 0],
     [0, -ic/2, -s/2,  0],
     [-ic/2, 0,  0,  -s/2]]
    '''
    half_c = tl.cos(theta/2)/2
    half_s = tl.sin(theta/2)/2
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = -half_s, zero
    U03_real, U03_imag =    zero, -half_c
    U11_real, U11_imag = -half_s, zero
    U12_real, U12_imag =    zero, -half_c
    U21_real, U21_imag =    zero, -half_c
    U22_real, U22_imag = -half_s, zero
    U30_real, U30_imag =    zero, -half_c
    U33_real, U33_imag = -half_s, zero
    return U00_real, U00_imag, U03_real, U03_imag, U11_real, U11_imag, U12_real, U12_imag, \
           U21_real, U21_imag, U22_real, U22_imag, U30_real, U30_imag, U33_real, U33_imag

@triton.jit
def _calculate_dU_dtheta_ryy(theta):
    '''
    # -i (-1, +1, +1, -1)=(i, -i, -i, i)
    (-1/2)sin(t/2)II -i(1/2)cos(t/2)YY = 
    [[-s/2,    0,    0, ic/2], 
     [   0, -s/2,-ic/2,    0],
     [   0,-ic/2, -s/2,    0],
     [ic/2,    0,    0, -s/2]]
    '''
    half_c = tl.cos(theta/2)/2
    half_s = tl.sin(theta/2)/2
    zero = tl.zeros_like(theta)
    U00_real, U00_imag = -half_s, zero
    U03_real, U03_imag =    zero, half_c
    U11_real, U11_imag = -half_s, zero
    U12_real, U12_imag =    zero, -half_c
    U21_real, U21_imag =    zero, -half_c
    U22_real, U22_imag = -half_s, zero
    U30_real, U30_imag =    zero, half_c
    U33_real, U33_imag = -half_s, zero
    return U00_real, U00_imag, U03_real, U03_imag, U11_real, U11_imag, U12_real, U12_imag, \
           U21_real, U21_imag, U22_real, U22_imag, U30_real, U30_imag, U33_real, U33_imag

@triton.jit
def _calculate_dU_dtheta_rzz_vec(theta):
    '''
    ZZ = diag(1,-1,-1,1), -iZZ = diag(-i,+i,+i,-i)
    (-1/2)sin(t/2)II-i (1/2)cos(t/2)ZZ = 
    [[(-s-ic)/2, 0, 0, 0], 
     [0, (-s+ic)/2, 0, 0],
     [0, 0, (-s+ic)/2, 0],
     [0, 0, 0, (-s-ic)/2]]
    '''
    half_c = tl.cos(theta/2)/2
    half_s = tl.sin(theta/2)/2
    U00_real, U00_imag = -half_s, -half_c
    U11_real, U11_imag = -half_s, half_c
    U22_real, U22_imag = -half_s, half_c
    U33_real, U33_imag = -half_s, -half_c
    return U00_real, U00_imag, U11_real, U11_imag, U22_real, U22_imag, U33_real, U33_imag


@triton.jit
def _load_unitary_matrix(
    U_ptr, batch_idx, stride_batch, mask,
    IS_BATCHED: tl.constexpr
):
    batch_offset = tl.where(IS_BATCHED, batch_idx * stride_batch, 0)
    load_ptr = U_ptr + batch_offset
    
    U00_real = tl.load(load_ptr + 0, mask=mask, other=0.0)
    U00_imag = tl.load(load_ptr + 1, mask=mask, other=0.0)
    U01_real = tl.load(load_ptr + 2, mask=mask, other=0.0)
    U01_imag = tl.load(load_ptr + 3, mask=mask, other=0.0)
    U10_real = tl.load(load_ptr + 4, mask=mask, other=0.0)
    U10_imag = tl.load(load_ptr + 5, mask=mask, other=0.0)
    U11_real = tl.load(load_ptr + 6, mask=mask, other=0.0)
    U11_imag = tl.load(load_ptr + 7, mask=mask, other=0.0)
    return U00_real, U00_imag, U01_real, U01_imag, U10_real, U10_imag, U11_real, U11_imag

@triton.jit
def _multiply_complex_numbers_real(
    a_r, a_i, b_r, b_i
):
    return a_r * b_r - a_i * b_i

@triton.jit
def _multiply_complex_numbers_imag(
    a_r, a_i, b_r, b_i
):
    return a_r * b_i + a_i * b_r

@triton.jit
def _multiply_complex_numbers(
    a_r, a_i, b_r, b_i
):
    """
    (a_r +i a_i)(b_r +i b_i) = a_r b_r - a_i b_i +i (a_r b_i + a_i b_r)
    """
    new_real = _multiply_complex_numbers_real(a_r, a_i, b_r, b_i)
    new_imag = _multiply_complex_numbers_imag(a_r, a_i, b_r, b_i)
    return new_real, new_imag

@triton.jit
def _apply_1q_gate(
    psi0_real, psi0_imag, psi1_real, psi1_imag,
    U00_real, U00_imag, U01_real, U01_imag,
    U10_real, U10_imag, U11_real, U11_imag
):
    # psi0_new = U00 * psi0 + U01 * psi1
    # (U00_real * psi0_real - U00_imag * psi0_imag) + (U01_real * psi1_real - U01_imag * psi1_imag)
    # (U00_real * psi0_imag + U00_imag * psi0_real) + (U01_real * psi1_imag + U01_imag * psi1_real)
    psi0_new_real = _multiply_complex_numbers_real(U00_real, U00_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_real(U01_real, U01_imag, psi1_real, psi1_imag)
    psi0_new_imag = _multiply_complex_numbers_imag(U00_real, U00_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_imag(U01_real, U01_imag, psi1_real, psi1_imag)
    # psi1_new = U10 * psi0 + U11 * psi1
    # (U10_real * psi0_real - U10_imag * psi0_imag) + (U11_real * psi1_real - U11_imag * psi1_imag)
    # (U10_real * psi0_imag + U10_imag * psi0_real) + (U11_real * psi1_imag + U11_imag * psi1_real)
    psi1_new_real = _multiply_complex_numbers_real(U10_real, U10_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_real(U11_real, U11_imag, psi1_real, psi1_imag)
    psi1_new_imag = _multiply_complex_numbers_imag(U10_real, U10_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_imag(U11_real, U11_imag, psi1_real, psi1_imag)
    return psi0_new_real, psi0_new_imag, psi1_new_real, psi1_new_imag

@triton.jit
def _apply_1q_diag_gate(
    psi0_real, psi0_imag, psi1_real, psi1_imag,
    U00_real, U00_imag, U11_real, U11_imag
):
    # psi0_new = U00 * psi0
    # (U00_real * psi0_real - U00_imag * psi0_imag)
    # (U00_real * psi0_imag + U00_imag * psi0_real)
    psi0_new_real = _multiply_complex_numbers_real(U00_real, U00_imag, psi0_real, psi0_imag)
    psi0_new_imag = _multiply_complex_numbers_imag(U00_real, U00_imag, psi0_real, psi0_imag)
    # psi1_new = U11 * psi1
    # (U11_real * psi1_real - U11_imag * psi1_imag)
    # (U11_real * psi1_imag + U11_imag * psi1_real)
    psi1_new_real = _multiply_complex_numbers_real(U11_real, U11_imag, psi1_real, psi1_imag)
    psi1_new_imag = _multiply_complex_numbers_imag(U11_real, U11_imag, psi1_real, psi1_imag)
    return psi0_new_real, psi0_new_imag, psi1_new_real, psi1_new_imag

# _apply_2q_pauli_rotation_gate is two-qubit cross diagonal gate for applying XX and YY gates. 
@triton.jit
def _apply_2q_pauli_rotation_gate(
    psi0_real, psi0_imag, psi1_real, psi1_imag, psi2_real, psi2_imag, psi3_real, psi3_imag, 
    U00_real, U00_imag, U03_real, U03_imag,
    U11_real, U11_imag, U12_real, U12_imag, 
    U21_real, U21_imag, U22_real, U22_imag, 
    U30_real, U30_imag, U33_real, U33_imag
):
    # psi0_new = U00 * psi0 + U03 * psi3
    psi0_new_real = _multiply_complex_numbers_real(U00_real, U00_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_real(U03_real, U03_imag, psi3_real, psi3_imag)
    psi0_new_imag = _multiply_complex_numbers_imag(U00_real, U00_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_imag(U03_real, U03_imag, psi3_real, psi3_imag)
    # psi1_new = U11 * psi1 + U12 * psi2
    psi1_new_real = _multiply_complex_numbers_real(U11_real, U11_imag, psi1_real, psi1_imag) + _multiply_complex_numbers_real(U12_real, U12_imag, psi2_real, psi2_imag)
    psi1_new_imag = _multiply_complex_numbers_imag(U11_real, U11_imag, psi1_real, psi1_imag) + _multiply_complex_numbers_imag(U12_real, U12_imag, psi2_real, psi2_imag)
    # psi2_new = U21 * psi1 + U22 * psi2
    psi2_new_real = _multiply_complex_numbers_real(U21_real, U21_imag, psi1_real, psi1_imag) + _multiply_complex_numbers_real(U22_real, U22_imag, psi2_real, psi2_imag)
    psi2_new_imag = _multiply_complex_numbers_imag(U21_real, U21_imag, psi1_real, psi1_imag) + _multiply_complex_numbers_imag(U22_real, U22_imag, psi2_real, psi2_imag)
    # psi3_new = U30 * psi0 + U33 * psi3
    psi3_new_real = _multiply_complex_numbers_real(U30_real, U30_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_real(U33_real, U33_imag, psi3_real, psi3_imag)
    psi3_new_imag = _multiply_complex_numbers_imag(U30_real, U30_imag, psi0_real, psi0_imag) + _multiply_complex_numbers_imag(U33_real, U33_imag, psi3_real, psi3_imag)
    return psi0_new_real, psi0_new_imag, psi1_new_real, psi1_new_imag, psi2_new_real, psi2_new_imag, psi3_new_real, psi3_new_imag

@triton.jit
def _apply_2q_diag_gate(
    psi0_real, psi0_imag, psi1_real, psi1_imag, psi2_real, psi2_imag, psi3_real, psi3_imag,
    U00_real, U00_imag, U11_real, U11_imag, U22_real, U22_imag, U33_real, U33_imag
):
    # psi0_new = U00 * psi0
    # (U00_real * psi0_real - U00_imag * psi0_imag)
    # (U00_real * psi0_imag + U00_imag * psi0_real)
    psi0_new_real = _multiply_complex_numbers_real(U00_real, U00_imag, psi0_real, psi0_imag)
    psi0_new_imag = _multiply_complex_numbers_imag(U00_real, U00_imag, psi0_real, psi0_imag)
    # psi1_new = U11 * psi1
    psi1_new_real = _multiply_complex_numbers_real(U11_real, U11_imag, psi1_real, psi1_imag)
    psi1_new_imag = _multiply_complex_numbers_imag(U11_real, U11_imag, psi1_real, psi1_imag)
    # psi2_new = U22 * psi2
    psi2_new_real = _multiply_complex_numbers_real(U22_real, U22_imag, psi2_real, psi2_imag)
    psi2_new_imag = _multiply_complex_numbers_imag(U22_real, U22_imag, psi2_real, psi2_imag)
    # psi3_new = U33 * psi3 
    psi3_new_real = _multiply_complex_numbers_real(U33_real, U33_imag, psi3_real, psi3_imag)
    psi3_new_imag = _multiply_complex_numbers_imag(U33_real, U33_imag, psi3_real, psi3_imag)
    return psi0_new_real, psi0_new_imag, psi1_new_real, psi1_new_imag, \
           psi2_new_real, psi2_new_imag, psi3_new_real, psi3_new_imag


@triton.jit
def _parity_jit(x):
    x = x ^ (x >> 32)
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x & 0xF # 下位4ビットだけを取り出す
    
    # 0x6996 = 0b0110100110010110
    lookup_table = tl.constexpr(0x6996)
    return (lookup_table >> x) & 1


@triton.jit
def _cal_exp_val_kernel(
    state_vec_ptr, # (batch_size, 2^n)
    output_exp_val, # (batch_size, )
    x_mask, 
    z_mask, 
    transforms_per_batch: tl.constexpr, # 2^n
    Y_COUNT_MOD4: tl.constexpr, # 最大で4つ 
    SWAP_AXIS: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr,
):
    if SWAP_AXIS:
        batch_idx = tl.program_id(axis=1) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=0).to(tl.int64)
    else:
        batch_idx = tl.program_id(axis=0) + tl.zeros( (BLOCK_SIZE,), dtype=tl.int64)
        pid = tl.program_id(axis=1).to(tl.int64)
    
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < transforms_per_batch

    in_batch_idx = offset.to(tl.int64)
    psi_ptr = state_vec_ptr + 2*in_batch_idx + 2 * transforms_per_batch * batch_idx
    psi_real = tl.load(psi_ptr, mask=mask, other=0.0)
    psi_imag = tl.load(psi_ptr + 1, mask=mask, other=0.0)
    bra_real = psi_real
    bra_imag = -psi_imag

    target_idx = in_batch_idx ^ x_mask
    ket_ptr = state_vec_ptr + 2*target_idx + 2 * transforms_per_batch * batch_idx
    ket_real = tl.load(ket_ptr, mask=mask, other=0.0)
    ket_imag = tl.load(ket_ptr + 1, mask=mask, other=0.0)

    # applying multi Z gates
    parity = _parity_jit(target_idx & z_mask)
    is_odd = parity == 1
    ket_real = tl.where(is_odd, -ket_real, ket_real)
    ket_imag = tl.where(is_odd, -ket_imag, ket_imag)
    # (multi X gates have already applied)
    if Y_COUNT_MOD4 == 0: # * 1
        pass
    elif Y_COUNT_MOD4 == 1: # * i
        # (a+bi)*i = -b+ai
        ket_real, ket_imag = -ket_imag, ket_real
    elif Y_COUNT_MOD4 == 2: # * -1
        ket_real = -ket_real
        ket_imag = -ket_imag
    elif Y_COUNT_MOD4 == 3: # * -i
        # (a+bi)*(-i) = b-ai
        ket_real, ket_imag = ket_imag, -ket_real
    
    elem_exp_val, _ = _multiply_complex_numbers(bra_real, bra_imag, ket_real, ket_imag) # real, imag
    block_exp_val = tl.sum(elem_exp_val, axis=0)
    tl.atomic_add(output_exp_val + batch_idx, block_exp_val, mask=(tl.arange(0, BLOCK_SIZE) == 0))

def calc_exp_val_triton(state_vec: torch.Tensor, n_qubits: int, x_mask: int, z_mask: int, y_count: int):
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<n_qubits

    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
    output_exp_val = torch.zeros((batch_size,), dtype=dtype, device=state_vec.device)

    state_vec_fp = state_vec_materialized.view(dtype)
    output_exp_val_fp = output_exp_val.view(dtype)

    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    block_size = 512
    warp_size = 16
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    _cal_exp_val_kernel[grid](
        state_vec_fp, 
        output_exp_val_fp, 
        x_mask, 
        z_mask, 
        transforms_per_batch=transforms_per_batch,
        Y_COUNT_MOD4=y_count&3, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size,
        num_warps=warp_size,
    )
    return output_exp_val


@triton.jit
def _cal_exp_val_bwd_kernel(
    state_vec_ptr, # (batch_size, 2^n)
    output_grad_in_ptr, 
    grad_out_ptr, # (batch_size, )
    x_mask, 
    z_mask, 
    transforms_per_batch: tl.constexpr, # 2^n
    Y_COUNT_MOD4: tl.constexpr, # 最大で4つ 
    SWAP_AXIS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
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
    # state_vec_dim = 1 << n_qubits

    target_idx = in_batch_idx ^ x_mask
    ket_ptr = state_vec_ptr + 2*target_idx + 2* transforms_per_batch * batch_idx
    ket_real = tl.load(ket_ptr, mask=mask, other=0.0)
    ket_imag = tl.load(ket_ptr + 1, mask=mask, other=0.0)

    # applying multi Z gates
    parity = _parity_jit(target_idx.to(tl.int64) & z_mask)
    is_odd = parity == 1
    ket_real = tl.where(is_odd, -ket_real, ket_real)
    ket_imag = tl.where(is_odd, -ket_imag, ket_imag)
    # (multi X gates have already applied)
    if Y_COUNT_MOD4 == 0: # * 1
        pass
    elif Y_COUNT_MOD4 == 1: # * i
        # (a+bi)*i = -b+ai
        ket_real, ket_imag = -ket_imag, ket_real
    elif Y_COUNT_MOD4 == 2: # * -1
        ket_real = -ket_real
        ket_imag = -ket_imag
    elif Y_COUNT_MOD4 == 3: # * -i
        # (a+bi)*(-i) = b-ai
        ket_real, ket_imag = ket_imag, -ket_real
    
    grad_out = tl.load(grad_out_ptr + batch_idx, mask=mask, other=0.0)
    ket_real = 2*grad_out*ket_real
    ket_imag = 2*grad_out*ket_imag
    
    idx = batch_idx * transforms_per_batch + in_batch_idx
    out_ptr = output_grad_in_ptr + 2 * idx
    
    tl.store(out_ptr, ket_real, mask=mask)
    tl.store(out_ptr + 1, ket_imag, mask=mask)

def calc_exp_val_bwd_triton(state_vec: torch.Tensor, grad_out: torch.Tensor, n_qubits: int, x_mask: int, z_mask: int, y_count: int):
    batch_size = state_vec.shape[0]
    transforms_per_batch = 1<<n_qubits
    
    state_vec_materialized = state_vec.resolve_conj()
    if state_vec.dtype==torch.complex64:
        dtype = torch.float32
    elif state_vec.dtype==torch.complex128:
        dtype = torch.float64
    output_grad_in = torch.empty_like(state_vec)

    state_vec_fp = state_vec_materialized.contiguous().view(dtype)
    output_grad_in_fp = output_grad_in.view(dtype)
    grad_out_fp = grad_out.contiguous().view(dtype)
    
    # block_size, warp_size = get_block_and_warp_size(n_qubits)
    block_size = 1024
    warp_size = 16
    flag_swap_axis = False if n_qubits<=15 else True
    if flag_swap_axis:
        grid = lambda meta: (triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), batch_size, ) # 2d grid
    else:
        grid = lambda meta: (batch_size, triton.cdiv(transforms_per_batch, meta['BLOCK_SIZE']), ) # 2d grid
    _cal_exp_val_bwd_kernel[grid](
        state_vec_fp,
        output_grad_in_fp, 
        grad_out_fp, 
        x_mask, 
        z_mask, 
        transforms_per_batch=transforms_per_batch,
        Y_COUNT_MOD4=y_count&3, 
        SWAP_AXIS=flag_swap_axis,
        BLOCK_SIZE=block_size,
        num_warps=warp_size,
    )
    return output_grad_in

