import torch
from torch import Tensor
from torch.autograd import Function
from triton_qml.utils_kernel import calc_exp_val_triton, calc_exp_val_bwd_triton

GATE_BASE_ID = {
    'rx': 0, 'ry': 1, 'rz': 2,
    'rxx': 6, 'ryy': 7, 'rzz': 8,
    'crx': 12, 'cry': 13, 'crz': 14, 'cp': 18, 
    'x': 100, 'y': 101, 'z': 102, 's': 103, 'sdag': 104, 
    't': 105, 'tdag': 106, 'h': 107, 'sqrtx': 108, 'sqrtxdag': 109, 
    'cnot': 120, 'cx': 120, 'cz': 122, 'swap': 123,
    'ccx': 130
}

def compile_gate_sequence(gate_names_list, control_and_target_qubit_list, gate_params, sorted_fused_qubit_indices, dtype, device):
    """
    ユーザーが指定したゲートシーケンスを、Tritonカーネル用のgate_id_listと、
    整列済みのパラメータリスト(theta_list)に変換する。
    """
    gate_id_list = []
    theta_list = []
    theta_itr = 0
    assert len(gate_names_list)==len(control_and_target_qubit_list)
    for name, targets in zip(gate_names_list, control_and_target_qubit_list):
        base_op = GATE_BASE_ID[name]
        if isinstance(targets, int):
            targets = [targets]

        # グローバルインデックスをローカルインデックス(0, 1, 2...)に変換
        # local indexは 
        # target と control のwire の何番目がtargetやcontrolになるのかを表す
        local_targets = [sorted_fused_qubit_indices.index(t) for t in targets]

        # 下位 8ビット (0~255): ゲートの基本種類（例: Rx=0, H=100, CX=120)
        # 真ん中の 8ビット: ターゲット量子ビットのローカルインデックス (0, 1, 2, 3...) 
        # 上位 8ビット: コントロール量子ビットのローカルインデックス
        if len(local_targets) == 1:
            gate_id = base_op | (local_targets[0] << 8)
        elif len(local_targets) == 2:
            gate_id = base_op | (local_targets[0] << 8) | (local_targets[1] << 16)
        elif len(local_targets) == 3:
            gate_id = base_op | (local_targets[0] << 8) | (local_targets[1] << 16) | (local_targets[2]<<24)
        gate_id_list.append(gate_id)

        if base_op >= 100: # constant gate
            tmp_theta = torch.zeros(1, dtype=dtype, device=device) # dummy variable
            theta_list.append(tmp_theta)
        else:
            theta_list.append(gate_params[theta_itr])
            theta_itr += 1

    return gate_id_list, theta_list


def get_block_and_warp_size(n_qubits):
    block_size = 1024
    warp_size = 4 if n_qubits<=10 else 16
    return block_size, warp_size

def _get_complex_dtype(tensor: Tensor) -> torch.dtype:
    """入力テンソルの実数dtypeに基づいて、対応する複素数dtypeを返す"""
    if tensor.dtype == torch.float32:
        return torch.complex64
    elif tensor.dtype == torch.float64:
        return torch.complex128
    else:
        # 既に複素数の場合など
        return tensor.dtype

def save_state_for_backward(ctx, state_vec, *other_tensors, memory_save_mode: bool):
    """
    autograd.Functionのbackwardで使うために、メモリ節約戦略に応じてテンソルを保存する。

    Args:
        ctx: autograd.Functionのコンテキストオブジェクト。
        state_vec (torch.Tensor): メモリ節約の対象となる state_vector。
        *other_tensors: state_vec以外に保存するテンソル (U, thetaなど)。これらは変換されない。
        memory_save_mode (bool): メモリ節約モードが有効かどうかのフラグ。
    """
    ctx.memory_save_activated = False

    if memory_save_mode and state_vec.dtype == torch.complex64:
        # float32 -> bfloat16 で保存
        state_vec_to_save = torch.view_as_real(state_vec).to(torch.bfloat16)
        ctx.saved_dtype = torch.bfloat16
        ctx.memory_save_activated = True
    elif memory_save_mode and state_vec.dtype == torch.complex128:
        # float64 -> float32 で保存
        state_vec_to_save = state_vec.to(torch.complex64)
        ctx.saved_dtype = torch.complex64
        ctx.memory_save_activated = True
    else:
        state_vec_to_save = state_vec

    ctx.save_for_backward(state_vec_to_save, *other_tensors)

def load_state_from_backward(ctx):
    """
    save_state_for_backwardで保存されたテンソルを、元のデータ型に復元して読み込む。

    Args:
        ctx: autograd.Functionのコンテキストオブジェクト。

    Returns:
        Tuple[torch.Tensor, ...]: 復元された (state_vec, *other_tensors)。
    """
    saved_tensors = ctx.saved_tensors
    state_vec_saved = saved_tensors[0]
    other_tensors = saved_tensors[1:]

    if ctx.memory_save_activated and ctx.saved_dtype == torch.bfloat16:
        # bfloat16 -> float32 -> complex64 に復元
        state_vec = torch.view_as_complex(state_vec_saved.to(torch.float32))
    elif ctx.memory_save_activated and ctx.saved_dtype == torch.complex64:
        # complex64 -> complex128 に復元
        state_vec = state_vec_saved.to(torch.complex128)
    else:
        state_vec = state_vec_saved
    return state_vec, *other_tensors


class TritonCalExpValAutograd(Function):
    @staticmethod
    def forward(ctx, state_vec, x_mask: int, z_mask: int, y_count: int, n_qubits: int, memory_save_mode: bool):
        ctx.x_mask = x_mask
        ctx.z_mask = z_mask
        ctx.n_qubits = n_qubits
        ctx.y_count = y_count
        save_state_for_backward(ctx, state_vec, memory_save_mode=memory_save_mode)

        ret = calc_exp_val_triton(state_vec, n_qubits, x_mask, z_mask, y_count)
        return ret

    @staticmethod
    def backward(ctx, grad_output):
        x_mask = ctx.x_mask
        z_mask = ctx.z_mask
        n_qubits = ctx.n_qubits
        y_count = ctx.y_count
        state_vec, = load_state_from_backward(ctx)

        grad_state_vec = calc_exp_val_bwd_triton(state_vec, grad_output, n_qubits, x_mask, z_mask, y_count)
        return grad_state_vec, None, None, None, None, None
