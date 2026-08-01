import torch
from torch import Tensor
import torch.nn as nn
import warnings
from triton_qml.gate_triton_autograd import TritonSingleQubitRotationGateAutograd, TritonGateAutogradRz
from triton_qml.gate_triton_autograd import GATE_MATRIX_BUILDERS, GATE_DERIVATIVES, _create_Rz_matrix
from triton_qml.constant_gate_triton_autograd import (
    TritonGateAutogradConstantDense, TritonGateAutogradDiagonalConstant,
    TritonGateAutogradMultiX, TritonGateAutogradMultiY, TritonGateAutogradMultiZ,
    TritonGateAutogradCZ, TritonGateAutogradCNOT, TritonGateAutogradSWAP, TritonGateAutogradCCX
)
from triton_qml.fusion_gate_triton_autograd import (
    NConsecutive1QPauliRotationGatesAutograd, 
    NConsecutive1Q2QPauliRotationGatesAutograd, 
    FusedOneQubitBlockAutograd, FusedCZLayerAutograd, FusedCNOTLayerAutograd, 
    FusedTwoQubitBlockAutograd, FusedThreeQubitBlockAutograd, FusedFourQubitBlockAutograd
)
from triton_qml.utils_autograd import TritonCalExpValAutograd, GATE_BASE_ID, compile_gate_sequence

class QuantumSimulatorBase(nn.Module):
    def __init__(self, n_qubits: int, device: str = 'cuda:0', dtype_str: str = 'float32'):
        super().__init__()
        self.n_qubits = n_qubits
        self.device = device
        if dtype_str == 'float32' or dtype_str=='complex64':
            self.complex_dtype = torch.complex64
            self.expected_dtype = torch.float32
        elif dtype_str == 'float64' or dtype_str=='complex128':
            self.complex_dtype = torch.complex128
            self.expected_dtype = torch.float64
        else:
            raise ValueError(f"Unsupported dtype_str: {dtype_str}. Choose 'float32' or 'float64'.")
        
        self.register_buffer('PAULI_X', torch.tensor([[0, 1], [1, 0]], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('PAULI_Y', torch.tensor([[0, -1j], [1j, 0]], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('PAULI_Z', torch.tensor([[1, 0], [0, -1]], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('H_mat', (1.0 / (2**0.5)) * torch.tensor([[1, 1], [1, -1]], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('sqrtX_mat', 0.5 * torch.tensor([[1+1j, 1-1j], [1-1j, 1+1j]], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('sqrtY_mat', (1.0 / (2**0.5)) * torch.tensor([[1, -1], [1, 1]], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('S_mat_vec', torch.tensor([1, 1j], dtype=self.complex_dtype, device=self.device))
        self.register_buffer('T_mat_vec', torch.tensor([1, torch.exp(torch.tensor(1j * torch.pi / 4))], dtype=self.complex_dtype, device=self.device))

    # single qubit gate
    def _functional_apply_gate(self, state_vec: Tensor, U: Tensor, target_qubit: int) -> Tensor:
        batch_size = state_vec.shape[0]
        shape = (batch_size, 2**(self.n_qubits - 1 - target_qubit), 2, 2**target_qubit)
        state_reshaped = state_vec.view(shape)
        einsum_str = 'baic,ji->bajc' if U.ndim == 2 else 'baic,bji->bajc'
        state_out_reshaped = torch.einsum(einsum_str, state_reshaped, U)        
        return state_out_reshaped.reshape(batch_size, 2**self.n_qubits)
    # single qubit diagonal gate
    def _functional_apply_diagonal_gate(self, state_vec: Tensor, diag_U_vec: Tensor, target_qubit: int) -> Tensor:
        batch_size = state_vec.shape[0]
        shape = (batch_size, 2**(self.n_qubits - 1 - target_qubit), 2, 2**target_qubit)
        state_reshaped = state_vec.view(shape)
        einsum_str = 'baic,i->baic' if diag_U_vec.ndim == 1 else 'baic,bi->baic'
        state_out_reshaped = torch.einsum(einsum_str, state_reshaped, diag_U_vec)
        return state_out_reshaped.reshape(batch_size, 2**self.n_qubits)

    def _functional_apply_2q_gate(self, state_vec: Tensor, U: Tensor, t1: int, t2: int) -> Tensor:
        batch_size = state_vec.shape[0]
        # shape: (batch_size, 2, 2, ..., 2)
        state_reshaped = state_vec.view([batch_size] + [2] * self.n_qubits)
        # state_reshaped の左端にbatch次元があるため、n_qubits - t になる
        # (最下位ビットに対応する次元は state_reshapedのn_qubits番目)
        dim_t1 = self.n_qubits - t1
        dim_t2 = self.n_qubits - t2
        # 3. ターゲット次元を一番後ろ (-1, -2) に移動させる
        state_moved = torch.movedim(state_reshaped, (dim_t2, dim_t1), (-2, -1))
        if U.ndim == 2:
            U_reshaped = U.view(2, 2, 2, 2)  # (out_t2, out_t1, in_t2, in_t1) = (z, w, x, y)
            state_out = torch.einsum('b...xy, zwxy -> b...zw', state_moved, U_reshaped)
        else:
            U_reshaped = U.view(batch_size, 2, 2, 2, 2)
            state_out = torch.einsum('b...xy, bzwxy -> b...zw', state_moved, U_reshaped)                
        # 3. t1, t2 を元の位置に戻す
        state_out = torch.movedim(state_out, (-2, -1), (dim_t2, dim_t1))
        return state_out.reshape(batch_size, 2**self.n_qubits)

    def _functional_apply_2q_diagonal_gate(self, state_vec: Tensor, diag_U_vec: Tensor, t1: int, t2: int) -> Tensor:
        batch_size = state_vec.shape[0]
        state_reshaped = state_vec.view([batch_size] + [2] * self.n_qubits)
        dim_t1 = self.n_qubits - t1
        dim_t2 = self.n_qubits - t2
        state_moved = torch.movedim(state_reshaped, (dim_t2, dim_t1), (-2, -1))
        if diag_U_vec.ndim == 1:
            diag_reshaped = diag_U_vec.view(2, 2)
            state_out = torch.einsum('b...xy, xy -> b...xy', state_moved, diag_reshaped)
        else:
            diag_reshaped = diag_U_vec.view(batch_size, 2, 2)
            state_out = torch.einsum('b...xy, bxy -> b...xy', state_moved, diag_reshaped)
        state_out = torch.movedim(state_out, (-2, -1), (dim_t2, dim_t1))
        return state_out.reshape(batch_size, 2**self.n_qubits)

    def _functional_apply_controlled_gate(self, state_vec: Tensor, U: Tensor, control: int, target: int) -> Tensor:
        batch_size = state_vec.shape[0]
        state_reshaped = state_vec.view([batch_size] + [2] * self.n_qubits)
        dim_c = self.n_qubits - control
        dim_t = self.n_qubits - target
        state_moved = torch.movedim(state_reshaped, (dim_c, dim_t), (-2, -1))
        # state_moved の shape: (batch_size, ..., 2(control), 2(target))
        state_0 = state_moved[..., 0, :]
        if U.ndim == 2:
            state_1 = torch.einsum('b...y, zy -> b...z', state_moved[..., 1, :], U)
        else:
            state_1 = torch.einsum('b...y, bzy -> b...z', state_moved[..., 1, :], U)
        state_out = torch.stack([state_0, state_1], dim=-2)
        state_out = torch.movedim(state_out, (-2, -1), (dim_c, dim_t))
        return state_out.reshape(batch_size, 2**self.n_qubits)

    def _functional_apply_controlled_diagonal_gate(self, state_vec: Tensor, diag_U_vec: Tensor, control: int, target: int) -> Tensor:
        batch_size = state_vec.shape[0]
        state_reshaped = state_vec.view([batch_size] + [2] * self.n_qubits)
        dim_c = self.n_qubits - control
        dim_t = self.n_qubits - target
        state_moved = torch.movedim(state_reshaped, (dim_c, dim_t), (-2, -1))
        state_0 = state_moved[..., 0, :]        
        if diag_U_vec.ndim == 1:
            state_1 = torch.einsum('b...y, y -> b...y', state_moved[..., 1, :], diag_U_vec)
        else:
            state_1 = torch.einsum('b...y, by -> b...y', state_moved[..., 1, :], diag_U_vec)
        state_out = torch.stack([state_0, state_1], dim=-2)
        state_out = torch.movedim(state_out, (-2, -1), (dim_c, dim_t))
        return state_out.reshape(batch_size, 2**self.n_qubits)

    def _validate_and_cast_theta(self, theta: Tensor, gate_name: str) -> Tensor:
        """
        回転角thetaを検証し、必要であればキャストするヘルパー関数。
        """
        # 1. 複素数が渡された場合はエラーを発生させる (最も重要なチェック)
        if theta.is_complex():
            raise TypeError(
                f"Rotation angle 'theta' for {gate_name} must be a real-valued tensor, "
                f"but received a complex tensor with dtype {theta.dtype}."
            )

        # 2. シミュレータの精度と異なる実数型が渡された場合は、警告付きでキャストする
        if theta.dtype != self.expected_dtype:
            warnings.warn(
                f"Casting 'theta' for {gate_name} from {theta.dtype} to {self.expected_dtype} "
                f"to match the simulator's precision. "
                f"To avoid this warning, please provide tensors with the correct dtype.",
                UserWarning
            )
            return theta.to(self.expected_dtype)
            
        return theta

class PyTorchBackend:
    """PyTorchのeinsumを使った、従来のエンジン"""
    def __init__(self, simulator_base: QuantumSimulatorBase):
        self.sim = simulator_base

    def calc_parity_tensor(self, x: Tensor) -> Tensor:
        """
        PyTorchテンソルに対して、要素ごとのパリティ (0 or 1) を計算する。
        入力テンソルは整数型である必要がある。
        """
        assert x.dtype in [torch.int32, torch.int64], "Input tensor must be of integer type"
        
        if x.dtype == torch.int64:
            x = x ^ (x >> 32)
        x = x ^ (x >> 16)
        x = x ^ (x >> 8)
        x = x ^ (x >> 4)
        
        x = x & 0xF
        lookup_table = 0x6996
        return (lookup_table >> x) & 1
        
    def apply_diagonal_constant_gate(self, state_vec, diag_vec, target_qubit):
        return self.sim._functional_apply_diagonal_gate(state_vec, diag_vec, target_qubit)

    def apply_H_gate(self, state_vec, target_qubit):
        return self.sim._functional_apply_gate(state_vec, self.sim.H_mat, target_qubit)

    def apply_X_gate(self, state_vec, target_qubit):
        return self.sim._functional_apply_gate(state_vec, self.sim.PAULI_X, target_qubit)

    def apply_sqrtX_gate(self, state_vec, target_qubit):
        return self.sim._functional_apply_gate(state_vec, self.sim.sqrtX_mat, target_qubit)

    def apply_sqrtXdag_gate(self, state_vec, target_qubit): # sqrtX_mat.conj = sqrtX_mat.conj.T
        return self.sim._functional_apply_gate(state_vec, self.sim.sqrtX_mat.conj().resolve_conj(), target_qubit)

    def _apply_multi_X_from_mask(self, state_vec, x_mask):
        n_qubits = self.sim.n_qubits
        source_indices = torch.arange(2**n_qubits, device=state_vec.device)
        target_indices = source_indices ^ x_mask
        output_vec = state_vec[:, target_indices]
        return output_vec
    
    def apply_multi_X_gate(self, state_vec, target_qubit_list):
        x_mask = 0
        for target_qubit in target_qubit_list:
            x_mask |= 1<< target_qubit
        return self._apply_multi_X_from_mask(state_vec, x_mask)

    def apply_Y_gate(self, state_vec, target_qubit):
        return self.sim._functional_apply_gate(state_vec, self.sim.PAULI_Y, target_qubit)

    def apply_sqrtY_gate(self, state_vec, target_qubit):
        return self.sim._functional_apply_gate(state_vec, self.sim.sqrtY_mat, target_qubit)
    
    def _apply_multi_Y_from_mask(self, state_vec, y_mask):
        y_count = bin(y_mask).count("1")
        state_vec = self._apply_multi_Z_from_mask(state_vec, y_mask)
        state_vec = self._apply_multi_X_from_mask(state_vec, y_mask)
        state_vec *= (1.j)**y_count
        return state_vec
    
    def apply_multi_Y_gate(self, state_vec, target_qubit_list):
        y_mask = 0
        for target_qubit in target_qubit_list:
            y_mask |= (1<<target_qubit)
        return self._apply_multi_Y_from_mask(state_vec, y_mask)
    
    def apply_Z_gate(self, state_vec, target_qubit):
        diag_vec = torch.tensor([1, -1], dtype=self.sim.complex_dtype, device=state_vec.device)
        return self.sim._functional_apply_diagonal_gate(state_vec, diag_vec, target_qubit)

    def apply_S_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.S_mat_vec, target_qubit)

    def apply_Sdag_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.S_mat_vec.conj().resolve_conj(), target_qubit)

    def apply_T_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.T_mat_vec, target_qubit)

    def apply_Tdag_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.T_mat_vec.conj().resolve_conj(), target_qubit)

    def _apply_multi_Z_from_mask(self, state_vec, z_mask):
        indices = torch.arange(2**self.sim.n_qubits, device=state_vec.device, dtype=torch.int64)
        parity = self.calc_parity_tensor(indices & z_mask)
        phase = 1.0 - 2.0 * parity.to(state_vec.dtype)
        return state_vec * phase
    
    def apply_multi_Z_gate(self, state_vec, target_qubit_list):
        z_mask = 0
        for target_qubit in target_qubit_list:
            z_mask |= 1<<target_qubit
        return self._apply_multi_Z_from_mask(state_vec, z_mask)

    def apply_rx_gate(self, state_vec, theta, target_qubit):
        Rx_mat = GATE_MATRIX_BUILDERS['rx'](theta)
        return self.sim._functional_apply_gate(state_vec, Rx_mat, target_qubit)

    def apply_ry_gate(self, state_vec, theta, target_qubit):
        Ry_mat = GATE_MATRIX_BUILDERS['ry'](theta)
        return self.sim._functional_apply_gate(state_vec, Ry_mat, target_qubit)

    def apply_rz_gate(self, state_vec, theta, target_qubit):
        # theta = theta.to(self.sim.complex_dtype)
        diag0 = torch.exp(-0.5j * theta)
        diag1 = torch.exp(0.5j * theta)
        diag_vec = torch.stack([diag0, diag1], dim=-1)
        return self.sim._functional_apply_diagonal_gate(state_vec, diag_vec, target_qubit)

    def apply_rxx_gate(self, state_vec, theta, target_qubit_1, target_qubit_2):
        Rxx_mat = GATE_MATRIX_BUILDERS['rxx'](theta)
        return self.sim._functional_apply_2q_gate(state_vec, Rxx_mat, target_qubit_1, target_qubit_2)

    def apply_ryy_gate(self, state_vec, theta, target_qubit_1, target_qubit_2):
        Ryy_mat = GATE_MATRIX_BUILDERS['ryy'](theta)
        return self.sim._functional_apply_2q_gate(state_vec, Ryy_mat, target_qubit_1, target_qubit_2)

    def apply_rzz_gate(self, state_vec, theta, target_qubit_1, target_qubit_2):
        diag_minus = torch.exp(-0.5j * theta)
        diag_plus = torch.exp(0.5j * theta)
        diag_vec = torch.stack([diag_minus, diag_plus, diag_plus, diag_minus], dim=-1)
        return self.sim._functional_apply_2q_diagonal_gate(state_vec, diag_vec, target_qubit_1, target_qubit_2)

    def apply_crx_gate(self, state_vec, theta, control_qubit, target_qubit):
        Rx_mat = GATE_MATRIX_BUILDERS['rx'](theta)
        return self.sim._functional_apply_controlled_gate(state_vec, Rx_mat, control_qubit, target_qubit)

    def apply_cry_gate(self, state_vec, theta, control_qubit, target_qubit):
        Ry_mat = GATE_MATRIX_BUILDERS['ry'](theta)
        return self.sim._functional_apply_controlled_gate(state_vec, Ry_mat, control_qubit, target_qubit)

    def apply_crz_gate(self, state_vec, theta, control_qubit, target_qubit):
        diag0 = torch.exp(-0.5j * theta)
        diag1 = torch.exp(0.5j * theta)
        diag_vec = torch.stack([diag0, diag1], dim=-1)
        return self.sim._functional_apply_controlled_diagonal_gate(state_vec, diag_vec, control_qubit, target_qubit)

    def apply_cz_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        all_indices = torch.arange(2**self.sim.n_qubits, device=self.sim.device)
        cz_mask = (1 << control_qubit) | (1 << target_qubit)
        mask_to_flip = (all_indices & cz_mask) == cz_mask
        phase = torch.ones(2**self.sim.n_qubits, dtype=state_vec.dtype, device=state_vec.device)
        phase[mask_to_flip] = -1.0
        return state_vec * phase

    def apply_cnot_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        indices = torch.arange(2**self.sim.n_qubits, device=self.sim.device)
        control_mask = 1 << control_qubit
        control_on_indices = indices[(indices & control_mask) != 0]
        
        target_mask = 1 << target_qubit
        target_swap_indices = control_on_indices ^ target_mask
        
        output_vec = state_vec.clone()
        output_vec[:, control_on_indices] = state_vec[:, target_swap_indices]
        output_vec[:, target_swap_indices] = state_vec[:, control_on_indices]
        return output_vec

    def apply_swap_gate(self, state_vec: Tensor, target_qubit1: int, target_qubit2: int):
        #state_vec = self.apply_cnot_gate(state_vec, target_qubit1, target_qubit2)
        #state_vec = self.apply_cnot_gate(state_vec, target_qubit2, target_qubit1)
        #state_vec = self.apply_cnot_gate(state_vec, target_qubit1, target_qubit2)
        n_qubits = self.sim.n_qubits
        all_indices = torch.arange(2**n_qubits, device=state_vec.device)
        bit1 = (all_indices >> target_qubit1) & 1
        bit2 = (all_indices >> target_qubit2) & 1        
        indices_to_swap_mask = (bit1 != bit2)
        source_indices = all_indices[indices_to_swap_mask]
        # bit1が0でbit2が1のインデックスだけを選ぶことで、重複を防ぐ
        unique_source_indices = source_indices[(source_indices >> target_qubit1) & 1 == 0]

        swap_mask = (1 << target_qubit1) | (1 << target_qubit2)
        target_indices = unique_source_indices ^ swap_mask

        output_vec = state_vec.clone()
        output_vec[:, unique_source_indices] = state_vec[:, target_indices]
        output_vec[:, target_indices] = state_vec[:, unique_source_indices]        
        return output_vec
        # return state_vec

    def apply_cp_gate(self, state_vec: Tensor, theta: Tensor, control_qubit: int, target_qubit: int):
        all_indices = torch.arange(2**self.sim.n_qubits, device=self.sim.device)
        ct_mask = (1 << control_qubit) | (1 << target_qubit)
        mask_to_flip = (all_indices & ct_mask) == ct_mask
        theta_exp = torch.exp(1.j*theta)
        if theta_exp.dim() < state_vec.dim():
            theta_exp = theta_exp.unsqueeze(-1)
        output_vec = state_vec.clone()
        output_vec[:,mask_to_flip] = state_vec[:,mask_to_flip] * theta_exp
        return output_vec

    def apply_ccx_gate(self, state_vec: Tensor, control_qubit1: int, control_qubit2: int, target_qubit: int):
        indices = torch.arange(2**self.sim.n_qubits, device=self.sim.device)
        control_mask = (1 << control_qubit1) | (1<<control_qubit2)
        control_on_indices = indices[(indices & control_mask) == control_mask]
        
        target_mask = 1 << target_qubit
        target_swap_indices = control_on_indices ^ target_mask
        
        output_vec = state_vec.clone()
        output_vec[:, control_on_indices] = state_vec[:, target_swap_indices]
        output_vec[:, target_swap_indices] = state_vec[:, control_on_indices]
        return output_vec

    # def apply_fused_cz_gate(self, state_vec, control_list, target_list):
    #     for c, t in zip(control_list, target_list):
    #         state_vec = self.apply_cz_gate(state_vec, c, t)
    #     return state_vec

    def apply_fused_cz_gate(self, state_vec: Tensor, control_target_list: list[list[int]]):
        for list_i in control_target_list:
            state_vec = self.apply_cz_gate(state_vec, list_i[0], list_i[1])
        return state_vec
    
    def apply_fused_cnot_gate(self, state_vec, control_list, target_list):
        for c, t in zip(control_list, target_list):
            state_vec = self.apply_cnot_gate(state_vec, c, t)
        return state_vec
    
    def apply_single_qubit_pauli_rotation_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit: int, gate_params_list) -> Tensor:
        assert len(gate_name_list)==len(gate_params_list)
        gate_dict = {'rx': self.apply_rx_gate, 'ry': self.apply_ry_gate, 'rz': self.apply_rz_gate}
        for gate_name, gate_param in zip(gate_name_list, gate_params_list):
            state_vec = gate_dict[gate_name](state_vec, gate_param, target_qubit)
        return state_vec

    '''
    def apply_single_qubit_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit: int, gate_params_list) -> Tensor:
        variational_1q_gates = ['rx', 'ry', 'rz']
        # constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        single_qubit_gate_dict = {'rx': self.apply_rx_gate, 'ry': self.apply_ry_gate, 'rz': self.apply_rz_gate,
                     'x': self.apply_X_gate, 'y': self.apply_Y_gate, 'z': self.apply_Z_gate,
                     's': self.apply_S_gate, 'sdag': self.apply_Sdag_gate, 
                     't': self.apply_T_gate, 'tdag': self.apply_Tdag_gate, 'h': self.apply_H_gate,
                     'sqrtx': self.apply_sqrtX_gate, 'sqrtxdag': self.apply_sqrtXdag_gate}
        v_gate_itr = 0
        for gate_name in gate_name_list:
            if gate_name in variational_1q_gates:
                gate_param = gate_params_list[v_gate_itr]
                v_gate_itr +=1
                state_vec = single_qubit_gate_dict[gate_name](state_vec, gate_param, target_qubit)
            else:
                state_vec = single_qubit_gate_dict[gate_name](state_vec, target_qubit)
        return state_vec
    '''
    def apply_1q2q_pauli_rotation_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit_list: list[int | list[int]], gate_params_list) -> Tensor:
        assert len(gate_name_list)==len(gate_params_list)
        gate_dict = {'rx': self.apply_rx_gate, 'ry': self.apply_ry_gate, 'rz': self.apply_rz_gate,
                     'rxx': self.apply_rxx_gate, 'ryy': self.apply_ryy_gate, 'rzz': self.apply_rzz_gate}
        # print(len(gate_name_list), len(gate_params_list), len(target_qubit_list))
        for gate_name, gate_param, targets in zip(gate_name_list, gate_params_list, target_qubit_list):
            if isinstance(targets, int):
                targets = [targets]
            state_vec = gate_dict[gate_name](state_vec, gate_param, *targets)
        return state_vec

    def apply_fused_gates(self, state_vec: Tensor, gate_name_list: list[str],
                                        control_and_target_qubit_list: list[int | list[int]], gate_params_list) -> torch.Tensor:
        constant_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag',
                          'cnot', 'cz', 'swap', 'cx', 'ccx']
        gate_dict = {'rx': self.apply_rx_gate, 'ry': self.apply_ry_gate, 'rz': self.apply_rz_gate,
                     'rxx': self.apply_rxx_gate, 'ryy': self.apply_ryy_gate, 'rzz': self.apply_rzz_gate, 
                     'crx': self.apply_crx_gate, 'cry': self.apply_cry_gate, 'crz': self.apply_crz_gate, 'cp': self.apply_cp_gate, 
                     'x': self.apply_X_gate, 'y': self.apply_Y_gate, 'z': self.apply_Z_gate, 's': self.apply_S_gate, 'sdag': self.apply_Sdag_gate, 
                     't': self.apply_T_gate, 'tdag': self.apply_Tdag_gate, 'h': self.apply_H_gate, 'sqrtx': self.apply_sqrtX_gate, 'sqrtxdag': self.apply_sqrtXdag_gate, 
                     'cnot': self.apply_cnot_gate, 'cz': self.apply_cz_gate, 'swap': self.apply_swap_gate, 
                     'cx': self.apply_cnot_gate, 'ccx': self.apply_ccx_gate}

        param_iter = 0
        for gate_name, control_and_targets in zip(gate_name_list, control_and_target_qubit_list):
            if isinstance(control_and_targets, int):
                control_and_targets = [control_and_targets]
            if gate_name in constant_gates:
                state_vec = gate_dict[gate_name](state_vec, *control_and_targets)
            else:
                gate_param = gate_params_list[param_iter]
                state_vec = gate_dict[gate_name](state_vec, gate_param, *control_and_targets)
                param_iter += 1
        return state_vec

    def apply_single_qubit_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit: int, gate_params_list) -> Tensor:
        n_gates = len(gate_name_list)
        target_qubit_list = [target_qubit]*n_gates
        return self.apply_fused_gates(state_vec, gate_name_list, target_qubit_list, gate_params_list)
            
    def apply_fused_two_qubit_block(self, state_vec: Tensor, gate_name_list: list[str],
                                        control_and_target_qubit_list: list[int | list[int]], gate_params_list) -> torch.Tensor:
        return self.apply_fused_gates(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)

    def apply_fused_three_qubit_block(self, state_vec: Tensor, gate_name_list: list[str],
                                        control_and_target_qubit_list: list[int | list[int]], gate_params_list) -> torch.Tensor:
        return self.apply_fused_gates(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)
    
    def apply_fused_four_qubit_block(self, state_vec: Tensor, gate_name_list: list[str],
                                        control_and_target_qubit_list: list[int | list[int]], gate_params_list) -> torch.Tensor:
        return self.apply_fused_gates(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)
    
    def calc_exp_val(self, state_vec: Tensor, x_mask: int, z_mask: int, y_count: int) -> Tensor:
        state2 = state_vec.clone() 
        if z_mask > 0:
            state2 = self._apply_multi_Z_from_mask(state2, z_mask)
        if x_mask > 0:
            state2 = self._apply_multi_X_from_mask(state2, x_mask)
        if y_count>0:
            state2 = state2 * (1j ** y_count)
        exp_val = torch.einsum("bi,bi->b", state_vec.conj(), state2).real
        return exp_val

class TritonBackend:
    def __init__(self, simulator_base: QuantumSimulatorBase, memory_save_mode):
        self.sim = simulator_base
        self.memory_save_mode = memory_save_mode

    def apply_H_gate(self, state_vec, target_qubit):
        return TritonGateAutogradConstantDense.apply(state_vec, self.sim.H_mat, self.sim.n_qubits, target_qubit)

    def apply_sqrtX_gate(self, state_vec, target_qubit):
        return TritonGateAutogradConstantDense.apply(state_vec, self.sim.sqrtX_mat, self.sim.n_qubits, target_qubit)

    def apply_sqrtXdag_gate(self, state_vec, target_qubit):
        return TritonGateAutogradConstantDense.apply(state_vec, self.sim.sqrtX_mat.conj().resolve_conj(), self.sim.n_qubits, target_qubit)

    def apply_X_gate(self, state_vec, target_qubit):
        x_mask = 1<<target_qubit
        return TritonGateAutogradMultiX.apply(state_vec, x_mask, self.sim.n_qubits)

    def _apply_multi_X_from_mask(self, state_vec, x_mask):
        return TritonGateAutogradMultiX.apply(state_vec, x_mask, self.sim.n_qubits)
    
    def apply_multi_X_gate(self, state_vec, target_qubit_list):
        x_mask = 0
        for target_qubit in target_qubit_list:
            x_mask |= 1<<target_qubit
        return self._apply_multi_X_from_mask(state_vec, x_mask)

    def apply_Y_gate(self, state_vec, target_qubit):
        y_mask = 1<<target_qubit
        return TritonGateAutogradMultiY.apply(state_vec, y_mask, self.sim.n_qubits)

    def apply_sqrtY_gate(self, state_vec, target_qubit):
        return TritonGateAutogradConstantDense.apply(state_vec, self.sim.sqrtY_mat, self.sim.n_qubits, target_qubit)

    def _apply_multi_Y_from_mask(self, state_vec, y_mask):
        return TritonGateAutogradMultiY.apply(state_vec, y_mask, self.sim.n_qubits)

    def apply_multi_Y_gate(self, state_vec, target_qubit_list):
        y_mask = 0
        for target_qubit in target_qubit_list:
            y_mask |= 1<<target_qubit
        # return TritonGateAutogradMultiY.apply(state_vec, y_mask, self.sim.n_qubits)
        return self._apply_multi_Y_from_mask(state_vec, y_mask)

    def apply_Z_gate(self, state_vec, target_qubit):
        z_mask = 1<<target_qubit
        return TritonGateAutogradMultiZ.apply(state_vec, z_mask, self.sim.n_qubits)

    def apply_S_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.S_mat_vec, target_qubit)

    def apply_Sdag_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.S_mat_vec.conj().resolve_conj(), target_qubit)

    def apply_T_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.T_mat_vec, target_qubit)

    def apply_Tdag_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.T_mat_vec.conj().resolve_conj(), target_qubit)

    def _apply_multi_Z_from_mask(self, state_vec, z_mask):
        return TritonGateAutogradMultiZ.apply(state_vec, z_mask, self.sim.n_qubits)

    def apply_multi_Z_gate(self, state_vec, target_qubit_list):
        z_mask = 0
        for target_qubit in target_qubit_list:
            z_mask |= 1<<target_qubit
        return self._apply_multi_Z_from_mask(state_vec, z_mask)

    def apply_diagonal_constant_gate(self, state_vec, diag_vec, target_qubit):
        return TritonGateAutogradDiagonalConstant.apply(state_vec, diag_vec, self.sim.n_qubits, target_qubit)
    
    def apply_rx_gate(self, state_vec, theta, target_qubit):
        return NConsecutive1QPauliRotationGatesAutograd.apply(state_vec, [GATE_BASE_ID['rx']], target_qubit, self.sim.n_qubits, self.memory_save_mode, theta)
        # return TritonSingleQubitRotationGateAutograd.apply(state_vec, 'rx', theta,target_qubit, self.sim.n_qubits,  self.memory_save_mode)

    def apply_ry_gate(self, state_vec, theta, target_qubit):
        return NConsecutive1QPauliRotationGatesAutograd.apply(state_vec, [GATE_BASE_ID['ry']], target_qubit, self.sim.n_qubits, self.memory_save_mode, theta)
        # return TritonSingleQubitRotationGateAutograd.apply(state_vec, 'ry', theta, target_qubit, self.sim.n_qubits, self.memory_save_mode)

    def apply_rz_gate(self, state_vec, theta, target_qubit):
        return NConsecutive1QPauliRotationGatesAutograd.apply(state_vec, [GATE_BASE_ID['rz']], target_qubit, self.sim.n_qubits, self.memory_save_mode, theta)
        # return TritonGateAutogradRz.apply(state_vec, theta, self.sim.n_qubits, target_qubit, self.memory_save_mode)

    def apply_rxx_gate(self, state_vec, theta, target_qubit_1, target_qubit_2):
        if target_qubit_1<target_qubit_2:
            sorted_unique_targets_list = [target_qubit_1, target_qubit_2]
        else:
            sorted_unique_targets_list = [target_qubit_2, target_qubit_1]
        return NConsecutive1Q2QPauliRotationGatesAutograd.apply(state_vec, [GATE_BASE_ID['rxx']], [target_qubit_1, target_qubit_2], sorted_unique_targets_list, self.sim.n_qubits, self.memory_save_mode, theta)

    def apply_ryy_gate(self, state_vec, theta, target_qubit_1, target_qubit_2):
        if target_qubit_1<target_qubit_2:
            sorted_unique_targets_list = [target_qubit_1, target_qubit_2]
        else:
            sorted_unique_targets_list = [target_qubit_2, target_qubit_1]
        return NConsecutive1Q2QPauliRotationGatesAutograd.apply(state_vec, [GATE_BASE_ID['ryy']], [target_qubit_1, target_qubit_2], sorted_unique_targets_list, self.sim.n_qubits, self.memory_save_mode, theta)

    def apply_rzz_gate(self, state_vec, theta, target_qubit_1, target_qubit_2):
        if target_qubit_1<target_qubit_2:
            sorted_unique_targets_list = [target_qubit_1, target_qubit_2]
        else:
            sorted_unique_targets_list = [target_qubit_2, target_qubit_1]
        return NConsecutive1Q2QPauliRotationGatesAutograd.apply(state_vec, [GATE_BASE_ID['rzz']], [target_qubit_1, target_qubit_2], sorted_unique_targets_list, self.sim.n_qubits, self.memory_save_mode, theta)

    def apply_crx_gate(self, state_vec, theta, control_qubit, target_qubit):
        return self.apply_fused_two_qubit_block(state_vec, ['crx'], [control_qubit, target_qubit], [theta])

    def apply_cry_gate(self, state_vec, theta, control_qubit, target_qubit):
        return self.apply_fused_two_qubit_block(state_vec, ['cry'], [control_qubit, target_qubit], [theta])

    def apply_crz_gate(self, state_vec, theta, control_qubit, target_qubit):
        return self.apply_fused_two_qubit_block(state_vec, ['crz'], [control_qubit, target_qubit], [theta])

    def apply_cz_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return TritonGateAutogradCZ.apply(state_vec, self.sim.n_qubits, control_qubit, target_qubit)

    def apply_cp_gate(self, state_vec: Tensor, theta: Tensor, control_qubit: int, target_qubit: int):
        return self.apply_fused_two_qubit_block(state_vec, ['cp'], [control_qubit, target_qubit], [theta])

    # def apply_fused_cz_gate(self, state_vec: Tensor, control_list, target_list):
    #     return FusedCZLayerAutograd.apply(state_vec, control_list, target_list, self.sim.n_qubits)

    def apply_fused_cz_gate(self, state_vec: Tensor, control_target_list):
        return FusedCZLayerAutograd.apply(state_vec, control_target_list, self.sim.n_qubits)
    
    def apply_ccx_gate(self, state_vec: Tensor, control_qubit1: int, control_qubit2: int, target_qubit: int):
        return TritonGateAutogradCCX.apply(state_vec, control_qubit1, control_qubit2, target_qubit, self.sim.n_qubits)
    
    def apply_cnot_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return TritonGateAutogradCNOT.apply(state_vec, self.sim.n_qubits, control_qubit, target_qubit)

    def apply_fused_cnot_gate(self, state_vec: Tensor, control_list, target_list):
        return FusedCNOTLayerAutograd.apply(state_vec, control_list, target_list, self.sim.n_qubits)
    
    def apply_swap_gate(self, state_vec: Tensor, target_qubit1: int, target_qubit2: int):
        return TritonGateAutogradSWAP.apply(state_vec, self.sim.n_qubits, target_qubit1, target_qubit2)

    def apply_single_qubit_pauli_rotation_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit: int, gate_params_list) -> Tensor:
        assert len(gate_name_list)==len(gate_params_list), "Mismatch between number of gates and parameters."
        assert all( gate in ['rx', 'ry', 'rz'] for gate in gate_name_list), f"Invalid gate(s) for 1Q sequence. Expected only rx, ry, rz, but got: {gate_name_list}"
        gate_id_list = [GATE_BASE_ID[gate_name] for gate_name in gate_name_list]
        return NConsecutive1QPauliRotationGatesAutograd.apply(state_vec, gate_id_list, target_qubit, self.sim.n_qubits, self.memory_save_mode, *gate_params_list)

    def apply_single_qubit_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str],
                                          target_qubit: int, gate_params_list: list[Tensor]) -> Tensor:
        theta_dtype = self.sim.expected_dtype
        theta_device = state_vec.device
        gate_id_list = []
        theta_list = []
        theta_itr = 0
        for gate_name in gate_name_list:
            gate_id = GATE_BASE_ID[gate_name]
            gate_id_list.append(gate_id)
            if gate_id>=100:
                tmp_theta = torch.zeros(1, dtype=theta_dtype, device=theta_device) # dummy variable
                theta_list.append(tmp_theta)
            else:
                theta_list.append(gate_params_list[theta_itr])
                theta_itr+=1
        return FusedOneQubitBlockAutograd.apply(state_vec, gate_id_list, target_qubit, self.sim.n_qubits, self.memory_save_mode, *theta_list)

    def apply_1q2q_pauli_rotation_gate_sequence(self, state_vec: Tensor, gate_name_list, target_qubit_list: list[int | list[int]], gate_params_list) -> Tensor:
        assert len(gate_name_list)==len(gate_params_list)
        target_qubit_list = [[t] if isinstance(t, int) else t for t in target_qubit_list]
        flat_targets =[]
        for t in target_qubit_list:
            if isinstance(t, (list, tuple)):
                flat_targets.extend(t)
            else:
                flat_targets.append(t)
        sorted_unique_targets_list = sorted(list(set(flat_targets)))
        n_target_wires = len(sorted_unique_targets_list)
        if n_target_wires==1:
            return self.apply_single_qubit_pauli_rotation_gate_sequence(state_vec, gate_name_list, sorted_unique_targets_list[0], gate_params_list)
        elif n_target_wires==2:
            assert all( (gate in ['rxx','ryy','rzz'] and len(set(t_list))==2) or \
                        (gate in [ 'rx', 'ry', 'rz'] and len(set(t_list))==1) for gate, t_list in zip(gate_name_list, target_qubit_list) )
            _, t2 = sorted_unique_targets_list
            gate_id_list = [GATE_BASE_ID[gate_name] for gate_name in gate_name_list]
            gate_id_list = [id+3 if id<=2 and t[0]==t2 else id for id, t in zip(gate_id_list, target_qubit_list)]
            # print(f"gate_id_list: {gate_id_list}")
            return NConsecutive1Q2QPauliRotationGatesAutograd.apply(state_vec, gate_id_list, target_qubit_list, sorted_unique_targets_list, 
                                                                self.sim.n_qubits, self.memory_save_mode, *gate_params_list)
        else: # n_target_wires>=3: 
            assert all( (gate in ['rxx','ryy','rzz'] and len(set(t_list))==2) or \
                        (gate in [ 'rx', 'ry', 'rz'] and len(set(t_list))==1) for gate, t_list in zip(gate_name_list, target_qubit_list) )
            dtype = gate_params_list[0].dtype
            device = state_vec.device
            gate_id_list, gate_params_list = compile_gate_sequence(gate_name_list, target_qubit_list, gate_params_list, sorted_unique_targets_list, dtype, device)
            # print(f"gate_name: {gate_name_list}, targets_list: {target_qubit_list}, gate_id: {[(gate&255,(gate>>8)&255) for gate in gate_id_list]}, theta: {gate_params_list}")
            return NConsecutive1Q2QPauliRotationGatesAutograd.apply(state_vec, gate_id_list, target_qubit_list, sorted_unique_targets_list, 
                                                                self.sim.n_qubits, self.memory_save_mode, *gate_params_list)

    def apply_fused_two_qubit_block(self, state_vec: Tensor, gate_name_list: list[str], 
                                    control_and_target_qubit_list: list[int | list[int]], gate_params_list: list[Tensor]) -> torch.Tensor:
        flat_targets = []
        for t in control_and_target_qubit_list:
            if isinstance(t, (list, tuple)):
                flat_targets.extend(t)
            else:
                flat_targets.append(t)
        unique_targets_list = sorted(list(set(flat_targets)))
        assert len(unique_targets_list) == 2, "Fused block must act on exactly 2 qubits."
        smaller_target_qubit, larger_target_qubit = unique_targets_list
        theta_dtype = self.sim.expected_dtype
        theta_device = state_vec.device
        # gate_id_list, theta_list = compile_gate_sequence(gate_name_list, control_and_target_qubit_list, 
        #                                                  gate_params_list, unique_targets_list, theta_dtype, theta_device)

        gate_id_list = []
        theta_list = []
        theta_itr = 0
        for gate_name, targets in zip(gate_name_list, control_and_target_qubit_list):
            gate_id = GATE_BASE_ID[gate_name]
            if isinstance(targets, int):
                targets = [targets]
            
            if gate_id>=120:
                if gate_id==120 and targets[0]==larger_target_qubit:
                    gate_id+=1
                gate_id_list.append(gate_id)
                tmp_theta = torch.zeros(1, dtype=theta_dtype, device=theta_device) # dummy variable
                theta_list.append(tmp_theta)
            elif gate_id>=100:
                if targets[0]==larger_target_qubit:
                    gate_id+=10
                gate_id_list.append(gate_id)
                tmp_theta = torch.zeros(1, dtype=theta_dtype, device=theta_device) # dummy variable
                theta_list.append(tmp_theta)
            else:
                if gate_id in [0,1,2,12,13,14] and targets[0]==larger_target_qubit:
                    gate_id+=3
                gate_id_list.append(gate_id)
                theta_list.append(gate_params_list[theta_itr])
                theta_itr+=1
        # print(f"gate_name: {gate_name_list}, targets_list: {control_and_target_qubit_list}, gate_id: {gate_id_list}, theta: {theta_list}")
        return FusedTwoQubitBlockAutograd.apply(state_vec, gate_id_list, smaller_target_qubit, larger_target_qubit, 
                                                self.sim.n_qubits, self.memory_save_mode, *theta_list)


    def apply_fused_three_qubit_block(self, state_vec: Tensor, gate_name_list: list[str], 
                                      control_and_target_qubit_list: list[int | list[int]], gate_params_list: list[Tensor]) -> torch.Tensor:
        flat_targets = []
        for t in control_and_target_qubit_list:
            if isinstance(t, (list, tuple)):
                flat_targets.extend(t)
            else:
                flat_targets.append(t)
        unique_targets_list = sorted(list(set(flat_targets)))
        assert len(unique_targets_list) == 3, "Fused block must act on exactly 3 qubits."
        smaller_target_qubit, mid_target_qubit, larger_target_qubit = unique_targets_list
        theta_dtype = self.sim.expected_dtype
        theta_device = state_vec.device
        gate_id_list, theta_list = compile_gate_sequence(gate_name_list, control_and_target_qubit_list, 
                                                         gate_params_list, unique_targets_list, theta_dtype, theta_device)
        return FusedThreeQubitBlockAutograd.apply(state_vec, gate_id_list, smaller_target_qubit, mid_target_qubit, larger_target_qubit, 
                                                  self.sim.n_qubits, self.memory_save_mode, *theta_list)

    def apply_fused_four_qubit_block(self, state_vec: Tensor, gate_name_list: list[str], 
                                      control_and_target_qubit_list: list[int | list[int]], gate_params_list: list[Tensor]) -> torch.Tensor:
        flat_targets = []
        for t in control_and_target_qubit_list:
            if isinstance(t, (list, tuple)):
                flat_targets.extend(t)
            else:
                flat_targets.append(t)
        unique_targets_list = sorted(list(set(flat_targets)))
        assert len(unique_targets_list) == 4, "Fused block must act on exactly 4 qubits."
        t0,t1,t2,t3 = unique_targets_list
        theta_dtype = self.sim.expected_dtype
        theta_device = state_vec.device
        gate_id_list, theta_list = compile_gate_sequence(gate_name_list, control_and_target_qubit_list, 
                                                         gate_params_list, unique_targets_list, theta_dtype, theta_device)
        return FusedFourQubitBlockAutograd.apply(state_vec, gate_id_list, t0, t1, t2, t3, 
                                                  self.sim.n_qubits, self.memory_save_mode, *theta_list)

    def apply_fused_gates(self, state_vec: Tensor, gate_name_list: list[str],
                                        control_and_target_qubit_list: list[int | list[int]], gate_params_list) -> torch.Tensor:
        flat_targets = []
        for t in control_and_target_qubit_list:
            if isinstance(t, (list, tuple)):
                flat_targets.extend(t)
            else:
                flat_targets.append(t)
        unique_targets_list = list(set(flat_targets))
        n_qubit_block = len(unique_targets_list)
        assert n_qubit_block <= 4, "Fused block must act on upto 4 qubits."
        if n_qubit_block==1:
            return self.apply_single_qubit_gate_sequence(state_vec, gate_name_list, unique_targets_list[0], gate_params_list)
        elif n_qubit_block==2:
            return self.apply_fused_two_qubit_block(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)
        elif n_qubit_block==3:
            return self.apply_fused_three_qubit_block(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)
        else: # n_qubit_block==4
            return self.apply_fused_four_qubit_block(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)

    def calc_exp_val(self, state_vec: Tensor, x_mask: int, z_mask: int, y_count: int):
        return TritonCalExpValAutograd.apply(state_vec, x_mask, z_mask, y_count, self.sim.n_qubits, self.memory_save_mode)

# this class is useful when using checkpoint
class FunctionalQuantumSimulator(QuantumSimulatorBase):
    """状態を持たず、state_vectorを引数で受け取り、新しいstate_vectorを返す。"""
    def __init__(self, n_qubits: int, device: str = 'cuda:0', backend_type: str = 'triton', dtype_str: str = 'float32', memory_save_mode: bool = False):
        super().__init__(n_qubits, device, dtype_str)
        self.memory_save_mode = memory_save_mode
        if backend_type == 'pytorch':
            self.backend = PyTorchBackend(self)
        elif backend_type == 'triton':
            self.backend = TritonBackend(self, memory_save_mode)
        else:
            raise ValueError(f"Unknown backend type: {backend_type}")

    def create_initial_state(self, batch_size: int) -> Tensor:
        state_vector = torch.zeros(batch_size, 2**self.n_qubits, dtype=self.complex_dtype, device=self.device)
        state_vector[:, 0] = 1.0
        return state_vector

    def apply_H_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_H_gate(state_vec, target_qubit)

    def apply_X_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_X_gate(state_vec, target_qubit)

    def apply_sqrtX_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_sqrtX_gate(state_vec, target_qubit)

    def apply_sqrtXdag_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_sqrtXdag_gate(state_vec, target_qubit)

    def apply_multi_X_gate(self, state_vec: Tensor, target_qubit_list: list[int]) -> Tensor:
        return self.backend.apply_multi_X_gate(state_vec, target_qubit_list)

    def apply_Y_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_Y_gate(state_vec, target_qubit)

    def apply_sqrtY_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_sqrtY_gate(state_vec, target_qubit)
    
    def apply_multi_Y_gate(self, state_vec: Tensor, target_qubit_list: list[int]) -> Tensor:
        return self.backend.apply_multi_Y_gate(state_vec, target_qubit_list)
    
    def apply_Z_gate(self, state_vec: Tensor, target_qubit: int) -> Tensor:
        return self.backend.apply_Z_gate(state_vec, target_qubit)

    def apply_multi_Z_gate(self, state_vec: Tensor, target_qubit_list: list[int]) -> Tensor:
        return self.backend.apply_multi_Z_gate(state_vec, target_qubit_list)
    
    def apply_S_gate(self, state_vec, target_qubit):
        return self.backend.apply_S_gate(state_vec, target_qubit)

    def apply_Sdag_gate(self, state_vec, target_qubit):
        return self.backend.apply_Sdag_gate(state_vec, target_qubit)
        
    def apply_T_gate(self, state_vec, target_qubit):
        return self.backend.apply_T_gate(state_vec, target_qubit)

    def apply_Tdag_gate(self, state_vec, target_qubit):
        return self.backend.apply_Tdag_gate(state_vec, target_qubit)

    def apply_Rx_gate(self, state_vec: Tensor, theta: Tensor, target_qubit: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Rx_gate")
        return self.backend.apply_rx_gate(state_vec, theta, target_qubit)

    def apply_Ry_gate(self, state_vec: Tensor, theta: Tensor, target_qubit: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Ry_gate")
        return self.backend.apply_ry_gate(state_vec, theta, target_qubit)

    def apply_Rz_gate(self, state_vec: Tensor, theta: Tensor, target_qubit: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Rz_gate")
        return self.backend.apply_rz_gate(state_vec, theta, target_qubit)
    
    def apply_Rxx_gate(self, state_vec: Tensor, theta: Tensor, target_qubit_1: int, target_qubit_2: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Rxx_gate")
        return self.backend.apply_rxx_gate(state_vec, theta, target_qubit_1, target_qubit_2)

    def apply_Ryy_gate(self, state_vec: Tensor, theta: Tensor, target_qubit_1: int, target_qubit_2: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Ryy_gate")
        return self.backend.apply_ryy_gate(state_vec, theta, target_qubit_1, target_qubit_2)

    def apply_Rzz_gate(self, state_vec: Tensor, theta: Tensor, target_qubit_1: int, target_qubit_2: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Rzz_gate")
        return self.backend.apply_rzz_gate(state_vec, theta, target_qubit_1, target_qubit_2)

    def apply_cz_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return self.backend.apply_cz_gate(state_vec, control_qubit, target_qubit)

    # def apply_fused_cz_gate(self, state_vec: Tensor, control_list: list[int], target_list: list[int]) -> torch.Tensor:
    #     return self.backend.apply_fused_cz_gate(state_vec, control_list, target_list)

    def apply_fused_cz_gate(self, state_vec: Tensor, control_target_list: list[list[int]]) -> torch.Tensor:
        return self.backend.apply_fused_cz_gate(state_vec, control_target_list)
    
    def apply_cnot_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return self.backend.apply_cnot_gate(state_vec, control_qubit, target_qubit)
    
    def apply_ccx_gate(self, state_vec: Tensor, control_qubit1: int, control_qubit2: int, target_qubit: int):
        return self.backend.apply_ccx_gate(state_vec, control_qubit1, control_qubit2, target_qubit)
    
    # def apply_fused_cnot_gate(self, state_vec: Tensor, control_list: list[int], target_list: list[int]) -> torch.Tensor:
    #     return self.backend.apply_fused_cnot_gate(state_vec, control_list, target_list)

    def apply_fused_cnot_gate(self, state_vec: Tensor, control_target_list: list[list[int]]) -> torch.Tensor:
        c_list, t_list = [], []
        for list_i in control_target_list:
            c_list.append(list_i[0])
            t_list.append(list_i[1])
        return self.backend.apply_fused_cnot_gate(state_vec, c_list, t_list)

    def apply_crx_gate(self, state_vec, theta, control_qubit, target_qubit):
        return self.backend.apply_crx_gate(state_vec, theta, control_qubit, target_qubit)

    def apply_cry_gate(self, state_vec, theta, control_qubit, target_qubit):
        return self.backend.apply_cry_gate(state_vec, theta, control_qubit, target_qubit)

    def apply_crz_gate(self, state_vec, theta, control_qubit, target_qubit):
        return self.backend.apply_crz_gate(state_vec, theta, control_qubit, target_qubit)
        
    def apply_cp_gate(self, state_vec: Tensor, theta: Tensor, control_qubit: int, target_qubit: int):
        return self.backend.apply_cp_gate(state_vec, theta, control_qubit, target_qubit)

    def apply_swap_gate(self, state_vec: Tensor, target_qubit1: int, target_qubit2: int):
        return self.backend.apply_swap_gate(state_vec, target_qubit1, target_qubit2)

    def apply_single_qubit_pauli_rotation_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit: int, gate_params_list) -> Tensor:
        gate_params_list = [self._validate_and_cast_theta(p, "apply_single_qubit_pauli_rotation_gate_sequence") for p in gate_params_list]
        return self.backend.apply_single_qubit_pauli_rotation_gate_sequence(state_vec, gate_name_list, target_qubit, gate_params_list)

    def apply_single_qubit_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit: int, gate_params_list) -> Tensor:
        gate_params_list = [self._validate_and_cast_theta(p, "apply_single_qubit_gate_sequence") for p in gate_params_list]
        return self.backend.apply_single_qubit_gate_sequence(state_vec, gate_name_list, target_qubit, gate_params_list)
    
    # def apply_1q2q_pauli_rotation_gate_sequence(self, state_vec: Tensor, gate_name_list: list[str], target_qubit_list: list[int | list[int]], gate_params_list) -> Tensor:
    #     gate_params_list = [self._validate_and_cast_theta(p, "apply_1q2q_pauli_rotation_gate_sequence") for p in gate_params_list]
    #     return self.backend.apply_1q2q_pauli_rotation_gate_sequence(state_vec, gate_name_list, target_qubit_list, gate_params_list)

    def apply_1q2q_pauli_rotation_gate_sequence(self, state_vec, operations):
        '''
            an example of "operations": [['rx', 0, theta], ['ry',1,phi]]
        '''
        gate_name_list = [op[0] for op in operations]
        target_qubit_list = [op[1] for op in operations]
        gate_params_list = [op[2] for op in operations]
        
        gate_params_list = [self._validate_and_cast_theta(p, "apply_1q2q_pauli_rotation_gate_sequence") for p in gate_params_list]
        return self.backend.apply_1q2q_pauli_rotation_gate_sequence(state_vec, gate_name_list, target_qubit_list, gate_params_list)

    def apply_fused_two_qubit_block(self, state_vec: Tensor, gate_name_list: list[str],
                                    control_and_target_qubit_list: list[int | list[int]], gate_params_list: list[Tensor]) -> torch.Tensor:
        gate_params_list = [self._validate_and_cast_theta(theta, "apply_fused_two_qubit_block") for theta in gate_params_list]
        return self.backend.apply_fused_two_qubit_block(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)

    def apply_fused_three_qubit_block(self, state_vec: Tensor, gate_name_list: list[str],
                                      control_and_target_qubit_list: list[int | list[int]], gate_params_list: list[Tensor]) -> torch.Tensor:
        gate_params_list = [self._validate_and_cast_theta(theta, "apply_fused_three_qubit_block") for theta in gate_params_list]
        return self.backend.apply_fused_three_qubit_block(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)

    def apply_fused_four_qubit_block(self, state_vec: Tensor, gate_name_list: list[str],
                                      control_and_target_qubit_list: list[int | list[int]], gate_params_list: list[Tensor]) -> torch.Tensor:
        gate_params_list = [self._validate_and_cast_theta(theta, "apply_fused_four_qubit_block") for theta in gate_params_list]
        return self.backend.apply_fused_four_qubit_block(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)
    
    # def apply_fused_gates(self, state_vec: Tensor, gate_name_list: list[str],
    #                                 control_and_target_qubit_list: list[int | list[int]], gate_params_list) -> torch.Tensor:
    #     gate_params_list = [self._validate_and_cast_theta(theta, "apply_fused_gates") for theta in gate_params_list]
    #     return self.backend.apply_fused_gates(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)

    def apply_fused_gates(self, state_vec: Tensor, operations) -> torch.Tensor:
        '''
            an example of "operations": [['rx', 0, theta], ['t', 1], ['ry',2,phi], ['cnot', [1,2]]]
        '''
        gate_name_list = [op[0] for op in operations]
        control_and_target_qubit_list = [op[1] for op in operations]
        gate_params_list = [op[2] for op in operations if len(op) > 2]

        gate_params_list = [self._validate_and_cast_theta(theta, "apply_fused_gates") for theta in gate_params_list]
        return self.backend.apply_fused_gates(state_vec, gate_name_list, control_and_target_qubit_list, gate_params_list)        


    def calc_exp_val(self, state_vec: Tensor, observable: str) -> Tensor:
        assert self.n_qubits==len(observable)
        x_mask = 0
        z_mask = 0
        y_count = 0 # (Y = iXZ)
        for i, op_char in enumerate(observable):
            if op_char == 'X':
                x_mask |= (1 << i)
            elif op_char == 'Z':
                z_mask |= (1 << i)
            elif op_char == 'Y':
                x_mask |= (1 << i)
                z_mask |= (1 << i)
                y_count += 1
        return self.backend.calc_exp_val(state_vec, x_mask, z_mask, y_count)


class StatefulQuantumState(QuantumSimulatorBase):
    def __init__(self, n_qubits: int, batch_size: int = 1, device: str = 'cuda:0', backend_type: str = 'triton', dtype_str: str = 'float32'):
        super().__init__(n_qubits, device)
        self.batch_size = batch_size
        self.functional_simulator = FunctionalQuantumSimulator(
            n_qubits, device, backend_type, dtype_str
        )
        self.state_vector = self.functional_simulator.create_initial_state(self.batch_size)
    
    @property
    def get_state_vector(self) -> Tensor:
        return self.state_vector.clone()

    def apply_H_gate(self, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_H_gate(self.state_vector, target_qubit)
        return self

    def apply_X_gate(self, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_X_gate(self.state_vector, target_qubit)
        return self

    def apply_Y_gate(self, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_Y_gate(self.state_vector, target_qubit)
        return self
    
    def apply_Z_gate(self, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_Z_gate(self.state_vector, target_qubit)
        return self
    
    def apply_S_gate(self, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_S_gate(self.state_vector, target_qubit)
        return self

    def apply_T_gate(self, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_T_gate(self.state_vector, target_qubit)
        return self

    def apply_Rx_gate(self, theta: Tensor, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_Rx_gate(self.state_vector, theta, target_qubit)
        return self

    def apply_Ry_gate(self, theta: Tensor, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_Ry_gate(self.state_vector, theta, target_qubit)
        return self

    def apply_Rz_gate(self, theta: Tensor, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_Rz_gate(self.state_vector, theta, target_qubit)
        return self

    def apply_Rxx_gate(self, theta: Tensor, target_qubit1: int, target_qubit2: int):
        self.state_vector = self.functional_simulator.apply_Rxx_gate(self.state_vector, theta, target_qubit1, target_qubit2)
        return self

    def apply_Ryy_gate(self, theta: Tensor, target_qubit1: int, target_qubit2: int):
        self.state_vector = self.functional_simulator.apply_Ryy_gate(self.state_vector, theta, target_qubit1, target_qubit2)
        return self

    def apply_Rzz_gate(self, theta: Tensor, target_qubit1: int, target_qubit2: int):
        self.state_vector = self.functional_simulator.apply_Rzz_gate(self.state_vector, theta, target_qubit1, target_qubit2)
        return self

    def apply_cz_gate(self, control_qubit: int, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_cz_gate(self.state_vector, control_qubit, target_qubit)
        return self
    
    def apply_cnot_gate(self, control_qubit: int, target_qubit: int):
        self.state_vector = self.functional_simulator.apply_cnot_gate(self.state_vector, control_qubit, target_qubit)
        return self

    def apply_swap_gate(self, target_qubit1: int, target_qubit2: int):
        self.state_vector = self.functional_simulator.apply_swap_gate(self.state_vector, target_qubit1, target_qubit2)
        return self
    
    def calc_exp_val(self, observable: str):
        return self.functional_simulator.calc_exp_val(self.state_vector, observable)
