import torch
from torch import Tensor
import torch.nn as nn
import warnings
from triton_qml.gate_triton_autograd import TritonSingleQubitRotationGateAutograd, TritonGateAutogradRz
from triton_qml.gate_triton_autograd import GATE_MATRIX_BUILDERS, GATE_DERIVATIVES, _create_Rz_matrix
from triton_qml.constant_gate_triton_autograd import (
    TritonGateAutogradConstantDense, TritonGateAutogradDiagonalConstant,
    TritonGateAutogradMultiX, TritonGateAutogradMultiY, TritonGateAutogradMultiZ,
    TritonGateAutogradCZ, TritonGateAutogradCNOT, TritonGateAutogradSWAP
)
from triton_qml.fusion_gate_triton_autograd import (
    NConsecutiveSingleQubitGatesAutograd,FusedCZLayerAutograd, FusedCNOTLayerAutograd, 
    FusedTwoQubitBlockAutograd, FusedThreeQubitBlockAutograd
)
from triton_qml.utils_autograd import TritonCalExpValAutograd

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

    def _functional_apply_gate(self, state_vec: Tensor, U: Tensor, target_qubit: int) -> Tensor:
        batch_size = state_vec.shape[0]
        shape = (batch_size, 2**(self.n_qubits - 1 - target_qubit), 2, 2**target_qubit)
        state_reshaped = state_vec.view(shape)
        einsum_str = 'baic,ji->bajc' if U.ndim == 2 else 'baic,bji->bajc'
        state_out_reshaped = torch.einsum(einsum_str, state_reshaped, U)        
        return state_out_reshaped.reshape(batch_size, 2**self.n_qubits)

    def _functional_apply_diagonal_gate(self, state_vec: Tensor, diag_U_vec: Tensor, target_qubit: int) -> Tensor:
        batch_size = state_vec.shape[0]
        shape = (batch_size, 2**(self.n_qubits - 1 - target_qubit), 2, 2**target_qubit)
        state_reshaped = state_vec.view(shape)
        einsum_str = 'baic,i->baic' if diag_U_vec.ndim == 1 else 'baic,bi->baic'
        state_out_reshaped = torch.einsum(einsum_str, state_reshaped, diag_U_vec)
        return state_out_reshaped.reshape(batch_size, 2**self.n_qubits)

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
        
    def apply_T_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.T_mat_vec, target_qubit)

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

    def apply_fused_cz_gate(self, state_vec, control_list, target_list):
        for c, t in zip(control_list, target_list):
            state_vec = self.apply_cz_gate(state_vec, c, t)
        return state_vec

    def apply_fused_cnot_gate(self, state_vec, control_list, target_list):
        for c, t in zip(control_list, target_list):
            state_vec = self.apply_cnot_gate(state_vec, c, t)
        return state_vec

    def apply_single_qubits_gate_sequence(self, state_vec: Tensor, target_qubit: int, gate_name_list, gate_params_list) -> Tensor:
        assert len(gate_name_list)==len(gate_params_list)
        gate_dict = {'rx': self.apply_rx_gate, 'ry': self.apply_ry_gate, 'rz': self.apply_rz_gate}
        for gate_name, gate_param in zip(gate_name_list, gate_params_list):
            state_vec = gate_dict[gate_name](state_vec, gate_param, target_qubit)
        return state_vec

    # def apply_rx_ry_2qubits_block_gates(self, state_vec: Tensor, theta_x_t1, theta_y_t1, theta_x_t2, theta_y_t2, target_qubit1: int, target_qubit2: int) -> torch.Tensor:
    def apply_fused_two_qubit_block(self, state_vec: Tensor, 
                                        target_qubit1: int, gate_names_t1: list[str], params_t1: list[Tensor], 
                                        target_qubit2: int, gate_names_t2: list[str], params_t2: list[Tensor]) -> torch.Tensor:
        state_vec = self.apply_single_qubits_gate_sequence(state_vec, target_qubit1, gate_names_t1, params_t1)
        state_vec = self.apply_single_qubits_gate_sequence(state_vec, target_qubit2, gate_names_t2, params_t2)
        return state_vec

    def apply_fused_three_qubit_block(self, state_vec: Tensor, 
                                        target_qubit1: int, gate_names_t1: list[str], params_t1: list[Tensor], 
                                        target_qubit2: int, gate_names_t2: list[str], params_t2: list[Tensor],
                                        target_qubit3: int, gate_names_t3: list[str], params_t3: list[Tensor]) -> torch.Tensor:
        state_vec = self.apply_single_qubits_gate_sequence(state_vec, target_qubit1, gate_names_t1, params_t1)
        state_vec = self.apply_single_qubits_gate_sequence(state_vec, target_qubit2, gate_names_t2, params_t2)
        state_vec = self.apply_single_qubits_gate_sequence(state_vec, target_qubit3, gate_names_t3, params_t3)
        return state_vec
    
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
    """Tritonのautograd.Functionを使った、新しい高性能エンジン"""
    def __init__(self, simulator_base: QuantumSimulatorBase, memory_save_mode):
        self.sim = simulator_base
        self.memory_save_mode = memory_save_mode
        self.single_gate_funcs = {
            'rx': self.apply_rx_gate,
            'ry': self.apply_ry_gate,
            'rz': self.apply_rz_gate,
        }

    def apply_H_gate(self, state_vec, target_qubit):
        return TritonGateAutogradConstantDense.apply(state_vec, self.sim.H_mat, self.sim.n_qubits, target_qubit)

    def apply_sqrtX_gate(self, state_vec, target_qubit):
        return TritonGateAutogradConstantDense.apply(state_vec, self.sim.sqrtX_mat, self.sim.n_qubits, target_qubit)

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
    
    def apply_T_gate(self, state_vec, target_qubit):
        return self.apply_diagonal_constant_gate(state_vec, self.sim.T_mat_vec, target_qubit)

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
        return TritonSingleQubitRotationGateAutograd.apply(state_vec, 'rx', theta,target_qubit, self.sim.n_qubits,  self.memory_save_mode)

    def apply_ry_gate(self, state_vec, theta, target_qubit):
        return TritonSingleQubitRotationGateAutograd.apply(state_vec, 'ry', theta, target_qubit, self.sim.n_qubits, self.memory_save_mode)

    def apply_rz_gate(self, state_vec, theta, target_qubit):
        return TritonGateAutogradRz.apply(state_vec, theta, self.sim.n_qubits, target_qubit, self.memory_save_mode)

    def apply_cz_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return TritonGateAutogradCZ.apply(state_vec, self.sim.n_qubits, control_qubit, target_qubit)

    def apply_fused_cz_gate(self, state_vec: Tensor, control_list, target_list):
        return FusedCZLayerAutograd.apply(state_vec, control_list, target_list, self.sim.n_qubits)

    def apply_cnot_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return TritonGateAutogradCNOT.apply(state_vec, self.sim.n_qubits, control_qubit, target_qubit)

    def apply_fused_cnot_gate(self, state_vec: Tensor, control_list, target_list):
        return FusedCNOTLayerAutograd.apply(state_vec, control_list, target_list, self.sim.n_qubits)

    def apply_swap_gate(self, state_vec: Tensor, target_qubit1: int, target_qubit2: int):
        return TritonGateAutogradSWAP.apply(state_vec, self.sim.n_qubits, target_qubit1, target_qubit2)
    
    def apply_single_qubits_gate_sequence(self, state_vec: Tensor, target_qubit: int, 
                                          gate_name_list: list[str], gate_params_list: list[Tensor]) -> Tensor:
        assert len(gate_name_list)==len(gate_params_list)
        return NConsecutiveSingleQubitGatesAutograd.apply(state_vec, gate_name_list, self.sim.n_qubits, target_qubit, self.memory_save_mode, *gate_params_list)

    
    def apply_fused_two_qubit_block(self, state_vec: Tensor, 
                                        target_qubit1: int, gate_names_t1: list[str], params_t1: list[Tensor], 
                                        target_qubit2: int, gate_names_t2: list[str], params_t2: list[Tensor]) -> torch.Tensor:
        return FusedTwoQubitBlockAutograd.apply(state_vec, self.sim.n_qubits, self.memory_save_mode, 
                                                target_qubit1, gate_names_t1, 
                                                target_qubit2, gate_names_t2, *params_t1, *params_t2)

    def apply_fused_three_qubit_block(self, state_vec: Tensor, 
                                        target_qubit1: int, gate_names_t1: list[str], params_t1: list[Tensor], 
                                        target_qubit2: int, gate_names_t2: list[str], params_t2: list[Tensor],
                                        target_qubit3: int, gate_names_t3: list[str], params_t3: list[Tensor]) -> torch.Tensor:
        return FusedThreeQubitBlockAutograd.apply(state_vec, self.sim.n_qubits, self.memory_save_mode, 
                                                target_qubit1, gate_names_t1, 
                                                target_qubit2, gate_names_t2, 
                                                target_qubit3, gate_names_t3, 
                                                *params_t1, *params_t2, *params_t3)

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
        
    def apply_T_gate(self, state_vec, target_qubit):
        return self.backend.apply_T_gate(state_vec, target_qubit)
    
    def apply_Rx_gate(self, state_vec: Tensor, theta: Tensor, target_qubit: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Rx_gate")
        return self.backend.apply_rx_gate(state_vec, theta, target_qubit)

    def apply_Ry_gate(self, state_vec: Tensor, theta: Tensor, target_qubit: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Ry_gate")
        return self.backend.apply_ry_gate(state_vec, theta, target_qubit)

    def apply_Rz_gate(self, state_vec: Tensor, theta: Tensor, target_qubit: int) -> Tensor:
        theta = self._validate_and_cast_theta(theta, "apply_Rz_gate")
        return self.backend.apply_rz_gate(state_vec, theta, target_qubit)
        
    def apply_cz_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return self.backend.apply_cz_gate(state_vec, control_qubit, target_qubit)

    def apply_fused_cz_gate(self, state_vec: Tensor, control_list: list[int], target_list: list[int]) -> torch.Tensor:
        return self.backend.apply_fused_cz_gate(state_vec, control_list, target_list)

    def apply_cnot_gate(self, state_vec: Tensor, control_qubit: int, target_qubit: int):
        return self.backend.apply_cnot_gate(state_vec, control_qubit, target_qubit)

    def apply_fused_cnot_gate(self, state_vec: Tensor, control_list: list[int], target_list: list[int]) -> torch.Tensor:
        return self.backend.apply_fused_cnot_gate(state_vec, control_list, target_list)

    def apply_swap_gate(self, state_vec: Tensor, target_qubit1: int, target_qubit2: int):
        return self.backend.apply_swap_gate(state_vec, target_qubit1, target_qubit2)

    def apply_single_qubits_gate_sequence(self, state_vec: Tensor, target_qubit: int, gate_name_list, gate_params_list) -> Tensor:
        gate_params_list = [self._validate_and_cast_theta(p, "apply_single_qubits_gate_sequence") for p in gate_params_list]
        return self.backend.apply_single_qubits_gate_sequence(state_vec, target_qubit, gate_name_list, gate_params_list)
    
    def apply_fused_two_qubit_block(self, state_vec: Tensor, 
                                    target_qubit1: int, gate_names_t1_list: list[str], params_t1_list: list[Tensor],  
                                    target_qubit2: int, gate_names_t2_list: list[str], params_t2_list: list[Tensor]) -> torch.Tensor:
        params_t1_list = [self._validate_and_cast_theta(theta, "apply_fused_two_qubit_block") for theta in params_t1_list]
        params_t2_list = [self._validate_and_cast_theta(theta, "apply_fused_two_qubit_block") for theta in params_t2_list]
        return self.backend.apply_fused_two_qubit_block(state_vec, 
                                                            target_qubit1, gate_names_t1_list, params_t1_list, 
                                                            target_qubit2, gate_names_t2_list, params_t2_list)

    def apply_fused_three_qubit_block(self, state_vec: Tensor, 
                                    target_qubit1: int, gate_names_t1_list: list[str], params_t1_list: list[Tensor],  
                                    target_qubit2: int, gate_names_t2_list: list[str], params_t2_list: list[Tensor],
                                    target_qubit3: int, gate_names_t3_list: list[str], params_t3_list: list[Tensor]) -> torch.Tensor:
        params_t1_list = [self._validate_and_cast_theta(theta, "apply_fused_three_qubit_block") for theta in params_t1_list]
        params_t2_list = [self._validate_and_cast_theta(theta, "apply_fused_three_qubit_block") for theta in params_t2_list]
        params_t3_list = [self._validate_and_cast_theta(theta, "apply_fused_three_qubit_block") for theta in params_t3_list]
        return self.backend.apply_fused_three_qubit_block(state_vec, 
                                                            target_qubit1, gate_names_t1_list, params_t1_list, 
                                                            target_qubit2, gate_names_t2_list, params_t2_list,
                                                            target_qubit3, gate_names_t3_list, params_t3_list)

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

if __name__ == "__main__":
    n_qubits=3
    n_data=5
    n_features = 6
    theta = torch.tensor([0.1*i for i in range(1,n_features+1)], device='cuda:0', requires_grad=True)
    theta2 = theta.detach().clone()
    theta3 = theta.detach().clone()
    data = torch.rand(n_data, n_features, device='cuda:0')
    obs_str = "YX"+"I"*(n_qubits-2)
    #n_data=4
    #theta2 = torch.tensor([0.1*(i+1) for i in range(5)], device='cuda:0', requires_grad=True)
    #data2= torch.rand(n_data,n_features, device='cuda:0')
    theta2.requires_grad_()
    print("test FunctionalQuantumSimulator")
    fqsim = FunctionalQuantumSimulator(n_qubits, device='cuda:0', backend_type='pytorch')
    state_vec = fqsim.create_initial_state(n_data)
    for i in range(n_qubits):
        state_vec = fqsim.apply_H_gate(state_vec, i)
        state_vec = fqsim.apply_S_gate(state_vec, i)
    for i in range(n_qubits-1):
        state_vec = fqsim.apply_cz_gate(state_vec,i,i+1)
    state_vec = fqsim.apply_Rx_gate(state_vec, theta2[0], 0)
    state_vec = fqsim.apply_Ry_gate(state_vec, theta2[1], 0)
    state_vec = fqsim.apply_Rx_gate(state_vec, theta2[2], 1)
    state_vec = fqsim.apply_Ry_gate(state_vec, theta2[3], 1)
    state_vec = fqsim.apply_Rx_gate(state_vec, theta2[4], 2)
    state_vec = fqsim.apply_Ry_gate(state_vec, theta2[5], 2)
    for i in range(n_qubits-1):
        state_vec = fqsim.apply_cz_gate(state_vec,i,i+1)
    state_vec = fqsim.apply_Rx_gate(state_vec, data[:,0], 0)
    state_vec = fqsim.apply_Ry_gate(state_vec, data[:,1], 0)
    state_vec = fqsim.apply_Rx_gate(state_vec, data[:,2], 1)
    state_vec = fqsim.apply_Ry_gate(state_vec, data[:,3], 1)
    state_vec = fqsim.apply_Rx_gate(state_vec, data[:,4], 2)
    state_vec = fqsim.apply_Ry_gate(state_vec, data[:,5], 2)
    #print(state_vec)
    ret = fqsim.calc_exp_val(state_vec, obs_str)
    loss = ret.mean() 
    loss.backward()
    print(f"Expectation values for the batch: {ret.detach().cpu().numpy()}")
    print(f"Final scalar loss: {loss.item()}")
    print(f"Gradient w.r.t. theta: {theta2.grad}")

    print("test fused gates")
    flag_list = [False, True]
    theta3.requires_grad_()
    for i in range(2):
        print(f"memory save mode:{flag_list[i]}")
        fqsim = FunctionalQuantumSimulator(n_qubits, device='cuda:0', backend_type='triton', memory_save_mode=flag_list[i])
        state_vec = fqsim.create_initial_state(n_data)
        for j in range(n_qubits):
            state_vec = fqsim.apply_H_gate(state_vec, j)
            state_vec = fqsim.apply_S_gate(state_vec, j)
        state_vec = fqsim.apply_fused_cz_gate(state_vec, [j for j in range(n_qubits-1)], [j+1 for j in range(n_qubits-1)])
        state_vec = fqsim.apply_fused_three_qubit_block(state_vec, 0, ['rx','ry'], [theta3[0], theta3[1]], 
                                                                   1, ['rx','ry'], [theta3[2], theta3[3]],
                                                                   2, ['rx','ry'], [theta3[4], theta3[5]])
        state_vec = fqsim.apply_fused_cz_gate(state_vec, [j for j in range(n_qubits-1)], [j+1 for j in range(n_qubits-1)])
        state_vec = fqsim.apply_fused_three_qubit_block(state_vec, 0, ['rx', 'ry'], [data[:,0], data[:,1]], 
                                                                   1, ['rx', 'ry'], [data[:,2], data[:,3]],
                                                                   2, ['rx', 'ry'], [data[:,4], data[:,5]])
        #print(state_vec)
        ret = fqsim.calc_exp_val(state_vec, obs_str)
        loss = ret.mean() 
        loss.backward()
        print(f"Expectation values for the batch: {ret.detach().cpu().numpy()}")
        print(f"Final scalar loss: {loss.item()}")
        print(f"Gradient w.r.t. theta: {theta3.grad}")
        if theta3.grad is not None:
            theta3.grad.zero_()
