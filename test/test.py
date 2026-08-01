import unittest
import torch
from torch import Tensor
import itertools
from itertools import product, combinations, permutations
import random
from parameterized import parameterized, parameterized_class
from functools import partial
from triton_qml.simulator import FunctionalQuantumSimulator


def make_test_cases_for_two_gates(all_ops):
    uncovered_ops = set(all_ops)
    test_cases = []
    random.seed(1)
    while uncovered_ops:
        op1 = uncovered_ops.pop()
        found = False    
        uncovered_list = list(uncovered_ops)
        random.shuffle(uncovered_list)
        
        for op2 in uncovered_list:
            qubits = set(op1[1] + op2[1])
            if len(qubits) == 2:
                test_cases.append((op1, op2))
                uncovered_ops.remove(op2)
                found = True
                break

        if not found:
            all_ops_list = list(all_ops)
            random.shuffle(all_ops_list)
            for op2 in all_ops_list:
                qubits = set(op1[1] + op2[1])
                if len(qubits) == 2:
                    test_cases.append((op1, op2))
                    found = True
                    break
    
        if not found:
            raise Exception(f"Valid combination not found for {op1}")
    print(f"Total test cases: {len(test_cases)}")
    return test_cases

def make_test_cases_for_three_gates(all_ops):
    uncovered_ops = set(all_ops)
    test_cases = []
    random.seed(1)
    while uncovered_ops:
        op1 = uncovered_ops.pop()
        found = False    
        uncovered_list = list(uncovered_ops)
        random.shuffle(uncovered_list)
        
        # 残りの2つの操作も未テストのものから選び、合計のtarget qubit数が3になるか探す
        for i, op2 in enumerate(uncovered_list):
            for op3 in uncovered_list[i+1:]:
                qubits = set(op1[1] + op2[1] + op3[1])
                if len(qubits) == 3:
                    test_cases.append((op1, op2, op3))
                    uncovered_ops.remove(op2)
                    uncovered_ops.remove(op3)
                    found = True
                    break
            if found:
                break
        # 見つからなかった場合: 2つ目は未テストから、3つ目は全体から探す
        if not found:
            all_ops_list = list(all_ops)
            random.shuffle(all_ops_list)
            for op2 in uncovered_list:
                for op3 in all_ops_list:
                    qubits = set(op1[1] + op2[1] + op3[1])
                    if len(qubits) == 3:
                        test_cases.append((op1, op2, op3))
                        uncovered_ops.remove(op2)
                        found = True
                        break
                if found:
                    break
        # それでも見つからなかった場合: 2つ目も3つ目も全体から探す
        if not found:
            all_ops_list = list(all_ops)
            random.shuffle(all_ops_list)
            for op2 in all_ops_list:
                for op3 in all_ops_list:
                    qubits = set(op1[1] + op2[1] + op3[1])
                    if len(qubits) == 3:
                        test_cases.append((op1, op2, op3))
                        found = True
                        break
                if found:
                    break
    
        if not found:
            raise Exception(f"Valid combination not found for {op1}")
    print(f"Total test cases: {len(test_cases)}")
    return test_cases

def make_test_cases_for_four_gates(all_ops):
    uncovered_ops = set(all_ops)
    test_cases = []
    random.seed(1)
    while uncovered_ops:
        op1 = uncovered_ops.pop()
        found = False
        uncovered_list = list(uncovered_ops)
        random.shuffle(uncovered_list)
        for i, op2 in enumerate(uncovered_list):
            for j, op3 in enumerate(uncovered_list[i+1:]):
                for op4 in uncovered_list[i+j+2:]:
                    qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                    if len(qubits) == 4:
                        test_cases.append((op1, op2, op3, op4))
                        uncovered_ops.remove(op2)
                        uncovered_ops.remove(op3)
                        uncovered_ops.remove(op4)
                        found = True
                        break
                if found:
                    break
            if found:
                break
        
        if not found:
            all_ops_list = list(all_ops)
            random.shuffle(all_ops_list)
            for i, op2 in enumerate(uncovered_list):
                for op3 in uncovered_list[i+1:]:
                    for op4 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                        if len(qubits) == 4:
                            test_cases.append((op1, op2, op3, op4))
                            uncovered_ops.remove(op2)
                            uncovered_ops.remove(op3)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
        if not found:
            all_ops_list = list(all_ops)
            random.shuffle(all_ops_list)
            for op2 in uncovered_list:
                for op3 in all_ops_list:
                    for op4 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                        if len(qubits) == 4:
                            test_cases.append((op1, op2, op3, op4))
                            uncovered_ops.remove(op2)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
        if not found:
            all_ops_list = list(all_ops)
            random.shuffle(all_ops_list)
            for op2 in all_ops_list:
                for op3 in all_ops_list:
                    for op4 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                        if len(qubits) == 4:
                            test_cases.append((op1, op2, op3, op4))
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

        if not found:
            raise Exception(f"Valid combination not found for {op1}")
    print(f"Total test cases: {len(test_cases)}")
    return test_cases


@parameterized_class(('n_qubits', 'batch_size', 'dtype'), [
   (5, 100, 'float32'),
   (6, 30, 'float64'),
   (4, 10_000, 'float32'),
   # (16, 2, 'float32'),
])
class TestQuantumSimulatorBackends(unittest.TestCase):
    """
    QuantumSimulatorのPyTorchバックエンドとTritonバックエンドの出力を比較するテストスイート。
    PyTorchバックエンドを「信頼できる実装」とし、Tritonバックエンドが同じ結果（状態ベクトルと勾配）
    を生成することを保証する。
    """
    def setUp(self):
        """各テストの前に共通のセットアップを実行"""
        # self.n_qubits = n_qubits
        # self.batch_size = batch_size
        self.device = 'cuda:0'
        dtype = self.dtype # 'float32'
        flag_memory_save = False
        self.expected_ctype = torch.complex128 if dtype=='float64' else torch.complex64
        self.expected_dtype = torch.float64 if dtype=='float64' else torch.float32
        # PyTorchバックエンド（比較の基準）
        self.pytorch_sim = FunctionalQuantumSimulator(
            self.n_qubits, device=self.device, backend_type='pytorch', dtype_str=dtype, memory_save_mode=flag_memory_save
        )
        
        # Tritonバックエンド（テスト対象）
        self.triton_sim = FunctionalQuantumSimulator(
            self.n_qubits, device=self.device, backend_type='triton', dtype_str=dtype, 
            memory_save_mode=flag_memory_save
        )
        
        # テスト用の初期状態ベクトルを準備
        # |0...0>状態だと一部のゲート操作が自明な結果になるため、重ね合わせ状態でテストする
        # initial_state = self.pytorch_sim.create_initial_state(self.batch_size)
        # for i in range(self.n_qubits):
        #     initial_state = self.pytorch_sim.apply_H_gate(initial_state, i)
        state_real = 2 * torch.rand(self.batch_size, 2**self.n_qubits, device=self.device, dtype=self.expected_dtype) - 1
        state_imag = 2 * torch.rand(self.batch_size, 2**self.n_qubits, device=self.device, dtype=self.expected_dtype) - 1
        state = torch.complex(state_real, state_imag).to(self.expected_ctype)
        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
        initial_state = state / norm
        initial_state.requires_grad_()
        
        self.initial_state = initial_state.clone().detach()

    def _assert_forward_backward_consistency(self, pytorch_func, triton_func, params: list[Tensor] = []):
        """
        フォワードパス（状態ベクトル）とバックワードパス（勾配）の一貫性をチェックする、
        統一されたヘルパー関数。
        
        1. 常にフォワードパス（出力状態）を比較する。
        2. 常にバックワードパス（入力状態ベクトルへの勾配）を比較する。
        3. パラメータが存在する場合、追加でパラメータへの勾配も比較する。
        """
        if self.expected_ctype == torch.complex64 or self.expected_dtype==torch.float32:
            forward_atol = 1e-5
            backward_atol = 1e-3 if self.batch_size >= 1000 else 1e-4 # 勾配は誤差が大きくなりやすいので、さらに少し緩める
        else: # complex128
            forward_atol = 1e-7
            backward_atol = 1e-7
        # --- 準備：入力テンソルとパラメータに勾配を要求 ---
        # PyTorchバックエンド用
        state_in_pytorch = self.initial_state.clone().requires_grad_()
        params_pytorch = [p.clone().detach().requires_grad_() for p in params]
        
        # Tritonバックエンド用
        state_in_triton = self.initial_state.clone().requires_grad_()
        params_triton = [p.clone().detach().requires_grad_() for p in params]

        # --- 1. フォワードパスの比較 ---
        state_out_pytorch = pytorch_func(state_in_pytorch, *params_pytorch)
        state_out_triton = triton_func(state_in_triton, *params_triton)
        if torch.allclose(state_out_pytorch, state_out_triton, atol=forward_atol) is False:
            torch.set_printoptions(precision=10)
            print(f"state_vec_pytorch: {state_out_pytorch}")
            print(f"state_vec_triton: {state_out_triton}")
        
        self.assertTrue(
            torch.allclose(state_out_pytorch, state_out_triton, atol=forward_atol),
            "Forward pass results (state vectors) do not match."
        )

        # --- 2. バックワードパスの比較 ---
        # 共通の損失関数から逆伝播
        n_rep = self.n_qubits//4
        observable = "ZXIY"*n_rep+"I"*(self.n_qubits & 3)

        loss_triton = self.triton_sim.calc_exp_val(state_out_triton, observable).sum()
        loss_pytorch = self.pytorch_sim.calc_exp_val(state_out_pytorch, observable).sum()
        
        loss_pytorch.backward()
        loss_triton.backward()

        if torch.allclose(state_in_pytorch.grad, state_in_triton.grad, atol=backward_atol) is False:
            torch.set_printoptions(precision=10)
            print(f"grad_pytorch: {state_in_pytorch.grad}")
            print(f"grad_triton: {state_in_triton.grad}")
        # 比較項目A: 入力状態ベクトルへの勾配 (常に実行)
        self.assertTrue(
            torch.allclose(state_in_pytorch.grad, state_in_triton.grad, atol=backward_atol),
            "Gradients w.r.t. the input state vector do not match for ."
        )
        
        # 比較項目B: パラメータへの勾配 (パラメータが存在する場合のみ実行)
        if params:
            for i in range(len(params)):
                if torch.allclose(params_pytorch[i].grad, params_triton[i].grad, atol=backward_atol) is False:
                    torch.set_printoptions(precision=10)
                    print(f"pytorch: {params_pytorch[i].grad}")
                    print(f"triton: {params_triton[i].grad}")
                self.assertTrue(
                    torch.allclose(params_pytorch[i].grad, params_triton[i].grad, atol=backward_atol),
                    f"Gradients w.r.t. parameter {i} do not match."
                )
    
    def test_gate_H(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_H_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_H_gate(s, target_qubit)
            )

    def test_gate_X(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_X_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_X_gate(s, target_qubit)
            )
    def test_gate_sqrtX(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_sqrtX_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_sqrtX_gate(s, target_qubit)
            )
    def test_gate_sqrtXdag(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_sqrtXdag_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_sqrtXdag_gate(s, target_qubit)
            )
    def test_multi_X_gate(self):
        for target_qubit1 in range(self.n_qubits):
            for target_qubit2 in range(self.n_qubits):
                if target_qubit1==target_qubit2:
                    continue
                target_qubit_list = [target_qubit1, target_qubit2]
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_multi_X_gate(s, target_qubit_list),
                    lambda s: self.triton_sim.apply_multi_X_gate(s, target_qubit_list)
                )

    def test_gate_Y(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_Y_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_Y_gate(s, target_qubit)
            )

    def test_gate_sqrtY(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_sqrtY_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_sqrtY_gate(s, target_qubit)
            )

    def test_multi_Y_gate(self):
        for target_qubit1 in range(self.n_qubits):
            for target_qubit2 in range(self.n_qubits):
                if target_qubit1==target_qubit2:
                    continue
                target_qubit_list = [target_qubit1, target_qubit2]
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_multi_Y_gate(s, target_qubit_list),
                    lambda s: self.triton_sim.apply_multi_Y_gate(s, target_qubit_list)
                )

    def test_gate_Z(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_Z_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_Z_gate(s, target_qubit)
            )

    def test_multi_Z_gate(self):
        for target_qubit1 in range(self.n_qubits):
            for target_qubit2 in range(self.n_qubits):
                if target_qubit1==target_qubit2:
                    continue
                target_qubit_list = [target_qubit1, target_qubit2]
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_multi_Z_gate(s, target_qubit_list),
                    lambda s: self.triton_sim.apply_multi_Z_gate(s, target_qubit_list)
                )
    def test_gate_S(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_S_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_S_gate(s, target_qubit)
            )
    def test_gate_Sdag(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_Sdag_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_Sdag_gate(s, target_qubit)
            )
    def test_gate_T(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_T_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_T_gate(s, target_qubit)
            )
    def test_gate_Tdag(self):
        for target_qubit in range(self.n_qubits):
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_Tdag_gate(s, target_qubit),
                lambda s: self.triton_sim.apply_Tdag_gate(s, target_qubit)
            )    
    def test_gate_Rx(self):
        for target_qubit in range(self.n_qubits):
            theta = torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype)
            self._assert_forward_backward_consistency(
                lambda s, t: self.pytorch_sim.apply_Rx_gate(s, t, target_qubit),
                lambda s, t: self.triton_sim.apply_Rx_gate(s, t, target_qubit),
                params=[theta]
            )

    def test_gate_Ry(self):
        for target_qubit in range(self.n_qubits):
            theta = torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype)
            self._assert_forward_backward_consistency(
                lambda s, t: self.pytorch_sim.apply_Ry_gate(s, t, target_qubit),
                lambda s, t: self.triton_sim.apply_Ry_gate(s, t, target_qubit),
                params=[theta]
            )

    def test_gate_Rz(self):
        for target_qubit in range(self.n_qubits):
            theta = torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype)
            self._assert_forward_backward_consistency(
                lambda s, t: self.pytorch_sim.apply_Rz_gate(s, t, target_qubit),
                lambda s, t: self.triton_sim.apply_Rz_gate(s, t, target_qubit),
                params=[theta]
            )

    def test_gate_Rxx(self):
        for t1 in range(self.n_qubits):
            for t2 in range(self.n_qubits):
                if t2==t1:
                    continue
                theta = torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Rxx_gate(s, t, t1, t2),
                    lambda s, t: self.triton_sim.apply_Rxx_gate(s, t, t1, t2),
                    params=[theta]
                )

    def test_gate_Ryy(self):
        for t1 in range(self.n_qubits):
            for t2 in range(self.n_qubits):
                if t2==t1:
                    continue
                theta = torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Ryy_gate(s, t, t1, t2),
                    lambda s, t: self.triton_sim.apply_Ryy_gate(s, t, t1, t2),
                    params=[theta]
                )

    def test_gate_Rzz(self):
        for t1 in range(self.n_qubits):
            for t2 in range(self.n_qubits):
                if t2==t1:
                    continue
                theta = torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Rzz_gate(s, t, t1, t2),
                    lambda s, t: self.triton_sim.apply_Rzz_gate(s, t, t1, t2),
                    params=[theta]
                )

    def test_gate_CNOT(self):
        for control in range(self.n_qubits):
            for target in range(self.n_qubits):
                if control ==target:
                    continue
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_cnot_gate(s, control, target),
                    lambda s: self.triton_sim.apply_cnot_gate(s, control, target)
                )

    def test_gate_CCX(self):
        for targets in itertools.permutations(range(self.n_qubits), 3):
            targets = list(targets)
            c1, c2, t = targets
            self._assert_forward_backward_consistency(
                lambda s: self.pytorch_sim.apply_ccx_gate(s, c1, c2, t),
                lambda s: self.triton_sim.apply_ccx_gate(s, c1, c2, t)
            )

    def test_gate_SWAP(self):
        for target_qubit1 in range(self.n_qubits):
            for target_qubit2 in range(self.n_qubits):
                if target_qubit1==target_qubit2:
                    continue
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_swap_gate(s, target_qubit1, target_qubit2),
                    lambda s: self.triton_sim.apply_swap_gate(s, target_qubit1, target_qubit2)
                )
    
    def test_gate_CZ(self):
        for control in range(self.n_qubits):
            for target in range(self.n_qubits):
                if control ==target:
                    continue
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_cz_gate(s, control, target),
                    lambda s: self.triton_sim.apply_cz_gate(s, control, target)
                )
    
    def test_fused_cz_gate(self):
        ct_list = [random.sample(range(self.n_qubits), 2) for _ in range(2)]
        # control_list, target_list = [0, 1], [2, 3]
        self._assert_forward_backward_consistency(
             lambda s: self.pytorch_sim.apply_fused_cz_gate(s, ct_list),
             lambda s: self.triton_sim.apply_fused_cz_gate(s, ct_list)
        )
        ###
        ct_list = [random.sample(range(self.n_qubits), 2) for _ in range(3)]
        # control_list, target_list = [0, 1, 2], [2, 3, 1]
        self._assert_forward_backward_consistency(
             lambda s: self.pytorch_sim.apply_fused_cz_gate(s, ct_list),
             lambda s: self.triton_sim.apply_fused_cz_gate(s, ct_list)
        )
    def test_fused_cnot_gate(self):
        ct_list = [random.sample(range(self.n_qubits), 2) for _ in range(2)]
        self._assert_forward_backward_consistency(
             lambda s: self.pytorch_sim.apply_fused_cnot_gate(s, ct_list),
             lambda s: self.triton_sim.apply_fused_cnot_gate(s, ct_list)
        )
        ###
        ct_list = [random.sample(range(self.n_qubits), 2) for _ in range(3)]
        self._assert_forward_backward_consistency(
             lambda s: self.pytorch_sim.apply_fused_cnot_gate(s, ct_list),
             lambda s: self.triton_sim.apply_fused_cnot_gate(s, ct_list)
        )

    def test_fused_two_single_qubit_pauli_rotation_gates_1q(self):
        gate_sets = ['rx', 'ry', 'rz']
        for target_qubit in range(self.n_qubits):
            for gate1 in gate_sets:
                for gate2 in gate_sets:
                    gate_names = [gate1, gate2]
                    thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(gate_names))]
                    
                    self._assert_forward_backward_consistency(
                        lambda s, *t: self.pytorch_sim.apply_single_qubit_pauli_rotation_gate_sequence(s, gate_names, target_qubit, list(t)),
                        lambda s, *t: self.triton_sim.apply_single_qubit_pauli_rotation_gate_sequence(s, gate_names, target_qubit, list(t)),
                        params=thetas
                    )

    def test_fused_two_single_qubit_gates_1q(self):
        variational_gates = ['rx', 'ry', 'rz']
        constant_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        gate_methods = variational_gates+constant_gates
        for target_qubit in range(self.n_qubits):
            for gate1 in gate_methods:
                for gate2 in gate_methods:
                    gate_names = [gate1, gate2]
                    n_const_gates = sum([1 if gate in constant_gates else 0 for gate in gate_names])
                    n_gates = len(gate_names)
                    thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(n_gates-n_const_gates)]
                    
                    self._assert_forward_backward_consistency(
                        lambda s, *t: self.pytorch_sim.apply_single_qubit_gate_sequence(s, gate_names, target_qubit, list(t)),
                        lambda s, *t: self.triton_sim.apply_single_qubit_gate_sequence(s, gate_names, target_qubit, list(t)),
                        params=thetas
                    )

    def test_fused_gates_1q(self):
        variational_gates = ['rx', 'ry', 'rz']
        constant_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        gate_methods = variational_gates+constant_gates
        for target_qubit in range(self.n_qubits):
            for gate1 in gate_methods:
                for gate2 in gate_methods:
                    gate_names = [gate1, gate2]
                    n_const_gates = sum([1 if gate in constant_gates else 0 for gate in gate_names])
                    n_gates = len(gate_names)
                    thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(n_gates-n_const_gates)]
                    
                    self._assert_forward_backward_consistency(
                        lambda s, *t: self.pytorch_sim.apply_fused_gates(s, gate_names, [target_qubit]*n_gates, list(t)),
                        lambda s, *t: self.triton_sim.apply_fused_gates(s, gate_names, [target_qubit]*n_gates, list(t)),
                        params=thetas
                    )
        
    def test_fused_pauli_rotation_gates_2q(self):
        gate_methods = ['rx', 'ry', 'rz', 'rxx', 'ryy', 'rzz']
        for gate_names in itertools.product(gate_methods, repeat=2):
            gate_name_list = list(gate_names)
            gate_name1, gate_name2 = gate_name_list
            n_target1 = 2 if gate_name1 in ['rxx', 'ryy', 'rzz'] else 1
            for target_qubits1 in itertools.permutations(range(self.n_qubits), n_target1):
                target_qubit_list1 = list(target_qubits1)
                n_target2 = 2 if gate_name2 in ['rxx', 'ryy', 'rzz'] else 1
                for target_qubits2 in itertools.permutations(range(self.n_qubits), n_target2):
                    target_qubit_list2 = list(target_qubits2)
                    flat_target_qubit_list = target_qubit_list1 + target_qubit_list2
                    unique_target_qubit_list = list(set(flat_target_qubit_list))
                    formatted_target_list = [
                        target_qubit_list1 if n_target1 == 2 else target_qubit_list1[0],
                        target_qubit_list2 if n_target2 == 2 else target_qubit_list2[0]
                    ]
                    if len(unique_target_qubit_list)==2:
                        # print(f" Testing: {gate_name_list} | target=({formatted_target_list}) : ", end="")
                        thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(2)]
                        self._assert_forward_backward_consistency(
                            lambda s, p1, p2: self.pytorch_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2]),
                            lambda s, p1, p2: self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2]),
                            params=thetas
                        )

    def test_fused_two_gates_2q(self):
        variational_controlled_1q_gates = ['crx', 'cry', 'crz']
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['rxx', 'ryy', 'rzz']
        constant_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']

        all_ops = []
        for g in variational_1q_gates + constant_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_controlled_1q_gates + variational_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_two_gates(all_ops)

        for op1, op2 in test_cases:
            print(op1, op2)
            gate_name_list = [op1[0], op2[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]                
            formatted_target_list = [format_target(op1[1]), format_target(op2[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1]))
            if len(unique_target_qubit_list)==2:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_controlled_1q_gates +variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_fused_two_qubit_block(s, gate_name_list, formatted_target_list, list(p)),
                    lambda s, *p: self.triton_sim.apply_fused_two_qubit_block(s, gate_name_list, formatted_target_list, list(p)),
                    params=thetas
                )
        '''
        # 上記が動けば削除
        # gate_methods = variational_1q_gates +variational_2q_gates +variational_controlled_1q_gates +constant_gates
        for gate_names in itertools.product(gate_methods, repeat=2):
            gate_name_list = list(gate_names)
            gate_name1, gate_name2 = gate_name_list
            n_target1 = 2 if gate_name1 in variational_2q_gates+variational_controlled_1q_gates else 1
            for target_qubits1 in itertools.permutations(range(self.n_qubits), n_target1):
                target_qubit_list1 = list(target_qubits1)
                n_target2 = 2 if gate_name2 in variational_2q_gates+variational_controlled_1q_gates else 1
                for target_qubits2 in itertools.permutations(range(self.n_qubits), n_target2):
                    target_qubit_list2 = list(target_qubits2)
                    flat_target_qubit_list = target_qubit_list1 + target_qubit_list2
                    unique_target_qubit_list = list(set(flat_target_qubit_list))
                    formatted_target_list = [
                        target_qubit_list1 if n_target1 == 2 else target_qubit_list1[0],
                        target_qubit_list2 if n_target2 == 2 else target_qubit_list2[0]
                    ]
                    if len(unique_target_qubit_list)==2:
                        v_gate_names = []
                        for g in gate_names:
                            if g in variational_controlled_1q_gates+variational_1q_gates+variational_2q_gates:
                                v_gate_names.append(g)
                        thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                        self._assert_forward_backward_consistency(
                            lambda s, *p: self.pytorch_sim.apply_fused_two_qubit_block(s, gate_name_list, formatted_target_list, list(p)),
                            lambda s, *p: self.triton_sim.apply_fused_two_qubit_block(s, gate_name_list, formatted_target_list, list(p)),
                            params=thetas
                        )
        '''

    def test_fused_gates_2q(self):
        variational_controlled_1q_gates = ['crx', 'cry', 'crz']
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['rxx', 'ryy', 'rzz']
        constant_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']

        all_ops = []
        for g in variational_1q_gates + constant_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_controlled_1q_gates + variational_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_two_gates(all_ops)

        for op1, op2 in test_cases:
            print(op1, op2)
            gate_name_list = [op1[0], op2[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]                
            formatted_target_list = [format_target(op1[1]), format_target(op2[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1]))
            if len(unique_target_qubit_list)==2:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_controlled_1q_gates +variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_fused_gates(s, gate_name_list, formatted_target_list, list(p)),
                    lambda s, *p: self.triton_sim.apply_fused_gates(s, gate_name_list, formatted_target_list, list(p)),
                    params=thetas
                )

    def test_fused_pauli_rotation_gates_3q(self):
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['rxx', 'ryy', 'rzz']

        all_ops = []
        for g in variational_1q_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_three_gates(all_ops)

        for op1, op2, op3 in test_cases:
            print(op1, op2, op3)
            gate_name_list = [op1[0], op2[0], op3[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]
            formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1] +op3[1]))
            if len(unique_target_qubit_list)==3:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, p1, p2, p3: self.pytorch_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2,p3]),
                    lambda s, p1, p2, p3: self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2,p3]),
                    params=thetas
                )
        '''
        # 上記が動けば削除
        gate_methods = variational_1q_gates + variational_2q_gates
        for gate_names in itertools.product(gate_methods, repeat=3):
            gate_name_list = list(gate_names)
            gate_name1, gate_name2, gate_name3 = gate_name_list
            n_target1 = 2 if gate_name1 in variational_2q_gates else 1
            for target_qubits1 in itertools.permutations(range(self.n_qubits), n_target1):
                target_qubit_list1 = list(target_qubits1)
                n_target2 = 2 if gate_name2 in variational_2q_gates else 1
                for target_qubits2 in itertools.permutations(range(self.n_qubits), n_target2):
                    target_qubit_list2 = list(target_qubits2)
                    n_target3 = 2 if gate_name3 in variational_2q_gates else 1
                    for target_qubits3 in itertools.permutations(range(self.n_qubits), n_target3):
                        target_qubit_list3 = list(target_qubits3)
                        flat_target_qubit_list = target_qubit_list1 + target_qubit_list2 + target_qubit_list3
                        unique_target_qubit_list = list(set(flat_target_qubit_list))
                        formatted_target_list = [
                            target_qubit_list1 if n_target1 == 2 else target_qubit_list1[0],
                            target_qubit_list2 if n_target2 == 2 else target_qubit_list2[0],
                            target_qubit_list3 if n_target3 == 2 else target_qubit_list3[0]
                        ]
                        if len(unique_target_qubit_list)==3:
                            thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(3)]
                            self._assert_forward_backward_consistency(
                                lambda s, p1, p2, p3: self.pytorch_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2,p3]),
                                lambda s, p1, p2, p3: self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2,p3]),
                                params=thetas
                            )
        '''
    
    def test_fused_three_gates_3q(self):
        if self.n_qubits < 3:
            return
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['cp', 'crx', 'cry', 'crz', 'rxx', 'ryy', 'rzz']
        constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        constant_2q_gates = ['cnot', 'cz', 'swap']
        constant_3q_gates = ['ccx']

        all_ops = []
        for g in variational_1q_gates + constant_1q_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_2q_gates + constant_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        for g in constant_3q_gates:
            for t in itertools.permutations(range(self.n_qubits), 3):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_three_gates(all_ops)
        for op1, op2, op3 in test_cases:
            print(op1, op2, op3)
            gate_name_list = [op1[0], op2[0], op3[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]
            formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1] +op3[1]))
            if len(unique_target_qubit_list)==3:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_fused_three_qubit_block(s, gate_name_list, formatted_target_list, [*p]),
                    lambda s, *p: self.triton_sim.apply_fused_three_qubit_block(s, gate_name_list, formatted_target_list, [*p]),
                    params=thetas
                )

    def test_fused_gates_3q(self):
        if self.n_qubits < 3:
            return
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['cp', 'crx', 'cry', 'crz', 'rxx', 'ryy', 'rzz']
        constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        constant_2q_gates = ['cnot', 'cz', 'swap']
        constant_3q_gates = ['ccx']

        all_ops = []
        for g in variational_1q_gates + constant_1q_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_2q_gates + constant_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        for g in constant_3q_gates:
            for t in itertools.permutations(range(self.n_qubits), 3):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_three_gates(all_ops)
        for op1, op2, op3 in test_cases:
            print(op1, op2, op3)
            gate_name_list = [op1[0], op2[0], op3[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]
            formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1] +op3[1]))
            if len(unique_target_qubit_list)==3:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_fused_gates(s, gate_name_list, formatted_target_list, [*p]),
                    lambda s, *p: self.triton_sim.apply_fused_gates(s, gate_name_list, formatted_target_list, [*p]),
                    params=thetas
                )
    
    def test_fused_pauli_rotation_gates_4q(self):
        if self.n_qubits < 4:
            return
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['rxx', 'ryy', 'rzz']

        all_ops = []
        for g in variational_1q_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_four_gates(all_ops)

        for op1, op2, op3, op4 in test_cases:
            print(op1, op2, op3, op4)
            gate_name_list = [op1[0], op2[0], op3[0], op4[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]
            
            formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1]), format_target(op4[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1] + op3[1] + op4[1]))
            if len(unique_target_qubit_list)==4:
                # variational gates only
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(gate_name_list))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [*p]),
                    lambda s, *p: self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [*p]),
                    params=thetas
                )
        '''
        gate_methods = variational_1q_gates + variational_2q_gates
        for gate_names in itertools.product(gate_methods, repeat=4):
            gate_name_list = list(gate_names)
            gate_name1, gate_name2, gate_name3, gate_name4 = gate_name_list
            n_target1 = 2 if gate_name1 in variational_2q_gates else 1
            for target_qubits1 in itertools.permutations(range(self.n_qubits), n_target1):
                target_qubit_list1 = list(target_qubits1)
                n_target2 = 2 if gate_name2 in variational_2q_gates else 1
                for target_qubits2 in itertools.permutations(range(self.n_qubits), n_target2):
                    target_qubit_list2 = list(target_qubits2)
                    n_target3 = 2 if gate_name3 in variational_2q_gates else 1
                    for target_qubits3 in itertools.permutations(range(self.n_qubits), n_target3):
                        target_qubit_list3 = list(target_qubits3)
                        n_target4 = 2 if gate_name4 in variational_2q_gates else 1
                        for target_qubits4 in itertools.permutations(range(self.n_qubits), n_target4):
                            target_qubit_list4 = list(target_qubits4)
                            flat_target_qubit_list = target_qubit_list1 + target_qubit_list2 + target_qubit_list3 + target_qubit_list4
                            unique_target_qubit_list = list(set(flat_target_qubit_list))
                            formatted_target_list = [
                                target_qubit_list1 if n_target1 == 2 else target_qubit_list1[0],
                                target_qubit_list2 if n_target2 == 2 else target_qubit_list2[0],
                                target_qubit_list3 if n_target3 == 2 else target_qubit_list3[0],
                                target_qubit_list4 if n_target4 == 2 else target_qubit_list4[0]
                            ]
                            if len(unique_target_qubit_list)==4:
                                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(4)]
                                self._assert_forward_backward_consistency(
                                    lambda s, p1, p2, p3, p4: self.pytorch_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2,p3,p4]),
                                    lambda s, p1, p2, p3, p4: self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence(s, gate_name_list, formatted_target_list, [p1,p2,p3,p4]),
                                    params=thetas
                                )
        '''
    def test_fused_four_gates_4q(self):
        if self.n_qubits < 4:
            return
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['cp', 'crx', 'cry', 'crz', 'rxx', 'ryy', 'rzz']
        constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        constant_2q_gates = ['cnot', 'cz', 'swap']
        constant_3q_gates = ['ccx']

        all_ops = []
        for g in variational_1q_gates + constant_1q_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_2q_gates + constant_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        for g in constant_3q_gates:
            for t in itertools.permutations(range(self.n_qubits), 3):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_four_gates(all_ops)
        for op1, op2, op3, op4 in test_cases:
            gate_name_list = [op1[0], op2[0], op3[0], op4[0]]
            print(op1, op2, op3, op4)
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]
            formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1]), format_target(op4[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1] +op3[1] + op4[1]))
            if len(unique_target_qubit_list)==4:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_fused_four_qubit_block(s, gate_name_list, formatted_target_list, [*p]),
                    lambda s, *p: self.triton_sim.apply_fused_four_qubit_block(s, gate_name_list, formatted_target_list, [*p]),
                    params=thetas
                )

    def test_fused_gates_4q(self):
        if self.n_qubits < 4:
            return
        variational_1q_gates = ['rx', 'ry', 'rz']
        variational_2q_gates = ['cp', 'crx', 'cry', 'crz', 'rxx', 'ryy', 'rzz']
        constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
        constant_2q_gates = ['cnot', 'cz', 'swap']
        constant_3q_gates = ['ccx']

        all_ops = []
        for g in variational_1q_gates + constant_1q_gates:
            for t in itertools.permutations(range(self.n_qubits), 1):
                all_ops.append((g, t))
        for g in variational_2q_gates + constant_2q_gates:
            for t in itertools.permutations(range(self.n_qubits), 2):
                all_ops.append((g, t))
        for g in constant_3q_gates:
            for t in itertools.permutations(range(self.n_qubits), 3):
                all_ops.append((g, t))
        test_cases = make_test_cases_for_four_gates(all_ops)
        for op1, op2, op3, op4 in test_cases:
            gate_name_list = [op1[0], op2[0], op3[0], op4[0]]
            def format_target(t):
                return list(t) if len(t) >= 2 else t[0]
            formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1]), format_target(op4[1])]
            unique_target_qubit_list = list(set(op1[1] + op2[1] +op3[1] + op4[1]))
            if len(unique_target_qubit_list)==4:
                v_gate_names = []
                for g in gate_name_list:
                    if g in variational_1q_gates +variational_2q_gates:
                        v_gate_names.append(g)
                thetas = [torch.randn(self.batch_size, device=self.device, dtype=self.expected_dtype) for _ in range(len(v_gate_names))]
                self._assert_forward_backward_consistency(
                    lambda s, *p: self.pytorch_sim.apply_fused_gates(s, gate_name_list, formatted_target_list, [*p]),
                    lambda s, *p: self.triton_sim.apply_fused_gates(s, gate_name_list, formatted_target_list, [*p]),
                    params=thetas
                )
    
    def test_calc_exp_val(self):
        n_rep = self.n_qubits//4
        observable = "ZXIY"*n_rep+"I"*(self.n_qubits & 3)
        
        state_pytorch = self.pytorch_sim.apply_H_gate(self.initial_state.clone(), 0)
        state_triton = self.triton_sim.apply_H_gate(self.initial_state.clone(), 0)
        
        exp_val_pytorch = self.pytorch_sim.calc_exp_val(state_pytorch, observable)
        exp_val_triton = self.triton_sim.calc_exp_val(state_triton, observable)
        
        self.assertTrue(
            torch.allclose(exp_val_pytorch, exp_val_triton, atol=1e-6),
            "Expectation values do not match."
        )


class TestQuantumSimulatorBackendsRigorously(unittest.TestCase):
    """
    QuantumSimulatorのPyTorchバックエンドとTritonバックエンドの出力を、
    より多様な条件下で徹底的に比較する、強化版テストスイート。
    
    - 量子ビット数、バッチサイズ、データ型、メモリセーブモードをパラメータ化
    - 全ての単一/複数量子ビットの組み合わせをテスト
    - ランダムな初期状態ベクトルを使用
    - ランダムな量子回路によるストレステストを実施
    """

    def _create_random_state(self, n_qubits, batch_size, device, dtype):
        """ランダムな正規化された初期状態ベクトルを生成する"""
        # 実部と虚部を[-1, 1]の範囲でランダムに生成
        state_real = 2 * torch.rand(batch_size, 2**n_qubits, device=device) - 1
        state_imag = 2 * torch.rand(batch_size, 2**n_qubits, device=device) - 1
        state = torch.complex(state_real, state_imag).to(dtype)
        
        # バッチごとに正規化
        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
        return state / norm

    def _setup_simulators(self, n_qubits, batch_size, dtype_str, memory_save_mode, use_random_initial_state=True):
        """テストパラメータに基づき、シミュレータと初期状態をセットアップする"""
        device = 'cuda:0'
        # flag_memory_save = True
        self.expected_dtype_str = 'float64' if dtype_str=='float64' or dtype_str == 'complex128' else 'float32'
        self.expected_dtype = torch.float64 if dtype_str=='float64' or dtype_str == 'complex128' else torch.float32
        self.expected_ctype = torch.complex128 if dtype_str=='float64' or dtype_str == 'complex128' else torch.complex64
        self.memory_save_mode = memory_save_mode
        # PyTorchバックエンド（比較の基準）
        self.pytorch_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='pytorch', dtype_str=self.expected_dtype_str
        )
        
        # Tritonバックエンド（テスト対象）
        self.triton_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='triton', dtype_str=self.expected_dtype_str, 
            memory_save_mode=memory_save_mode
        )

        if use_random_initial_state:
            self.initial_state = self._create_random_state(n_qubits, batch_size, device, self.expected_ctype)
        else:
            # 元のテストと同様に、|++++...> 状態から開始
            initial_state = self.pytorch_sim.create_initial_state(batch_size)
            for i in range(n_qubits):
                initial_state = self.pytorch_sim.apply_H_gate(initial_state, i)
            self.initial_state = initial_state.clone().detach()
        
        self.batch_size = batch_size
        self.n_qubits = n_qubits

    def _assert_forward_backward_consistency(self, pytorch_func, triton_func, params: list[Tensor] = []):
        """
        フォワードパス（状態ベクトル）とバックワードパス（勾配）の一貫性をチェックするヘルパー関数
        (元のコードから流用・強化)
        """
        if self.memory_save_mode:
            # float32 -> bfloat16 -> float32 の変換誤差を許容する
            forward_atol = 1e-5
            backward_atol = 1e-2 # 勾配は特に誤差が大きくなる
        elif self.expected_ctype == torch.complex64:
            # float32の機械イプシロン(1.19e-7)より少し大きい値に設定
            forward_atol = 1e-5 
            # 勾配計算は誤差が蓄積・増幅しやすいため、さらに緩める
            backward_atol = 1e-4 
        else: # complex128 (倍精度)
            # float64の機械イプシロン(2.22e-16)に対して十分に大きい値
            forward_atol = 1e-8
            backward_atol = 1e-8
        
        # 準備：入力テンソルとパラメータに勾配を要求
        state_in_pytorch = self.initial_state.clone().requires_grad_()
        params_pytorch = [p.clone().detach().requires_grad_() for p in params]
        
        state_in_triton = self.initial_state.clone().requires_grad_()
        params_triton = [p.clone().detach().requires_grad_() for p in params]

        # 1. フォワードパスの比較
        state_out_pytorch = pytorch_func(state_in_pytorch, *params_pytorch)
        state_out_triton = triton_func(state_in_triton, *params_triton)
        
        self.assertTrue(
            torch.allclose(state_out_pytorch, state_out_triton, atol=forward_atol),
            "Forward pass results (state vectors) do not match."
        )

        # 2. バックワードパスの比較
        # 勾配計算の基点となるランダムなベクトルを生成
        grad_output = self._create_random_state(self.n_qubits, self.batch_size, self.initial_state.device, self.expected_ctype)
        
        state_out_pytorch.backward(gradient=grad_output)
        state_out_triton.backward(gradient=grad_output)

        # 比較A: 入力状態ベクトルへの勾配
        self.assertTrue(
            torch.allclose(state_in_pytorch.grad, state_in_triton.grad, atol=backward_atol),
            f"Gradients w.r.t. the input state vector do not match. dtype: {self.expected_dtype_str}, memory_save_mode: {self.memory_save_mode}"
        )
        
        # 比較B: パラメータへの勾配
        if params:
            for i in range(len(params)):
                self.assertTrue(
                    torch.allclose(params_pytorch[i].grad, params_triton[i].grad, atol=backward_atol),
                    f"Gradients w.r.t. parameter {i} do not match. dtype: {self.expected_dtype_str}, memory_save_mode: {self.memory_save_mode}"
                )

    # --- パラメータ化されたテストケース ---

    # テストの組み合わせを定義
    # (n_qubits, batch_size, dtype, memory_save)
    test_configurations = [
        (4, 1, 'complex64', False),
        (5, 2, 'complex64', True),
        (6, 4, 'complex128', False),
        (7, 3, 'complex128', True),
        (16, 3, 'complex64', False), 
        (20, 2, 'complex64', False), 
        (23, 1, 'complex64', False), 
    ]
    @parameterized.expand(test_configurations)
    def test_single_qubit_gates(self, n_qubits, batch_size, dtype, memory_save):
        """全ての単一量子ビットゲートを、全ての量子ビットに対してテストする"""
        for target_qubit in range(n_qubits):
            with self.subTest(gate="H", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_H_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_H_gate(s, target_qubit)
                )
            with self.subTest(gate="X", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_X_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_X_gate(s, target_qubit)
                )
            with self.subTest(gate="Y", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_Y_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_Y_gate(s, target_qubit)
                )
            with self.subTest(gate="Z", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_Z_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_Z_gate(s, target_qubit)
                )
            with self.subTest(gate="S", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_S_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_S_gate(s, target_qubit)
                )
            with self.subTest(gate="Sdag", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_Sdag_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_Sdag_gate(s, target_qubit)
                )
            with self.subTest(gate="T", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_T_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_T_gate(s, target_qubit)
                )
            with self.subTest(gate="Tdag", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_Tdag_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_Tdag_gate(s, target_qubit)
                )
            with self.subTest(gate="sqrtX", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_sqrtX_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_sqrtX_gate(s, target_qubit)
                )
            with self.subTest(gate="sqrtXdag", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_sqrtXdag_gate(s, target_qubit),
                    lambda s: self.triton_sim.apply_sqrtXdag_gate(s, target_qubit)
                )

    @parameterized.expand(test_configurations)
    def test_1q_pauli_rotations(self, n_qubits, batch_size, dtype, memory_save):
        self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
        """全ての回転ゲートを、全ての量子ビットに対してテストする"""
        for target_qubit in range(n_qubits):
            theta = torch.randn(batch_size, device='cuda:0', dtype=self.expected_dtype)
            with self.subTest(gate="Rx", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Rx_gate(s, t, target_qubit),
                    lambda s, t: self.triton_sim.apply_Rx_gate(s, t, target_qubit),
                    params=[theta]
                )
            with self.subTest(gate="Ry", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Ry_gate(s, t, target_qubit),
                    lambda s, t: self.triton_sim.apply_Ry_gate(s, t, target_qubit),
                    params=[theta]
                )
            with self.subTest(gate="Rz", target=target_qubit):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Rz_gate(s, t, target_qubit),
                    lambda s, t: self.triton_sim.apply_Rz_gate(s, t, target_qubit),
                    params=[theta]
                )

    @parameterized.expand(test_configurations)
    def test_2q_pauli_rotations(self, n_qubits, batch_size, dtype, memory_save):
        self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
        """全ての回転ゲートを、全ての量子ビットに対してテストする"""
        for t1, t2 in permutations(range(n_qubits),2):
            theta = torch.randn(batch_size, device='cuda:0', dtype=self.expected_dtype)
            with self.subTest(gate="Rxx", target_qubit1=t1, target_qubit2=t2):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Rxx_gate(s, t, t1, t2),
                    lambda s, t: self.triton_sim.apply_Rxx_gate(s, t, t1, t2),
                    params=[theta]
                )
            with self.subTest(gate="Ryy", target_qubit1=t1, target_qubit2=t2):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Ryy_gate(s, t, t1, t2),
                    lambda s, t: self.triton_sim.apply_Ryy_gate(s, t, t1, t2),
                    params=[theta]
                )
            with self.subTest(gate="Rzz", target_qubit1=t1, target_qubit2=t2):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, t: self.pytorch_sim.apply_Rzz_gate(s, t, t1, t2),
                    lambda s, t: self.triton_sim.apply_Rzz_gate(s, t, t1, t2),
                    params=[theta]
                )

    @parameterized.expand(test_configurations)
    def test_controlled_1q_pauli_rotations(self, n_qubits, batch_size, dtype, memory_save):
        self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
        for c, t  in permutations(range(n_qubits), 2):
            theta = torch.randn(batch_size, device='cuda:0', dtype=self.expected_dtype)
            with self.subTest(gate="crx", control_qubit=c, target_qubit=t):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, p: self.pytorch_sim.apply_crx_gate(s, p, c, t),
                    lambda s, p: self.triton_sim.apply_crx_gate(s, p, c, t),
                    params=[theta]
                )
            with self.subTest(gate="cry", control_qubit=c, target_qubit=t):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, p: self.pytorch_sim.apply_cry_gate(s, p, c, t),
                    lambda s, p: self.triton_sim.apply_cry_gate(s, p, c, t),
                    params=[theta]
                )
            with self.subTest(gate="crz", control_qubit=c, target_qubit=t):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s, p: self.pytorch_sim.apply_crz_gate(s, p, c, t),
                    lambda s, p: self.triton_sim.apply_crz_gate(s, p, c, t),
                    params=[theta]
                )

    @parameterized.expand(test_configurations)
    def test_two_qubit_gates(self, n_qubits, batch_size, dtype, memory_save):
        """全ての2量子ビットゲートを、全ての量子ビットペアに対してテストする"""
        for control_qubit, target_qubit in combinations(range(n_qubits), 2):
            # control > target と target > control の両方をテスト
            for c, t in [(control_qubit, target_qubit), (target_qubit, control_qubit)]:
                with self.subTest(gate="CNOT", control=c, target=t):
                    self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                    self._assert_forward_backward_consistency(
                        lambda s: self.pytorch_sim.apply_cnot_gate(s, c, t),
                        lambda s: self.triton_sim.apply_cnot_gate(s, c, t)
                    )
                with self.subTest(gate="CZ", control=c, target=t):
                    self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                    self._assert_forward_backward_consistency(
                        lambda s: self.pytorch_sim.apply_cz_gate(s, c, t),
                        lambda s: self.triton_sim.apply_cz_gate(s, c, t)
                    )
                with self.subTest(gate="SWAP", q1=c, q2=t):
                    self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                    self._assert_forward_backward_consistency(
                        lambda s: self.pytorch_sim.apply_swap_gate(s, c, t),
                        lambda s: self.triton_sim.apply_swap_gate(s, c, t)
                    )

    @parameterized.expand(test_configurations)
    def test_three_qubit_gates(self, n_qubits, batch_size, dtype, memory_save):
        for c1, c2, t in permutations(range(n_qubits), 3):
            with self.subTest(gate="CCX", control_qubit1=c1, control_qubit2=c2, target_qubit=t):
                self._setup_simulators(n_qubits, batch_size, dtype, memory_save)
                self._assert_forward_backward_consistency(
                    lambda s: self.pytorch_sim.apply_ccx_gate(s, c1, c2, t),
                    lambda s: self.triton_sim.apply_ccx_gate(s, c1, c2, t)
                )
    
    @parameterized.expand([
        # (n_qubits, batch_size, dtype, memory_save, depth, seed)
        (4, 200, 'complex64', False, 20, 0),
        (4, 100, 'complex64', True, 20, 1),
        (6, 10, 'complex128', False, 30, 2),
        (6, 20, 'complex128', True, 30, 3),
        (11, 10, 'complex64', False, 20, 0),
        (16, 3, 'complex64', False, 20, 0),
        (21, 2, 'complex64', False, 20, 0),
    ])
    def test_random_circuit_stress_test(self, n_qubits, batch_size, dtype, memory_save, depth, seed):
        self._setup_simulators(n_qubits, batch_size, dtype, memory_save, use_random_initial_state=True)
        random.seed(seed)
        torch.manual_seed(seed)

        # 回路とパラメータを生成
        circuit_ops = []
        params_list = []
        for _ in range(depth):
            gate_type = random.choice(['single_param', 'single_noparam', 'single_param_2q', 'two_const', 'c_1qgate', 'ccx'])
            if gate_type == 'single_param' and n_qubits > 0:
                gate = random.choice(['Rx', 'Ry', 'Rz'])
                target = random.randrange(n_qubits)
                param = torch.randn(batch_size, device='cuda:0', dtype=self.expected_dtype, requires_grad=True)
                circuit_ops.append({'gate': gate, 'targets': [target]})
                params_list.append(param)
            elif gate_type == 'single_noparam' and n_qubits > 0:
                gate = random.choice(['H', 'X', 'Y', 'Z', 'S', 'T', 'Sdag', 'Tdag', 'sqrtX', 'sqrtXdag'])
                target = random.randrange(n_qubits)
                circuit_ops.append({'gate': gate, 'targets': [target]})
            elif gate_type == 'single_param_2q' and n_qubits > 1:
                gate = random.choice(['Rxx', 'Ryy', 'Rzz'])
                q1, q2 = random.sample(range(n_qubits), 2)
                param = torch.randn(batch_size, device='cuda:0', dtype=self.expected_dtype, requires_grad=True)
                circuit_ops.append({'gate': gate, 'targets': [q1, q2]})
                params_list.append(param)
            elif gate_type == 'two_const' and n_qubits > 1:
                gate = random.choice(['CNOT', 'CZ', 'SWAP'])
                q1, q2 = random.sample(range(n_qubits), 2)
                circuit_ops.append({'gate': gate, 'targets': [q1, q2]})
            elif gate_type == 'c_1qgate' and n_qubits>1:
                gate = random.choice(['crx','cry','crz'])
                q1, q2 = random.sample(range(n_qubits), 2)
                param = torch.randn(batch_size, device='cuda:0', dtype=self.expected_dtype, requires_grad=True)
                circuit_ops.append({'gate': gate, 'targets': [q1, q2]})
                params_list.append(param)
            elif gate_type=='ccx' and n_qubits>2:
                gate = 'ccx'
                q1, q2, q3 = random.sample(range(n_qubits), 3)
                circuit_ops.append({'gate': gate, 'targets': [q1, q2, q3]})

        def apply_circuit(state_vec, sim, params):
            param_idx = 0
            for op in circuit_ops:
                gate = op['gate']
                targets = op['targets']
                if gate == 'Rx':
                    state_vec = sim.apply_Rx_gate(state_vec, params[param_idx], targets[0])
                    param_idx += 1
                elif gate == 'Ry':
                    state_vec = sim.apply_Ry_gate(state_vec, params[param_idx], targets[0])
                    param_idx += 1
                elif gate == 'Rz':
                    state_vec = sim.apply_Rz_gate(state_vec, params[param_idx], targets[0])
                    param_idx += 1
                elif gate == 'Rxx':
                    state_vec = sim.apply_Rxx_gate(state_vec, params[param_idx], targets[0], targets[1])
                    param_idx += 1
                elif gate == 'Ryy':
                    state_vec = sim.apply_Ryy_gate(state_vec, params[param_idx], targets[0], targets[1])
                    param_idx += 1
                elif gate == 'Rzz':
                    state_vec = sim.apply_Rzz_gate(state_vec, params[param_idx], targets[0], targets[1])
                    param_idx += 1
                elif gate == 'crx':
                    state_vec = sim.apply_crx_gate(state_vec, params[param_idx], targets[0], targets[1])
                    param_idx += 1
                elif gate == 'cry':
                    state_vec = sim.apply_cry_gate(state_vec, params[param_idx], targets[0], targets[1])
                    param_idx += 1
                elif gate == 'crz':
                    state_vec = sim.apply_crz_gate(state_vec, params[param_idx], targets[0], targets[1])
                    param_idx += 1
                elif gate == 'H':
                    state_vec = sim.apply_H_gate(state_vec, targets[0])
                elif gate == 'X':
                    state_vec = sim.apply_X_gate(state_vec, targets[0])
                elif gate == 'Y':
                    state_vec = sim.apply_Y_gate(state_vec, targets[0])
                elif gate == 'Z':
                    state_vec = sim.apply_Z_gate(state_vec, targets[0])
                elif gate == 'S':
                    state_vec = sim.apply_S_gate(state_vec, targets[0])
                elif gate == 'T':
                    state_vec = sim.apply_T_gate(state_vec, targets[0])
                elif gate == 'Sdag':
                    state_vec = sim.apply_Sdag_gate(state_vec, targets[0])
                elif gate == 'Tdag':
                    state_vec = sim.apply_Tdag_gate(state_vec, targets[0])
                elif gate == 'sqrtX':
                    state_vec = sim.apply_sqrtX_gate(state_vec, targets[0])
                elif gate == 'sqrtXdag':
                    state_vec = sim.apply_sqrtXdag_gate(state_vec, targets[0])
                elif gate == 'CNOT':
                    state_vec = sim.apply_cnot_gate(state_vec, targets[0], targets[1])
                elif gate == 'CZ':
                    state_vec = sim.apply_cz_gate(state_vec, targets[0], targets[1])
                elif gate == 'SWAP':
                    state_vec = sim.apply_swap_gate(state_vec, targets[0], targets[1])
                elif gate == 'ccx':
                    state_vec = sim.apply_ccx_gate(state_vec, targets[0], targets[1], targets[2])
            return state_vec

        # PyTorchとTritonの両方で回路を実行し、一貫性をチェック
        self._assert_forward_backward_consistency(
            lambda s, *p: apply_circuit(s, self.pytorch_sim, list(p)),
            lambda s, *p: apply_circuit(s, self.triton_sim, list(p)),
            params=params_list
        )



if __name__ == '__main__':
    #torch.cuda.init()
    #print(torch.cuda.is_available())
    unittest.main(verbosity=2, failfast=True)
    # suite = unittest.TestSuite()
    # suite.addTest(unittest.makeSuite(TestQuantumSimulatorBackends)) 
    # suite.addTest(unittest.makeSuite(TestQuantumSimulatorBackendsRigorously))
    # runner = unittest.TextTestRunner()
    # runner.run(suite)
