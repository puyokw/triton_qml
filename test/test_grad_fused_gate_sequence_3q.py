from triton_qml.simulator import FunctionalQuantumSimulator
import torch
from torch.autograd import gradcheck
import itertools

n_qubits = 4
n_batch = 5
flag_simple_test = True

if flag_simple_test:
    batch_patterns = [(1, 1, 1)]
else:
    batch_patterns = [
        (1, 1, 1), (1, n_batch, 1), (1, 1, n_batch), (1, n_batch, n_batch),
        (n_batch, 1, 1), (n_batch, n_batch, 1), (n_batch, 1, n_batch), (n_batch, n_batch, n_batch)
    ]

simulator = FunctionalQuantumSimulator( n_qubits, device='cuda:0', dtype_str='float64')


variational_1q_gates = ['rx', 'ry', 'rz']
variational_2q_gates = ['rxx', 'ryy', 'rzz', 'crx', 'cry', 'crz', 'cp']
constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
constant_2q_gates = ['cnot', 'cz', 'swap']
# constant_3q_gates = ['toffoli']

gate_methods = variational_1q_gates +variational_2q_gates + constant_1q_gates + constant_2q_gates
for gate_names in itertools.product(gate_methods, repeat=3):
    gate_name_list = list(gate_names)
    gate_name1, gate_name2, gate_name3 = gate_name_list
    n_target1 = 2 if gate_name1 in variational_2q_gates+constant_2q_gates else 1
    for target_qubits1 in itertools.permutations(range(n_qubits), n_target1):
        target_qubit_list1 = list(target_qubits1)
        n_target2 = 2 if gate_name2 in variational_2q_gates+constant_2q_gates else 1
        for target_qubits2 in itertools.permutations(range(n_qubits), n_target2):
            target_qubit_list2 = list(target_qubits2)
            n_target3 = 2 if gate_name3 in variational_2q_gates+constant_2q_gates else 1
            for target_qubits3 in itertools.permutations(range(n_qubits), n_target3):
                target_qubit_list3 = list(target_qubits3)
                flat_target_qubit_list = target_qubit_list1 + target_qubit_list2 + target_qubit_list3
                unique_target_qubit_list = list(set(flat_target_qubit_list))
                if len(unique_target_qubit_list)!=3:
                    continue
                formatted_target_list = [
                    target_qubit_list1 if n_target1 == 2 else target_qubit_list1[0],
                    target_qubit_list2 if n_target2 == 2 else target_qubit_list2[0],
                    target_qubit_list3 if n_target3 == 2 else target_qubit_list3[0]
                ]
                for b1, b2, b3 in batch_patterns:
                    print(f" Testing: {gate_name_list} | target=({formatted_target_list}) | n_target_wires=({len(unique_target_qubit_list)}) | batch_size=({b1}, {b2}, {b3}) : ", end="")
                    theta1 = torch.rand(b1, dtype=torch.float64, device='cuda:0', requires_grad=True)
                    theta2 = torch.rand(b2, dtype=torch.float64, device='cuda:0', requires_grad=True)
                    theta3 = torch.rand(b3, dtype=torch.float64, device='cuda:0', requires_grad=True)
                    state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                    state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                    state = torch.complex(state_real, state_imag).to(torch.complex128)
                    norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
                    vec = state / norm
                    vec.requires_grad_()
                    def test_func(vec, *params):
                        return simulator.apply_fused_three_qubit_block(vec, gate_name_list, formatted_target_list, [*params])
                    # print(len(gate_name_list), gate_name_list)
                    # print(len(gate_params_list), gate_params_list)
                    try:
                        test_passed = gradcheck(test_func, (vec, theta1, theta2, theta3), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
                        print(f"Passed")
                    except Exception as e:
                        print(f"FAILED")
                        print(f"Error: {e}")
                        raise
                        # import pdb; pdb.set_trace()
