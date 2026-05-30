from triton_qml.simulator import FunctionalQuantumSimulator
import torch
from torch.autograd import gradcheck
import itertools


n_qubits = 5
n_batch = 5
flag_simple_test = False

simulator = FunctionalQuantumSimulator( n_qubits, device='cuda:0', dtype_str='float64')


gate_methods = ['rx', 'ry', 'rz', 'rxx', 'ryy', 'rzz']
for gate_names in itertools.product(gate_methods, repeat=4):
    gate_name_list = list(gate_names)
    gate_name1, gate_name2, gate_name3, gate_name4 = gate_name_list
    n_target1 = 2 if gate_name1 in ['rxx', 'ryy', 'rzz'] else 1
    for target_qubits1 in itertools.permutations(range(n_qubits), n_target1):
        target_qubit_list1 = list(target_qubits1)
        n_target2 = 2 if gate_name2 in ['rxx', 'ryy', 'rzz'] else 1
        for target_qubits2 in itertools.permutations(range(n_qubits), n_target2):
            target_qubit_list2 = list(target_qubits2)
            n_target3 = 2 if gate_name3 in ['rxx', 'ryy', 'rzz'] else 1
            for target_qubits3 in itertools.permutations(range(n_qubits), n_target3):
                target_qubit_list3 = list(target_qubits3)
                n_target4 = 2 if gate_name4 in ['rxx', 'ryy', 'rzz'] else 1
                for target_qubits4 in itertools.permutations(range(n_qubits), n_target4):
                    target_qubit_list4 = list(target_qubits4)
                    flat_target_qubit_list = target_qubit_list1 + target_qubit_list2 + target_qubit_list3 + target_qubit_list4
                    unique_target_qubit_list = list(set(flat_target_qubit_list))
                    if len(unique_target_qubit_list)!=4:
                        continue
                    formatted_target_list = [
                        target_qubit_list1 if n_target1 == 2 else target_qubit_list1[0],
                        target_qubit_list2 if n_target2 == 2 else target_qubit_list2[0],
                        target_qubit_list3 if n_target3 == 2 else target_qubit_list3[0],
                        target_qubit_list4 if n_target4 == 2 else target_qubit_list4[0]
                    ]
                    if flag_simple_test:
                        batch_patterns = [(1, 1, 1, 1)]
                    else:
                        batch_patterns = itertools.product([1,n_batch], repeat=4)
                    for b1, b2, b3, b4 in batch_patterns:
                        print(f" Testing: {gate_name_list} | target=({formatted_target_list}) | n_target_wires=({len(unique_target_qubit_list)}) | batch_size=({b1}, {b2}, {b3}, {b4}) : ", end="")
                        theta1 = torch.rand(b1, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta2 = torch.rand(b2, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta3 = torch.rand(b3, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta4 = torch.rand(b4, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                        state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                        state = torch.complex(state_real, state_imag).to(torch.complex128)
                        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
                        vec = state / norm
                        vec.requires_grad_()
                        def test_func(vec, *params):
                            return simulator.apply_1q2q_pauli_rotation_gate_sequence(vec, gate_name_list, formatted_target_list, [*params])
                        # print(len(gate_name_list), gate_name_list)
                        # print(len(gate_params_list), gate_params_list)
                        try:
                            test_passed = gradcheck(test_func, (vec, theta1, theta2, theta3, theta4), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
                            print(f"Passed")
                        except Exception as e:
                            print(f"FAILED")
                            print(f"Error: {e}")
                            raise
                            # import pdb; pdb.set_trace()
