from triton_qml.simulator import FunctionalQuantumSimulator
import torch
from torch.autograd import gradcheck

n_qubits = 4
n_batch = 5
flag_simple_test = False

if flag_simple_test:
    batch_patterns = [(1, 1)]
else:
    batch_patterns = [
        (1, 1), 
        (n_batch, 1), 
        (1, n_batch), 
        (n_batch, n_batch)
    ]

simulator = FunctionalQuantumSimulator( n_qubits, device='cuda:0', dtype_str='float64')


variational_1q_gates = ['rx', 'ry', 'rz']
variational_2q_gates = ['rxx', 'ryy', 'rzz', 'crx', 'cry', 'crz', 'cp']
constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
constant_2q_gates = ['cnot', 'cz', 'swap']

gate_methods = variational_1q_gates +variational_2q_gates + constant_1q_gates + constant_2q_gates
for gate_name1 in gate_methods:
    for gate_name2 in gate_methods:
        print(f" Testing: {gate_name1}-{gate_name2} ")
        gate_name_list = [gate_name1, gate_name2]
        for i in range(n_qubits):
            for j in range(n_qubits):
                if i==j:
                    continue
                for b1, b2 in batch_patterns:
                    theta_list = []
                    target_qubit_list = []
                    if gate_name1 in ['rxx','ryy','rzz', 'cnot', 'cz', 'swap', 'crx', 'cry', 'crz', 'cp']:
                        target_qubit_list.append([i,j])
                    else:
                        target_qubit_list.append(i)
                    if gate_name1 in ['rx', 'ry', 'rz','rxx','ryy','rzz', 'crx', 'cry', 'crz', 'cp']:
                        theta = torch.rand(b1, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta_list.append(theta)
                    
                    if gate_name2 in ['rxx','ryy','rzz', 'cnot', 'cz', 'swap', 'crx', 'cry', 'crz', 'cp']:
                        target_qubit_list.append([i,j])
                    else:
                        target_qubit_list.append(j)
                    if gate_name2 in ['rx', 'ry', 'rz','rxx','ryy','rzz', 'crx', 'cry', 'crz', 'cp']:
                        theta = torch.rand(b2, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta_list.append(theta)
                    
                    print(f" Testing: {gate_name_list} | target=({target_qubit_list}) | batch_size=({b1}, {b2}) : ", end="")
                    state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                    state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                    state = torch.complex(state_real, state_imag).to(torch.complex128)
                    norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
                    vec = state / norm
                    vec.requires_grad_()
                    def test_func(vec, *params):
                        return simulator.apply_fused_two_qubit_block(vec, gate_name_list, target_qubit_list, [*params])
                    # print(len(gate_name_list), gate_name_list)
                    # print(len(gate_params_list), gate_params_list)
                    try:
                        test_passed = gradcheck(test_func, (vec, *theta_list), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
                        print(f"Passed")
                    except Exception as e:
                        print(f"FAILED")
                        print(f"Error: {e}")
                        raise
                        # import pdb; pdb.set_trace()
