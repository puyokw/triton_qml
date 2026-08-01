import torch
import torch.utils.checkpoint as checkpoint
from functools import partial
import triton
import triton.testing
import pandas as pd
import gc
from triton_qml.simulator import FunctionalQuantumSimulator

import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

n_gpu = torch.cuda.device_count()
print(n_gpu)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print([torch.cuda.get_device_name('cuda:'+str(i)) for i in range(n_gpu)])
current_device_name = torch.cuda.get_device_name('cuda:0')

dtype = 'float32'
# flag_memory_save = False
expected_dtype = torch.float64 if dtype=='float64' else torch.float32

class PytorchNativeCircuit(torch.nn.Module):
    def __init__(self, n_qubits, obs, max_depth, block_size, flag_memory_save):
        super().__init__()
        self.obs = obs
        self.pytorch_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='pytorch', dtype_str=dtype, memory_save_mode=flag_memory_save
        )
        self.max_depth = max_depth
        self.block_size = block_size
        self.theta = torch.nn.Parameter(torch.randn(3*n_qubits*max_depth))
        # self.n_fusion_gates = n_fusion_gates
    def forward(self, state_vec):
        def hea_block(state_vec, s_idx):
            for j in range(self.block_size):
                for i in range(n_qubits):
                    state_vec = self.pytorch_sim.apply_Rx_gate(state_vec, self.theta[3*i+0+j*3*n_qubits+s_idx], i)
                    state_vec = self.pytorch_sim.apply_Ry_gate(state_vec, self.theta[3*i+1+j*3*n_qubits+s_idx], i)
                    state_vec = self.pytorch_sim.apply_Rz_gate(state_vec, self.theta[3*i+2+j*3*n_qubits+s_idx], i)
                for i in range(n_qubits):
                    state_vec = self.pytorch_sim.apply_cz_gate(state_vec, i, (i+1)%n_qubits)
            return state_vec
        for d in range(self.max_depth//self.block_size):
            state_vec = checkpoint.checkpoint(hea_block, state_vec, 3*n_qubits*d*self.block_size, use_reentrant=False)
        exp_val = self.pytorch_sim.calc_exp_val(state_vec, observable=self.obs)
        return exp_val

# --- Triton Fused バージョンのモデル ---
class TritonFusedCircuit(torch.nn.Module):
    def __init__(self, n_qubits, obs, max_depth, block_size, flag_memory_save):
        super().__init__()
        self.obs = obs
        self.triton_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='triton', dtype_str=dtype, 
            memory_save_mode=flag_memory_save
        )
        self.max_depth = max_depth
        self.block_size = block_size
        self.theta = torch.nn.Parameter(torch.randn(3*n_qubits*max_depth))
        # self.n_fusion_gates = n_fusion_gates
        
    def forward(self, state_vec):
        def hea_block(state_vec, s_idx):
            n_fused_block = 4
            gate_set = ["rx","ry","rz"]
            for b in range(self.block_size):
                for i in range(n_qubits//n_fused_block):
                    state_vec = self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence( 
                        state_vec, 
                        [[gate_set[k], 
                          j+n_fused_block*i, 
                          self.theta[3*n_qubits*b+s_idx+ 3*n_fused_block*i+3*j+k]
                          ] for j in range(n_fused_block) for k in range(3)]
                    )
                if (n_qubits%n_fused_block)==3:
                    state_vec = self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence( 
                        state_vec, 
                        [[gate_set[k], 
                          n_qubits-3+j, 
                          self.theta[3*n_qubits*b+s_idx+ 3*n_qubits-9+3*j+k]
                          ] for j in range(3) for k in range(3)]
                    )
                elif (n_qubits%n_fused_block)==2:
                    state_vec = self.triton_sim.apply_1q2q_pauli_rotation_gate_sequence( 
                        state_vec, 
                        [[gate_set[k], 
                          n_qubits-2+j, 
                          self.theta[3*n_qubits*b+s_idx+ 3*n_qubits-6+3*j+k]
                          ] for j in range(2) for k in range(3)]
                    )
                elif (n_qubits%n_fused_block)==1:
                    i=n_qubits-1
                    state_vec = self.triton_sim.apply_single_qubit_gate_sequence(
                        state_vec, 
                        ["rx", "ry", "rz"], 
                        n_qubits-1, 
                        [self.theta[b*3*n_qubits+s_idx+ 3*n_qubits-3], self.theta[b*3*n_qubits+s_idx+ 3*n_qubits-2], self.theta[b*3*n_qubits+s_idx+ 3*n_qubits-1]])
            state_vec = self.triton_sim.apply_fused_cz_gate(state_vec, [ [i, (i+1)%n_qubits] for i in range(n_qubits)])
            return state_vec
        for d in range(self.max_depth//self.block_size):
            state_vec = checkpoint.checkpoint(hea_block, state_vec, 3*n_qubits*d*self.block_size, use_reentrant=False)
        exp_val = self.triton_sim.calc_exp_val(state_vec, self.obs)
        return exp_val

def _create_random_state(n_qubits, batch_size, device, dtype):
    """ランダムな正規化された初期状態ベクトルを生成する"""
    # 実部と虚部を[-1, 1]の範囲でランダムに生成
    state_real = 2 * torch.rand(batch_size, 2**n_qubits, device=device) - 1
    state_imag = 2 * torch.rand(batch_size, 2**n_qubits, device=device) - 1
    state = torch.complex(state_real, state_imag).to(dtype)
    
    # バッチごとに正規化
    norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
    return state / norm


def run_benchmark(n_qubits, model_class, observable, max_depth, block_size, flag_memory_save, device='cuda'):    
    # モデルの準備
    torch.cuda.empty_cache()
    gc.collect()
    model = model_class(n_qubits, observable, max_depth, block_size, flag_memory_save).to(device)
    
    batch_size = 1 # estimate_max_batch_size(n_qubits, model, device)
    
    # 入力データの準備
    dtype_c = torch.complex64
    initial_state = _create_random_state(n_qubits, batch_size, device, dtype_c)

    def func_to_run():
        output_state = model(initial_state)
        output_state.sum().backward()
    
    ms = triton.testing.do_bench(func_to_run, rep=1000, return_mode="median")

    torch.cuda.reset_peak_memory_stats(device)
    func_to_run()
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
    
    return {
        "Batch Size": batch_size,
        "Time (ms)": ms,
        "Peak Memory (MB)": peak_mem_mb
    }

# --- メインの実行部分 ---
implementations = {
    "PyTorch Native": PytorchNativeCircuit,
    "Triton Fused": TritonFusedCircuit,
    "Triton Fused(mem save)": TritonFusedCircuit,
}

n_qubits = 20
max_depth = 100
block_size_list = [1, 2, 4, 5, 10, 20, 50, 100]
results_list = []

print("Running benchmarks (Forward + Backward)...")
obs = "IXYZ"*(n_qubits//4)+"IXYZ"[:(n_qubits%4)]
for block_size in block_size_list:
    for name, model_cls in implementations.items():
        flag_memory_save = True if name=="Triton Fused(mem save)" else False
        try:
            result = run_benchmark(n_qubits, model_cls, obs, max_depth, block_size, flag_memory_save, device=device)
            result["n_qubits"] = n_qubits
            result["Implementation"] = name
            result["depth"] = max_depth
            result["block_size"] = block_size
            results_list.append(result)
            print(f"{n_qubits}qubits:  {name}: Batch={result['Batch Size']}, depth={result['depth']}, block_size={result['block_size']}, "+\
                    f"latency={result['Time (ms)']}ms, peak_memory={result['Peak Memory (MB)']} MB")
        except RuntimeError as e:
            print(f"{n_qubits}qubits:  {name}: Failed (OOM or Error) - {e}")
            torch.cuda.empty_cache()

df = pd.DataFrame(results_list)


# --- 表示用の整形 ---
# カラムの順番を整える
display_cols = ["n_qubits", "Implementation", "Batch Size", "depth", "block_size", "Time (ms)", "Peak Memory (MB)"]
df = df[display_cols]

# formattersを使って小数点以下の表示桁数を調整して見やすくする
print(df.to_string(index=False, formatters={
    "Time (ms)": "{:.1f}".format,
    "Peak Memory (MB)": "{:.3f}".format
}))
df.to_csv(f"benchmark_{current_device_name}_100_hea_block_opt.csv", index=False)
