import torch
import triton
import triton.testing
import pandas as pd
import gc
import time
from ..custom_quantum_simulator import FunctionalQuantumSimulator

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


# --- PyTorch Native バージョンのモデル ---
class PytorchNativeCircuit(torch.nn.Module):
    def __init__(self, n_qubits, n_fusion_gates, obs, flag_memory_save):
        super().__init__()
        self.obs = obs
        self.pytorch_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='pytorch', dtype_str=dtype, memory_save_mode=flag_memory_save
        )
        self.theta = torch.nn.Parameter(torch.randn(n_fusion_gates*n_qubits))
        self.n_fusion_gates = n_fusion_gates
    def forward(self, state_vec):
        for i in range(n_qubits):
            for j in range(self.n_fusion_gates):
                if j%3==0:
                    state_vec = self.pytorch_sim.apply_Rx_gate(state_vec, self.theta[self.n_fusion_gates*i+j], i)
                elif j%3==1:
                    state_vec = self.pytorch_sim.apply_Ry_gate(state_vec, self.theta[self.n_fusion_gates*i+j], i)
                else:
                    state_vec = self.pytorch_sim.apply_Rz_gate(state_vec, self.theta[self.n_fusion_gates*i+j], i)
        exp_val = self.pytorch_sim.calc_exp_val(state_vec, observable=self.obs)
        return exp_val

# --- Triton Fused バージョンのモデル ---
class TritonFusedCircuit(torch.nn.Module):
    def __init__(self, n_qubits, n_fusion_gates, obs, flag_memory_save):
        super().__init__()
        self.obs = obs
        self.triton_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='triton', dtype_str=dtype, 
            memory_save_mode=flag_memory_save
        )
        self.theta = torch.nn.Parameter(torch.randn(n_fusion_gates*n_qubits))
        self.n_fusion_gates = n_fusion_gates
        
    def forward(self, state_vec):
        pattern = ["rx", "ry", "rz"]
        for i in range(n_qubits):
            state_vec = self.triton_sim.apply_single_qubits_gate_sequence(
                state_vec, [pattern[j%3] for j in range(self.n_fusion_gates)], [self.theta[j] for j in range(self.n_fusion_gates)], i)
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

def run_full_step_benchmark(n_qubits, model_class, n_fusion_gates, observable, flag_memory_save, device='cuda'):
    """単一モデルの forward + backward のベンチマークを実行"""
    model = model_class(n_qubits, n_fusion_gates, observable, flag_memory_save).to(device)
    
    batch_size = 100
    state_vec_dim = 2**n_qubits
    dtype = torch.complex64

    initial_state = _create_random_state(n_qubits, batch_size, device, dtype) # torch.randn(batch_size, state_vec_dim, dtype=dtype, device=device)

    # 実行する関数 (forward + backward)
    def func_to_run():
        # forward
        output_state = model(initial_state)
        # (output_state.abs()**2).sum().backward()
        output_state.sum().backward()
    
    # 時間測定
    quantiles = [0.5, 0.2, 0.8]
    ms, min_ms, max_ms = triton.testing.do_bench(func_to_run, quantiles=quantiles, rep=1000)

    # メモリ測定
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    func_to_run()
    torch.cuda.synchronize(device)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
    avg_time_per_qubit = ms / n_qubits
    result_data = {
        "Batch Size": batch_size,
        "Time (ms)": avg_time_per_qubit,
        "Time/gate (ms)": avg_time_per_qubit/n_fusion_gates,
        "Peak Memory (MB)": peak_mem_mb
    }
    return result_data


implementations = {
    "Triton Fused": TritonFusedCircuit,
    "Triton Fused(mem save)": TritonFusedCircuit,
    "PyTorch Native": PytorchNativeCircuit
}
n_qubits_list = [20]
n_fusion_list = [i for i in range(1,20+1)]
results_list = []

print("Running benchmarks (Forward + Backward)...")
for n_qubits in n_qubits_list:
    obs = "IXYZ"*(n_qubits//4)+"IXYZ"[:(n_qubits%4)]
    for name, model_cls in implementations.items():
        for n_fusion in n_fusion_list:
            flag_memory_save = True if name=="Triton Fused(mem save)" else False
            if torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 5070'  and flag_memory_save==False:
                continue
            if torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 4090' and name=='PyTorch Native':
                continue
            if n_fusion>5 and torch.cuda.get_device_name('cuda:0')=='NVIDIA GH200 120GB' and name=='PyTorch Native':
                continue
            result = run_full_step_benchmark(n_qubits, model_cls, n_fusion, obs, flag_memory_save)
            result["n_qubits"] = n_qubits
            result["Implementation"] = name
            result["n_fusion_gates"] = n_fusion
            results_list.append(result)
            print(f"{n_qubits}qubits, {n_fusion}gates fusion, Batch={result['Batch Size']}: {name}, Peak Memory={result['Peak Memory (MB)']:.2f}MB, Time={result['Time (ms)']:.2f}ms, Time/gate={result['Time/gate (ms)']:.2f}ms")
            torch.cuda.empty_cache()

df = pd.DataFrame(results_list)
display_cols = ["n_qubits", "Batch Size", "n_fusion_gates", "Implementation", "Time (ms)", "Time/gate (ms)", "Peak Memory (MB)"]
df = df[display_cols]

print("\n--- Max Throughput Benchmark: PyTorch vs. Triton (with Speedup) ---")
# formattersを使って小数点以下の表示桁数を調整して見やすくする
print(df.to_string(index=False, formatters={
    "Latency (ms)": "{:.1f}".format,
    "Peak Memory (MB)": "{:.0f}".format
}))
df.to_csv(f"benchmark_{current_device_name}_fwd_bwd_rxryrz_fixed_batch.csv", index=False)


