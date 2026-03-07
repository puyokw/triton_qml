# Fast and memory-efficient classical simulation of quantum machine learning via forward and backward gate fusion

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-optimized-blueviolet.svg)](https://github.com/openai/triton)

This repository provides the implementation of the paper: 

[Fast and memory-efficient classical simulation of quantum machine learning via forward and backward gate fusion](https://arxiv.org/abs/2603.02804)


## Reproducing Benchmarks (Paper Experiments)

We provide scripts to reproduce the figures and tables presented in the paper.

### 1. Forward Gate Fusion Effect (Figure 4)
Evaluates the execution time and peak memory usage per fused gate in the forward path.
```bash
python3 -m custom_quantum_simulator.test.benchmark_fwd_rxryrz_fixed_batch
```

### 2. Backward Gate Fusion Effect (Figure 5)
Evaluates the execution time and peak memory usage per fused gate in the backward path.
```bash
python3 -m custom_quantum_simulator.test.benchmark_bwd_n_gates
```

### 3. Forward and Backward Gate Fusion Effect (Figure 6)
Evaluates the execution time and peak memory usage per fused gate (forward + backward).
```bash
python3 -m custom_quantum_simulator.test.benchmark_fwd_bwd_n_gates_fixed_batch
```

### 4. Throughput Benchmark (Figure 8, Figure 10)
Measures the throughput of a single-layer HEA across varying numbers of qubits on different hardware. 
```bash
python3 -m custom_quantum_simulator.test.benchmark_hea_rxryrzcz_3block_gh200
python3 -m custom_quantum_simulator.test.benchmark_hea_rxryrzcz_3block_rtx4090
python3 -m custom_quantum_simulator.test.benchmark_hea_rxryrzcz_3block_rtx5070
python3 -m custom_quantum_simulator.test.benchmark_hea_rxryrzcz_tq
```

### 5. Deep QML with Gradient Checkpointing (Table 1, Figure 9)
Finds the optimal block size for a 20-qubit, 1000-layer HEA and trains it.
```bash
python3 -m custom_quantum_simulator.test.benchmark_hea_scalability_opt_blocksize
```
```bash
python3 -m custom_quantum_simulator.test.benchmark_hea_scalability
```

### 6. QML on 100-layer HEA with Gradient Checkpointing (Table 2, Figure 11)
Finds the optimal block size for a 20-qubit, 100-layer HEA and trains it.
```bash
python3 -m custom_quantum_simulator.test.benchmark_100_hea_block_opt
```
```bash
python3 -m custom_quantum_simulator.test.benchmark_100_hea_fixed_block
```

### 7. Unit Tests
To verify the consistency between PyTorch Native and Triton Fused implementations:
```bash
python3 -m custom_quantum_simulator.test.test
```

## Citation
If you find this code useful, please consider citing our paper:

```bibtex
@article{kawase2026fast,
  title={Fast and memory-efficient classical simulation of quantum machine learning via forward and backward gate fusion},
  author={Yoshiaki Kawase},
  journal={arXiv preprint arXiv:2603.02804},
  year={2026}
}
```
