### Conda Env Lists:
- `bit-tp`: LMTraj-SUP and LMTraj-bitlinear
  ```bash
    conda create -n bit-tp python=3.10
    conda activate bit-tp
    pip install -r requirements.txt
    python -m nltk.downloader punkt punkt_tab
  ```
- `bitnet-sft`: For BitNet-700M SFT Test
  ```bash
    conda create -n bitnet-sft python=3.10
    conda activate bitnet-sft
    pip install -r bitnet-sft-test/requirements.txt
    python -m nltk.downloader punkt punkt_tab
  ```

### accelerate config (No distribution case)
```bash
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: 'NO'
downcast_bf16: 'no'
enable_cpu_affinity: false
gpu_ids: all
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: 1
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

### Related Projects:
- [LMTraj](https://github.com/InhwanBae/LMTrajectory)
- [BitLinear](https://github.com/schneiderkamplab/bitlinear)