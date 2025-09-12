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

### Related Projects:
- [LMTraj](https://github.com/InhwanBae/LMTrajectory)
- [BitLinear](https://github.com/schneiderkamplab/bitlinear)