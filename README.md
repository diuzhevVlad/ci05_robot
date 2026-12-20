# CI-05 SmolVLA checkpoints

[Code and setup](https://github.com/diuzhevVlad/ci05_robot/tree/main) · [Experiment notes](https://github.com/diuzhevVlad/ci05_robot/blob/main/docs/smolvla-experiment.md)

Each directory is a LeRobot 0.7.0 policy with its tokenizer, normalization statistics, configuration and SHA-256 manifest. The model tensors use Git LFS. Download both checkpoints with the following commands.

```bash
git lfs install
git clone --branch weights --single-branch --depth 1 https://github.com/diuzhevVlad/ci05_robot.git weights
(cd weights/combined_6k && sha256sum -c SHA256SUMS)
(cd weights/all_real && sha256sum -c SHA256SUMS)
```

* **combined_6k** is the final policy. Training continued from all_real for 6,000 updates with 30 new expert demonstrations and 40 expert corrections from 20 additional transfers.
* **all_real** is the earlier policy. It includes a 10,000-update selection run and a 4,000-update refit. Both stages already include expert corrections.

The base is [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6). Loading also uses [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct). The archived tensors are unchanged. Training paths were made relative for publication and the machine-specific parent path was cleared in each inference config. The training configs describe historical runs. Optimizer state and raw recordings are excluded.
