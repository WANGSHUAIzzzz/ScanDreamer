# ScanDreamer: training code

Trains ScanDreamer, a DreamerV3-based world-model agent that flies a quadrotor to a goal with a
scan-memory map built online from depth images. One process simulates the drones in Isaac Sim,
another trains the agent.

## Environment

The paper's runs used:

| Part | Version |
|:--|:--|
| Hardware | one NVIDIA RTX 4090 (24 GB), Intel Core i7-13700K, 64 GB of RAM |
| System | Ubuntu 22.04, NVIDIA driver 530.30.02 |
| Simulator | Python 3.10, Isaac Sim 4.1.0, PyTorch 2.2.2 (CUDA 12.1), OmniDrones `9ce7c20` |
| Agent | Python 3.11, JAX 0.4.33 (CUDA 12), DreamerV3 `e01491f` |

One training run takes about 5.5 hours and 12 GB of disk. Other systems need glibc 2.34 or newer.
With NVIDIA driver 595, Isaac Sim 4.1 crashed at startup in our tests.

## Install

Needs conda, libGLU (`sudo apt install libglu1-mesa`, part of Ubuntu Desktop) and internet access,
also during training. Run everything in this folder.

```bash
git clone https://github.com/danijar/dreamerv3 third_party/dreamerv3
git -C third_party/dreamerv3 checkout e01491fad6434b2245a3b8ca201dd7faedcc458c
git clone https://github.com/btx0424/OmniDrones third_party/OmniDrones
git -C third_party/OmniDrones checkout 9ce7c2028b71be64d7e748c31f685cd3b54afe27

conda create -y -n scandreamer -c conda-forge --override-channels python=3.11 pip
conda run --no-capture-output -n scandreamer pip install -r requirements-agent.txt
conda create -y -n scandreamer-sim -c conda-forge --override-channels python=3.10 pip
conda run --no-capture-output -n scandreamer-sim pip install -r requirements-sim.txt
conda run --no-capture-output -n scandreamer-sim pip install -e third_party/OmniDrones
# fix for Isaac Sim 4.1 from the OmniDrones troubleshooting page
find "$(conda run -n scandreamer-sim printenv CONDA_PREFIX)" -name xform_prim_view.py \
  -exec sed -i '189s/usd=usd//' {} +

unzip ScanDreamer_scenes.zip  # creates scenes/
```

## Train

```bash
export OMNI_KIT_ACCEPT_EULA=YES  # accepts the license of Isaac Sim
SEED=0 bash train.sh runs/scandreamer
```

The run folder holds the checkpoint and the training curves (`metrics.jsonl`; `epstats/log/goal` is
the success rate). The same command resumes a run, so use a new folder for every seed and variant.
Options go after the folder:

| Option | Meaning |
|:--|:--|
| `--no-cone` | ablation: without forward cone |
| `--no-arrival` | ablation: without arrival handling |
| `--no-cone --no-arrival` | ablation: without both |
| `--no-map` | ablation: geodesic reward only |
| `--steps 8e5` | environment steps |

The environment variables `SEED` (0), `NUM_ENVS` (16) and `PORT` (6100) apply to both processes;
`SIM_ARGS` passes further options to the simulator. To see all options, run `python train.py --help`
and `python sim_server.py --help` in the `scandreamer` environment.

## License

MIT, see `LICENSE`. Built on [DreamerV3](https://github.com/danijar/dreamerv3) and
[OmniDrones](https://github.com/btx0424/OmniDrones), see `THIRD_PARTY_NOTICES.md`. The basic reward
terms, the action-smoothness term and the randomization ranges follow
[AirDreamer](https://arxiv.org/abs/2606.03252) (Liu et al., 2026).
