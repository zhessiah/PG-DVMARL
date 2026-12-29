# Project Rules (`pg_dvmarl_grid`)

These rules apply to all development, experimentation, evaluation, and repository updates in `PG-DVMARL`.

## 1. Scientific & Experimental Discipline (IEEE TSG Compliant)

- **Proposed method hyperparameters**: Use the systematically validated configuration (`configs/v4_marathon/ieee33_g10.yaml` for IEEE 33-bus and `configs/v4_marathon/ieee123_g10.yaml` for IEEE 123-bus: $\gamma = 0.98$, $\delta_{\text{cap}} = 0.18$, $\delta_{\text{band}} = 0.08$, $\alpha_{\text{CVaR}} = 0.95$, $K_M = 3$, $\alpha_a = 0.08$, $w_{\text{act}} = 3.0$, $k_{\text{hop}} = 2$, $c_{\text{sh}} = 0.30$, $c_{\text{inf}} = 2.0$, `lr_critic = 5e-4`, `lr_actor = 3e-4`, `tau_polyak = 8e-3`, `update_freq = 1`, `policy_delay = 2`, `batch_size = 256`).
- **Fair baseline protocol**: All baseline methods (`IEEE 1547 Droop`, `Distributed ADMM`, `Single-Step Safety Layer`, `MAPPO-Lagrangian`, `DGPPO (1x/5x)`) must use canonical published or matched-capacity fair hyperparameters, including extended-budget controls such as `DGPPO-5x`.
- **Complete multi-seed reporting**: Every table and figure intended for publication must aggregate complete, pre-specified consecutive random seed sets (e.g., `s42..s46` or `s42..s51`) reporting `mean ± std` and one-sided Mann-Whitney U significance tests. Never cherry-pick seeds asymmetrically or intentionally degrade baseline configurations.

## 2. Git & Remote Push Hygiene

- **Auto-push after verified changes**: After every code change that passes the test suite (`pytest tests/ -v`), commit with a clear message and push to `https://github.com/zhessiah/PG-DVMARL` (`main` branch).
- **Code-only repository**: Commit and push only source code, configs, tests, and documentation. Never commit or push `outputs/`, checkpoints (`*.pt`, `*.pth`, `*.ckpt`), logs (`*.log`), `metrics_history.json`, `scheduler_status.json`, `eval_summary.json`, caches (`.inductor_cache/`, `__pycache__/`, `.pytest_cache/`), generated OpenDSS files (`master.dss`), or private server paths, usernames, IPs, and credentials.

## 3. Core Physics & Engineering Guardrails

- **Single OpenDSS instance per process**: Never instantiate two concurrent `ActiveDistributionNetworkEnv` objects in the same process. Circuit generation must check for an existing valid `master.dss` and write atomically via PID-scoped temp files (`os.replace`).
- **Stateless topology switching**: `apply_topology()` must re-enable all non-tie switches before opening faulted lines so consecutive resets cannot leave islands de-energized.
- **Exact algorithmic invariants**:
  - Preserve 24-hour truncation bootstrapping (`terminated` vs. `truncated`) in value/critic backups.
  - Use live edge tensors (`obs["edge_attr"]`) without stale topology caches so impedance-mismatch evaluations (`±20%`) propagate accurately.
  - Keep single-topology `[1, N, N, 18]` view broadcasting in GAT critics and preserve raw `nn.Module` `state_dict` keys (no `_orig_mod.` prefix) under `torch.compile`.
- **Shared-GPU resource discipline**: Keep `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `buffer_capacity=80000`, and enforce live per-GPU free-VRAM margins (`>= 1,100 MiB`) in multi-GPU schedulers so co-located jobs are never disrupted.
- **Verification before commit**: Run `PYTHONPATH=.. pytest -v tests/` after any change to `envs/`, `shields/`, `models/`, `algos/`, `baselines/`, or `scripts/eval_*.py`.
