# Project Rules (`pg_dvmarl_grid`)

These rules apply to all development, experimentation, evaluation, and repository updates in `PG-DVMARL`.

## 1. Scientific & Experimental Discipline (IEEE TSG Compliant)

- **Proposed method hyperparameters**: Use the systematically validated configuration (`configs/v4_marathon/ieee33_g10.yaml` for IEEE 33-bus and `configs/v4_marathon/ieee123_g10.yaml` for IEEE 123-bus: $\gamma = 0.98$, $\delta_{\text{cap}} = 0.18$, $\delta_{\text{band}} = 0.08$, $\alpha_{\text{CVaR}} = 0.95$, $K_M = 3$, $\alpha_a = 0.08$, $w_{\text{act}} = 3.0$, $k_{\text{hop}} = 2$, $c_{\text{sh}} = 0.30$, $c_{\text{inf}} = 2.0$, `lr_critic = 5e-4`, `lr_actor = 3e-4`, `tau_polyak = 8e-3`, `update_freq = 1`, `policy_delay = 2`, `batch_size = 256`).
- **Fair baseline protocol**: All baseline methods (`IEEE 1547 Droop`, `Distributed ADMM`, `Single-Step Safety Layer`, `MAPPO-Lagrangian`, `DGPPO (1x/5x)`) must use canonical published or matched-capacity fair hyperparameters, including extended-budget controls such as `DGPPO-5x`.
- **Complete multi-seed reporting**: Every table and figure intended for publication must aggregate complete, pre-specified consecutive random seed sets (e.g., `s42..s46` or `s42..s51`) reporting `mean ± std` and one-sided Mann-Whitney U significance tests. Never cherry-pick seeds asymmetrically or intentionally degrade baseline configurations.

## 2. Git & Remote Push Hygiene

- **Auto-push after verified changes**: After every code change that passes the test suite (`pytest tests/ -v`), commit with a clear message and push to `https://github.com/zhessiah/PG-DVMARL` (`main` branch).
- **Algorithm-only code uploads**: Commit and push only core algorithm-related code, configs, core algorithm tests, and documentation: environment & physics (`envs/`), local KKT shield (`shields/`), neural network models (`models/`), PG-DVMARL & replay buffer (`algos/`), baseline algorithms (`baselines/`), algorithm/feeder configs (`configs/`), single-run training/evaluation entrypoints (`scripts/train.py`, `scripts/train_baselines.py`, `scripts/eval_*.py`, `scripts/prepare_opsd_real_data.py`), core algorithm unit tests (`tests/test_pg_dvmarl_mandatory.py`, `tests/test_baselines_and_eval.py`, `tests/test_innovation_extensions.py`, `tests/test_real_opsd_and_eulv.py`), and core documentation (`AGENTS.md`, `README.md`, `docs/pg_dvmarl.md`). Never commit or push auxiliary functional scripts—including plotting, visualization, or animation scripts (`vis/`, `*plot*`, `*visual*`, `*anim*`), concurrent/parallel batch execution scripts (`scripts/run_*.sh`), or multi-GPU/multi-server scheduling, campaign monitoring, and sweep-selection scripts (`scripts/run_*scheduler*.py`, `scripts/check_campaign_progress.py`, `scripts/select_best_config.py`). Also never commit or push `outputs/`, `data/`, checkpoints (`*.pt`, `*.pth`, `*.ckpt`), logs (`*.log`), `metrics_history.json`, `scheduler_status.json`, `eval_summary.json`, caches (`.inductor_cache/`, `__pycache__/`, `.pytest_cache/`), generated OpenDSS files (`master.dss`), or private server paths, usernames, IPs, and credentials.

## 3. Core Physics & Engineering Guardrails

- **Single OpenDSS instance per process**: Never instantiate two concurrent `ActiveDistributionNetworkEnv` objects in the same process. Circuit generation must check for an existing valid `master.dss` and write atomically via PID-scoped temp files (`os.replace`).
- **Stateless topology switching**: `apply_topology()` must re-enable all non-tie switches before opening faulted lines so consecutive resets cannot leave islands de-energized.
- **Exact algorithmic invariants**:
  - Preserve 24-hour truncation bootstrapping (`terminated` vs. `truncated`) in value/critic backups.
  - Use live edge tensors (`obs["edge_attr"]`) without stale topology caches so impedance-mismatch evaluations (`±20%`) propagate accurately.
  - Keep single-topology `[1, N, N, 18]` view broadcasting in GAT critics and preserve raw `nn.Module` `state_dict` keys (no `_orig_mod.` prefix) under `torch.compile`.
- **Shared-GPU resource discipline**: Keep `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `buffer_capacity=80000`, and enforce live per-GPU free-VRAM margins (`>= 1,100 MiB`) in multi-GPU schedulers so co-located jobs are never disrupted.
- **Verification before commit**: Run `PYTHONPATH=.. pytest -v tests/` after any change to `envs/`, `shields/`, `models/`, `algos/`, `baselines/`, or `scripts/eval_*.py`.

## 4. Figure & Plotting Style Rules

- **In-axes legend placement**: Always place the legend at the most suitable position **inside** the plot area (never outside or above the top of the figure).
- **Bottom subfigure numbering & subtitles**: When a figure contains multiple subfigures, place each subfigure index and short subtitle (e.g., `(a) ...`, `(b) ...`) centered **below** the subplot, never above it.
- **No top titles**: Never place a title at the top of any figure or subplot (`fig.suptitle` and top `ax.set_title` are forbidden).
- **No bold explanatory text**: Never use bold font weight on any explanatory text attached to a figure, including subtitles/titles, legends, X/Y axis labels, tick labels, colorbar labels, and in-plot annotations; all text must use regular (`normal`) font weight.
