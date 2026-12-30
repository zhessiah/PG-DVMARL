"""Graph-structured Replay Buffer strictly storing raw policy actions `a_pi` and `topo_id`.

Enforces Section 6.1 and Section 6.3 Redlines 3 & 5:
  - Strictly stores raw `a_pi` in [-1, 1]^2 (NEVER shield-projected `a_safe`).
  - Stores `d_term` (1.0 ONLY on OpenDSS power flow divergence death; 0.0 on 24h truncation).
  - Indexes static/per-topology physical tensors (`z_edge`, `local_adj`, `actor_edge`, `coup_mask`)
    on GPU via `topo_id` so 200,000 transitions occupy < 0.6 GB RAM instead of > 40 GB.
"""

from __future__ import annotations

from typing import Dict
import numpy as np
import torch

from ..envs.kron_physics import TopologyPhysicsCache


class GraphReplayBuffer:
    """Memory-efficient graph replay buffer with GPU topology tensor lookup."""

    def __init__(
        self,
        capacity: int,
        n_act: int,
        n_u: int,
        n_mon: int,
        obs_dim: int = 23,
        state_dim: int = 20,
        act_dim: int = 2,
        topo_caches: Dict[int, TopologyPhysicsCache] | None = None,
        device: torch.device | str = "cpu",
        store_dynamic_adj: bool = False,
    ) -> None:
        self.capacity = int(capacity)
        self.n_act = int(n_act)
        self.n_u = int(n_u)
        self.n_mon = int(n_mon)
        self.device = torch.device(device)
        self.store_dynamic_adj = bool(store_dynamic_adj)

        self.obs = np.zeros((self.capacity, n_act, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, n_act, obs_dim), dtype=np.float32)
        self.state = np.zeros((self.capacity, n_u, state_dim), dtype=np.float32)
        self.next_state = np.zeros((self.capacity, n_u, state_dim), dtype=np.float32)
        self.actions_pi = np.zeros((self.capacity, n_act, act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.hazards = np.zeros((self.capacity, n_mon), dtype=np.float32)
        self.d_term = np.zeros((self.capacity, 1), dtype=np.float32)
        self.node_mask = np.ones((self.capacity, n_u), dtype=np.float32)
        self.next_node_mask = np.ones((self.capacity, n_u), dtype=np.float32)
        self.topo_ids = np.zeros((self.capacity,), dtype=np.int64)
        self.next_topo_ids = np.zeros((self.capacity,), dtype=np.int64)
        if self.store_dynamic_adj:
            self.obs_local_adj = np.zeros((self.capacity, n_act, n_act), dtype=np.uint8)
            self.next_local_adj = np.zeros((self.capacity, n_act, n_act), dtype=np.uint8)

        self.ptr = 0
        self.size = 0

        # Build contiguous GPU lookup tables indexed by topo_id
        self.has_topo_table = False
        if topo_caches is not None and len(topo_caches) > 0:
            self.register_topology_caches(topo_caches)

    def register_topology_caches(self, topo_caches: Dict[int, TopologyPhysicsCache]) -> None:
        max_tid = max(topo_caches.keys())
        n_t = max_tid + 1
        sample_c = next(iter(topo_caches.values()))

        z_table = np.zeros((n_t, *sample_c.z_edge_phys.shape), dtype=np.float32)
        adj_table = np.zeros((n_t, *sample_c.local_adj.shape), dtype=np.float32)
        ae_table = np.zeros((n_t, *sample_c.actor_edge_phys.shape), dtype=np.float32)
        coup_table = np.zeros((n_t, *sample_c.coup_mask.shape), dtype=np.float32)

        for tid, cache in topo_caches.items():
            z_table[tid] = cache.z_edge_phys
            adj_table[tid] = cache.local_adj
            ae_table[tid] = cache.actor_edge_phys
            coup_table[tid] = cache.coup_mask

        self.z_edge_table = torch.as_tensor(z_table, dtype=torch.float32, device=self.device)
        self.local_adj_table = torch.as_tensor(adj_table, dtype=torch.float32, device=self.device)
        self.actor_edge_table = torch.as_tensor(ae_table, dtype=torch.float32, device=self.device)
        self.coup_mask_table = torch.as_tensor(coup_table, dtype=torch.float32, device=self.device)
        self.has_topo_table = True

    def add(
        self,
        obs_dict: Dict[str, np.ndarray],
        action_raw_pi: np.ndarray,
        reward: float,
        hazard: np.ndarray,
        next_obs_dict: Dict[str, np.ndarray],
        terminated: bool,
    ) -> None:
        """Store a single transition (STRICTLY raw `action_raw_pi`, NEVER `a_safe`)."""
        idx = self.ptr
        self.obs[idx] = obs_dict["obs_actor"]
        self.state[idx] = obs_dict["state_critic"]
        self.node_mask[idx] = obs_dict["node_mask"]
        self.topo_ids[idx] = int(obs_dict["topo_id"])

        self.actions_pi[idx] = np.asarray(action_raw_pi, dtype=np.float32)
        self.rewards[idx, 0] = float(reward)
        self.hazards[idx] = np.asarray(hazard, dtype=np.float32)
        self.d_term[idx, 0] = 1.0 if bool(terminated) else 0.0

        self.next_obs[idx] = next_obs_dict["obs_actor"]
        self.next_state[idx] = next_obs_dict["state_critic"]
        self.next_node_mask[idx] = next_obs_dict["node_mask"]
        self.next_topo_ids[idx] = int(next_obs_dict["topo_id"])
        if self.store_dynamic_adj:
            self.obs_local_adj[idx] = (obs_dict["local_adj"] > 0.5).astype(np.uint8)
            self.next_local_adj[idx] = (next_obs_dict["local_adj"] > 0.5).astype(np.uint8)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
    ) -> Dict[str, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty GraphReplayBuffer.")
        if rng is not None:
            indices = rng.integers(0, self.size, size=batch_size)
        else:
            indices = np.random.randint(0, self.size, size=batch_size)

        return self.get_by_indices(indices)

    def get_by_indices(self, indices: np.ndarray) -> Dict[str, torch.Tensor]:
        dev = self.device
        tids = torch.as_tensor(self.topo_ids[indices], dtype=torch.long, device=dev)
        next_tids = torch.as_tensor(self.next_topo_ids[indices], dtype=torch.long, device=dev)

        batch = {
            "obs": torch.as_tensor(self.obs[indices], dtype=torch.float32, device=dev),
            "next_obs": torch.as_tensor(self.next_obs[indices], dtype=torch.float32, device=dev),
            "state": torch.as_tensor(self.state[indices], dtype=torch.float32, device=dev),
            "next_state": torch.as_tensor(self.next_state[indices], dtype=torch.float32, device=dev),
            "actions_pi": torch.as_tensor(self.actions_pi[indices], dtype=torch.float32, device=dev),
            "rewards": torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=dev),
            "hazards": torch.as_tensor(self.hazards[indices], dtype=torch.float32, device=dev),
            "d_term": torch.as_tensor(self.d_term[indices], dtype=torch.float32, device=dev),
            "node_mask": torch.as_tensor(self.node_mask[indices], dtype=torch.float32, device=dev),
            "next_node_mask": torch.as_tensor(self.next_node_mask[indices], dtype=torch.float32, device=dev),
            "topo_ids": tids,
            "next_topo_ids": next_tids,
        }
        if self.has_topo_table:
            t0 = int(tids[0].item())
            if bool((tids == t0).all().item()):
                batch["z_edge"] = self.z_edge_table[t0 : t0 + 1]
                batch["local_adj"] = self.local_adj_table[t0 : t0 + 1]
                batch["actor_edge"] = self.actor_edge_table[t0 : t0 + 1]
                batch["coup_mask"] = self.coup_mask_table[t0 : t0 + 1]
            else:
                batch["z_edge"] = self.z_edge_table[tids]
                batch["local_adj"] = self.local_adj_table[tids]
                batch["actor_edge"] = self.actor_edge_table[tids]
                batch["coup_mask"] = self.coup_mask_table[tids]

            nt0 = int(next_tids[0].item())
            if bool((next_tids == nt0).all().item()):
                batch["next_z_edge"] = self.z_edge_table[nt0 : nt0 + 1]
                batch["next_local_adj"] = self.local_adj_table[nt0 : nt0 + 1]
                batch["next_actor_edge"] = self.actor_edge_table[nt0 : nt0 + 1]
            else:
                batch["next_z_edge"] = self.z_edge_table[next_tids]
                batch["next_local_adj"] = self.local_adj_table[next_tids]
                batch["next_actor_edge"] = self.actor_edge_table[next_tids]
        if self.store_dynamic_adj:
            batch["local_adj"] = torch.as_tensor(self.obs_local_adj[indices], dtype=torch.float32, device=dev)
            batch["next_local_adj"] = torch.as_tensor(self.next_local_adj[indices], dtype=torch.float32, device=dev)
        return batch
