# Model inventory

**Checkpoint availability.** The [gated scene collection](https://huggingface.co/datasets/HF-Boy/WorldOcc) contains occupancy scenes only. The 13 file hashes in the inventory identify research artifacts. This preview provides no public download for them.

GT-Following and Go-Straight in Recorded traffic require no weights. Other cells require locally supplied models. Run commands from the repository root. See [the checksum list](../release/checkpoints.json) for expected paths and SHA-256. Checkpoints and third-party model code have separate distribution terms.

| Component | Required local file or directory |
| --- | --- |
| Ego-MLP | `ckpts/ego_mlp.pth` |
| Frozen tokenizer | `ckpts/scene_tokenizer_4f.pth` or `--vqvae-ckpt` for a single cell |
| Normal and Adversarial | respective BC and PPO archives under `ckpts/actor_policy/` |
| BEV-Planner+ and ++ | `ckpts/bev_planner/` |
| ResWorld variants | `ckpts/resworld_occ/<variant>/best.pt` |
| SSR | `ckpts/ssr/ssr.pt` |
| Diffusion planner | `ckpts/diffusion_planner/diffusion_planner.pt` and `kmeans_plan_6.npy` in the same directory |
| WorldEngine imitation and RLFT | `ckpts/ego_vocab/il_L4096_faithful.pt` and `rlft_train_prog.pt` |
| OccWorld planner | external checkout in `third_party/occ-world/` with compatible config and checkpoints |

The planner adapters operate on occupancy inputs. Their inclusion does not imply equivalence to original sensor-based implementations. The release targets inference. The earlier training environments, private checkpoints, external repositories and publication scripts are excluded.
