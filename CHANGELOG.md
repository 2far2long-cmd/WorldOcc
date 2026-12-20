# Changes

## Unreleased

- Reset iLQR controls at each episode boundary. Bench protocol `clip-v2.1` rejects older scores, which could depend on scenario order after early termination.

- Reconstruct a static map and a dynamic timeline per clip.
- Run planner decisions at 2 Hz and vehicle motion and contact checks at 20 Hz.
- Replace the original per-frame evaluation backend with clip-v2.
- Add local map generation, validation tools and a synthetic crossing example.
