\# Final experiment results



Only `summary.json` files go here, renamed with the run name. No `.pt` models.

All runs: commit 7d84cf0, `--total-steps 250000`, seeds 0/7/42, evaluated on seeds 10000–10099.



\- `unshaped/`: main comparison, DQN and curriculum with `--no-shaping` (Daniela)

\- `shaped/`: reward shaping experiment, direct DQN (Aadvika) and curriculum (Daniela)

\- `q\_learning/`: Q-learning baseline (Vianey)



Naming: `<run name>.json`, e.g. `direct5\_shaped\_seed7.json`.

