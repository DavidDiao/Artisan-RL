# Artisan-RL

Personal fork of [PunishXIV/Artisan](https://github.com/PunishXIV/Artisan) with an integrated Lv100 reinforcement learning crafting solver (SynthZero v13, pure C# SIMD inference, no external runtime dependencies).

## Repo URL

```
https://raw.githubusercontent.com/DavidDiao/Artisan-RL/main/repo.json
```

## Benchmark Summary (vs. Built-in Artisan)

Evaluated across multiple gear tiers and recipes on the same FFXIV Lv100 simulator with Common Random Numbers (CRN), using 16-rollout lookahead:

| Benchmark | Solver | Completion | Max Quality / T3 | Avg HQ% | Real Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Regular recipes (9 scenarios) | Artisan Built-in | 100.0% | 73.2% | 96.0% | 58.5s |
| | **RL Solver (Safe)** | **100.0%** | **95.0%** | **99.2%** | 62.6s |
| | **RL Solver (Speed)** | **100.0%** | **94.2%** | **99.1%** | 61.1s |
| 7.x Lv100 Expert (7 scenarios) | Artisan Built-in | 100.0% | 48.6% | 86.8% | 104.4s |
| | **RL Solver (Safe)** | **100.0%** | **91.5%** | **98.6%** | 86.2s |
| | **RL Solver (Speed)** | **100.0%** | **90.7%** | **98.5%** | **85.6s** |
| Legacy Expert unsynced (Lv80/90) | Artisan Built-in | 99.8% | 93.2% | 87.5% | 87.6s |
| | **RL Solver (Safe)** | **100.0%** | **98.2%** | **88.5%** | **45.6s** |
| Unseen OOD recipes (40 tasks, 2,000 runs) | Artisan Built-in | 100.0% | 67.3% | 88.9% | 79.7s |
| | **RL Solver (Safe)** | **100.0%** | **87.6%** | **96.5%** | **67.6s** |

## Solver Modes

- **RL Solver (Auto)**: Automatically balances quality and speed based on recipe stars, collectable tiers, timed/HQ materials, and optional Universalis prices.
- **RL Solver (Safe / Max Quality)**: Forces the anti-fail safety shield and high quality priority; disables early abandon.
- **RL Solver (Speed)**: Prioritizes output per minute for cheap or scrip-farming crafts.

---

*Upstream plugin: [PunishXIV/Artisan](https://github.com/PunishXIV/Artisan)*
