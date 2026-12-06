<div align="center">

# 🐍 Self-learning Snake

**A Deep Q-Network that teaches itself Snake from nothing but rewards, plus an experiment showing that a flood-fill "free space" feature roughly doubles its score.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C?logo=pytorch&logoColor=white)
![Headless](https://img.shields.io/badge/training-headless%20%2F%20CPU-2ea44f)

<img src="comparison.png" alt="Mean score of v1 vs v2 over 300 training games, 3 seeds" width="720">

</div>

---

## Results

Two versions of the agent, identical except for what they *see*. Each was trained for 300 games on 3 seeds (`GAMMA = 0.9`).

| Version | State | Final mean(50) | Best score |
|---|---|---|---|
| **v1** | 11 binary features | 22.27 ± 2.41 | 46 – 50 |
| **v2** | 11 + 3 flood-fill features | **40.30 ± 2.81** | 73 – 89 |

*Final mean(50) = average score of the last 50 training games, shown as mean ± sample std across seeds 0, 1, 2.*

<details>
<summary>Per-run numbers</summary>

| Version | Seed | Final mean(50) | Best |
|---|---|---|---|
| v1 | 0 | 25.00 | 50 |
| v1 | 1 | 20.46 | 46 |
| v1 | 2 | 21.34 | 48 |
| v2 | 0 | 39.42 | 73 |
| v2 | 1 | 43.44 | 85 |
| v2 | 2 | 38.04 | 89 |

Learning curves for each run are in `plot_v1_seed{0,1,2}.png` and `plot_v2_seed{0,1,2}.png`.
</details>

**Why v2 wins.** v1 only checks the cell directly ahead, to the right and to the left. "Turn left into an open field" and "turn left into a dead-end pocket" look identical to it, so it can't learn different Q-values for them and long snakes trap themselves. v2 adds, for each action, the fraction of the board still reachable after taking it. Traps are now visible in the state, and the Q-function can value them correctly.

---

## Quick start

```bash
git clone https://github.com/kaiffarooqui970/snake-rl.git
cd snake-rl
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python watch.py                       # watch the included trained v2 model play
python train.py --v2                  # train v2 yourself (300 games, headless, ~1-2 min on CPU)
python train.py --render              # train v1 while watching it learn
python compare.py                     # full v1 vs v2 experiment over seeds 0 1 2
```

| Command | What it does |
|---|---|
| `train.py [--games N] [--seed S] [--v2] [--render]` | Trains one agent. Writes `model/snake_dqn.pth` (best model) and `training_plot.png`. |
| `watch.py [--games N] [--speed FPS]` | Greedy playback of the saved model. Detects v1/v2 from the checkpoint. |
| `compare.py [--games N] [--seeds ...]` | Runs v1 and v2 for each seed in parallel, then prints the table and saves the plots. Doesn't touch `model/`. |

---

## How it works

The agent learns a function **Q(s, a)**: the expected future reward of taking action *a* in state *s*. It plays greedily with respect to Q.

### The Bellman target

After every step the network is nudged toward the **TD target**:

$$y = r + \gamma \cdot \max_{a'} Q_{\text{target}}(s', a') \qquad (y = r \text{ if the game ended})$$

The loss is the squared **TD error** $(y - Q(s,a))^2$. With γ = 0.9, a death *k* steps in the future still counts 0.9ᵏ, so the agent learns to avoid it ahead of time.

### Setup

| Part | Choice |
|---|---|
| Actions | 0 straight, 1 turn right, 2 turn left (relative to heading) |
| Reward | +10 food, −10 death, 0 otherwise |
| State v1 | danger straight/right/left, heading (4), food direction (4) |
| State v2 | v1 + reachable free space after straight/right/left ÷ board size |
| Network | 11 (or 14) → 256 ReLU → 3 Q-values |
| Optimiser | Adam, lr 1e-3, MSE loss |
| Exploration | ε-greedy, ε decays 1.0 → 0.01 linearly over 150 games |
| Stability | experience replay (100k buffer, batch 1000) + target network synced every 10 games |

### The flood-fill feature (v2)

For each of the 3 possible moves, a breadth-first search counts how many cells the head could still reach from there. The body counts as a wall, but the tail cell is free, because it moves forward on the next step:

```python
def flood_fill(self, start, blocked):
    if not (0 <= start.x < self.w and 0 <= start.y < self.h) or start in blocked:
        return 0
    seen, queue = {start}, deque([start])
    while queue:
        x, y = queue.popleft()
        for nb in (Point(x+1, y), Point(x-1, y), Point(x, y+1), Point(x, y-1)):
            if 0 <= nb.x < self.w and 0 <= nb.y < self.h and nb not in blocked and nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return len(seen)
```

Each count is divided by `w * h`, so the feature lies in [0, 1] like the binary ones. On a 20×20 board this is at most 400 cells per search, cheap enough to run 3 times every step.

---

## Project structure

```
game.py      Snake environment: reset / step / get_state, flood_fill, optional pygame rendering
model.py     QNet and QTrainer (Bellman update with a target network)
train.py     Agent (ε-greedy, replay memory), training loop, hyperparameters at the top
watch.py     Plays the saved model with no randomness
compare.py   Multi-seed v1 vs v2 experiment, prints the results table and saves the plots
model/       Trained checkpoint (v2)
```

The game logic doesn't use pygame, so training runs headless. The pygame window only opens with `--render` or in `watch.py`.

## Ideas for next steps

- Grid observation + CNN instead of hand-made features
- Double DQN / Dueling DQN / prioritized replay
- PPO for comparison, using the same multi-seed `compare.py` setup
