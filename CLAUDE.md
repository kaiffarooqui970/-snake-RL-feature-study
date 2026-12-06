# Project: self-learning Snake (Deep Q-Learning)

Educational RL project. The owner is learning the math, so explain changes in terms of the Bellman equation, TD error, epsilon-greedy and experience replay.

## Commands
- Install: `pip install -r requirements.txt`
- Train (fast, headless): `python train.py --games 300`
- Train while watching: `python train.py --render`
- Watch trained model: `python watch.py`

## Structure
- `game.py`: environment. `step(action)` returns `(next_state, reward, done, score)`. Actions are relative: 0 straight, 1 right, 2 left.
- `model.py`: `QNet` (11 -> 256 -> 3) and `QTrainer.train_step` (Bellman target with a target network).
- `train.py`: `Agent` (epsilon-greedy, replay memory) and the training loop. Hyperparameters are constants at the top.
- `watch.py`: greedy playback of `model/snake_dqn.pth`.

## Rules
- Keep game logic free of pygame so training runs headless; rendering only when `render=True`.
- When changing the algorithm, keep the old behaviour reachable via a flag so results can be compared.
- After any change, run `python train.py --games 150 --seed 0` and report best and final mean(50) score.
