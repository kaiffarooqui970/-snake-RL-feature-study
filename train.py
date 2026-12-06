"""
Train the snake with Deep Q-Learning.

Usage:
    python train.py                 # train 300 games, no window (fast)
    python train.py --games 500     # train longer
    python train.py --render        # watch it learn (slower)
    python train.py --v2            # Snake v2: 14-feature state with flood-fill space

Outputs:
    model/snake_dqn.pth   best model so far
    training_plot.png     score and mean score per game
"""

import argparse
import copy
import random
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from game import SnakeGame
from model import QNet, QTrainer

# ---------------- Hyperparameters ---------------- #
MAX_MEMORY = 100_000     # replay buffer size
BATCH_SIZE = 1000        # samples per long-memory update
LR = 1e-3                # learning rate (alpha)
GAMMA = 0.9              # discount factor (gamma)
EPS_START = 1.0          # fully random at the start
EPS_END = 0.01           # almost no randomness at the end
EPS_DECAY_GAMES = 150    # games over which epsilon decays linearly
TARGET_SYNC = 10         # copy online net -> target net every N games


class Agent:
    def __init__(self, v2=False):
        self.n_games = 0
        self.epsilon = EPS_START
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = QNet(input_size=14 if v2 else 11)
        self.target_model = copy.deepcopy(self.model)
        self.trainer = QTrainer(self.model, self.target_model, lr=LR, gamma=GAMMA)

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))

    def train_short(self, s, a, r, s2, done):
        """Learn from the single step that just happened."""
        self.trainer.train_step(s, a, r, s2, done)

    def train_long(self):
        """Learn from a random batch of past experience (experience replay)."""
        if len(self.memory) == 0:
            return
        batch = random.sample(self.memory, min(BATCH_SIZE, len(self.memory)))
        s, a, r, s2, d = zip(*batch)
        self.trainer.train_step(np.array(s), np.array(a), np.array(r, dtype=np.float32),
                                np.array(s2), np.array(d, dtype=np.float32))

    def act(self, state):
        """Epsilon-greedy: random move with probability epsilon, else the best Q."""
        self.epsilon = max(EPS_END, EPS_START - self.n_games / EPS_DECAY_GAMES)
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        with torch.no_grad():
            q = self.model(torch.as_tensor(state).unsqueeze(0))
        return int(torch.argmax(q).item())

    def sync_target(self):
        self.target_model.load_state_dict(self.model.state_dict())


def plot(scores, means, path="training_plot.png"):
    plt.figure(figsize=(9, 5))
    plt.plot(scores, alpha=0.4, label="score per game")
    plt.plot(means, linewidth=2, label="mean score (last 50 games)")
    plt.xlabel("Game")
    plt.ylabel("Score")
    plt.title("Self-learning Snake: training progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def train(n_games=300, render=False, seed=None, v2=False, save=True, verbose=True):
    """save=False skips writing the model and plot (used by compare.py's parallel runs)."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    agent = Agent(v2=v2)
    game = SnakeGame(render=render, v2=v2)
    scores, means = [], []
    best = 0

    state = game.reset()
    while agent.n_games < n_games:
        action = agent.act(state)
        next_state, reward, done, score = game.step(action)

        agent.train_short(state, action, reward, next_state, done)
        agent.remember(state, action, reward, next_state, done)
        state = next_state

        if done:
            agent.n_games += 1
            agent.train_long()
            if agent.n_games % TARGET_SYNC == 0:
                agent.sync_target()

            if score > best:
                best = score
                if save:
                    agent.model.save()

            scores.append(score)
            means.append(float(np.mean(scores[-50:])))
            if verbose:
                print(f"Game {agent.n_games:4d} | score {score:3d} | best {best:3d} | "
                      f"mean(50) {means[-1]:5.1f} | epsilon {agent.epsilon:.2f}")
            state = game.reset()

    if save:
        plot(scores, means)
    if verbose:
        print(f"\nDone. Best score: {best}. Model saved to model/snake_dqn.pth, plot to training_plot.png")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--v2", action="store_true", help="add flood-fill features (14-dim state)")
    args = parser.parse_args()
    train(args.games, args.render, args.seed, v2=args.v2)
