"""
Watch the trained snake play (no randomness, no learning).

Usage:
    python watch.py              # play 5 games
    python watch.py --games 10 --speed 15
"""

import argparse

import torch

from game import SnakeGame
from model import QNet


def watch(n_games=5, speed=20, path="model/snake_dqn.pth"):
    # The checkpoint's first layer tells us whether it was trained on v1 (11) or v2 (14) states
    weights = torch.load(path, map_location="cpu")
    input_size = weights["net.0.weight"].shape[1]
    model = QNet(input_size=input_size)
    model.load(path)
    game = SnakeGame(render=True, speed=speed, v2=(input_size == 14))

    for g in range(1, n_games + 1):
        state = game.reset()
        done = False
        while not done:
            with torch.no_grad():
                action = int(torch.argmax(model(torch.as_tensor(state).unsqueeze(0))).item())
            state, _, done, score = game.step(action)
        print(f"Game {g}: score {score}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--speed", type=int, default=20)
    args = parser.parse_args()
    watch(args.games, args.speed)
