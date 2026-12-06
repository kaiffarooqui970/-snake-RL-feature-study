"""
The Q-network and the Q-learning trainer.

QNet:     11 inputs -> 256 hidden (ReLU) -> 3 outputs = Q(s, straight), Q(s, right), Q(s, left)
QTrainer: one gradient step on the Bellman target
          y = r + gamma * max_a' Q_target(s', a')   (y = r if the game ended)
"""

import os

import torch
import torch.nn as nn
import torch.optim as optim


class QNet(nn.Module):
    def __init__(self, input_size=11, hidden_size=256, output_size=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.net(x)

    def save(self, path="model/snake_dqn.pth"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path="model/snake_dqn.pth"):
        self.load_state_dict(torch.load(path, map_location="cpu"))
        self.eval()


class QTrainer:
    def __init__(self, model, target_model, lr=1e-3, gamma=0.9):
        self.model = model
        self.target_model = target_model   # slow-moving copy for stable targets
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def train_step(self, states, actions, rewards, next_states, dones):
        """Works for a single transition or a batch."""
        states = torch.as_tensor(states, dtype=torch.float32)
        next_states = torch.as_tensor(next_states, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.long)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        dones = torch.as_tensor(dones, dtype=torch.float32)

        if states.dim() == 1:              # single sample -> batch of 1
            states = states.unsqueeze(0)
            next_states = next_states.unsqueeze(0)
            actions = actions.unsqueeze(0)
            rewards = rewards.unsqueeze(0)
            dones = dones.unsqueeze(0)

        # Prediction: Q(s, a) for the action actually taken
        q_pred = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Bellman target: r + gamma * max Q(s', a') (no future if the game ended)
        with torch.no_grad():
            q_next = self.target_model(next_states).max(dim=1).values
            target = rewards + self.gamma * q_next * (1 - dones)

        loss = self.loss_fn(q_pred, target)   # (y - Q)^2
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
