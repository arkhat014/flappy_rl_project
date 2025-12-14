import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, ns, done):
        self.buffer.append((s, a, r, ns, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        obs_dim,
        act_dim,
        device,
        lr=1e-3,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=64,
        target_update_steps=1000,
    ):
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_steps = target_update_steps

        self.q = QNetwork(obs_dim, act_dim).to(device)
        self.q_target = QNetwork(obs_dim, act_dim).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)

        self.step_count = 0
        self.act_dim = act_dim

    def act(self, state, epsilon):
        if random.random() < epsilon:
            return random.randint(0, self.act_dim - 1)

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_values = self.q(state_t)
        return int(torch.argmax(q_values).item())

    def push(self, s, a, r, ns, done):
        self.replay_buffer.push(s, a, r, ns, done)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        s, a, r, ns, d = self.replay_buffer.sample(self.batch_size)

        s = torch.tensor(s, device=self.device)
        a = torch.tensor(a, device=self.device).unsqueeze(1)
        r = torch.tensor(r, device=self.device).unsqueeze(1)
        ns = torch.tensor(ns, device=self.device)
        d = torch.tensor(d, device=self.device).unsqueeze(1)

        q_sa = self.q(s).gather(1, a)

        with torch.no_grad():
            max_next_q = self.q_target(ns).max(dim=1, keepdim=True)[0]
            target = r + (1.0 - d) * self.gamma * max_next_q

        loss = F.smooth_l1_loss(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update_steps == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def save(self, path):
        torch.save(self.q.state_dict(), path)
