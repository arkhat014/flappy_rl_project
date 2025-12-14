import torch
import torch.nn as nn
from torch.distributions import Categorical

class A2CAgent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU()
        )

        self.actor = nn.Linear(128, act_dim)
        self.critic = nn.Linear(128, 1)

    def act(self, state):
        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def forward(self, x):
        x = self.shared(x)
        return self.actor(x), self.critic(x)
