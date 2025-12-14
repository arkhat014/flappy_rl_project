import torch
import torch.nn as nn
from torch.distributions import Categorical

class ReinforceAgent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.policy = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
            nn.Softmax(dim=-1)
        )

    def act(self, state):
        probs = self.policy(state)
        dist = Categorical(probs)
        action = dist.sample()
        return action, dist.log_prob(action)
