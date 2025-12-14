import os
import csv
import random
import torch
import numpy as np

from env.flappy_env import FlappyEnv
from agents.ppo_agent import ActorCritic

# =====================================================
# НАСТРОЙКИ
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPISODES = 5000            # фаза разогрева
GAMMA = 0.99
LAMBDA_GAE = 0.95

LR = 3e-4
CLIP_EPS = 0.2
ENTROPY_BONUS = 0.01
VALUE_COEF = 0.5

ROLLOUT_EPISODES = 6
PPO_EPOCHS = 4
MINIBATCH_SIZE = 512

# ПОМЕХИ (пока выключены, включим позже)
INTERFERE_P = 0.05

# ДЕМО
DEMO_DELTA_PIPES = 5

# =====================================================
# ПАПКИ / ФАЙЛЫ
# =====================================================
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

LOG_PATH = "logs/ppo_adv.csv"
BEST_MODEL_PATH = "models/ppo_best.pth"

# =====================================================
# SEED (не обязательно, но полезно)
# =====================================================
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# =====================================================
# ENV + MODEL
# =====================================================
env = FlappyEnv(render=False)

obs_dim = 4
act_dim = 2

model = ActorCritic(obs_dim, act_dim).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =====================================================
# ЗАГРУЗКА МОДЕЛИ (ВАЖНО)
# =====================================================
if os.path.exists(BEST_MODEL_PATH):
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    print(f"Loaded existing model from {BEST_MODEL_PATH}")
else:
    print("No saved model found, training from scratch")

# =====================================================
# ЛОГ
# =====================================================
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "pipes", "reward"])

best_pipes = -1
episode_counter = 0

# =====================================================
# ОБУЧЕНИЕ
# =====================================================
while episode_counter < EPISODES:

    states = []
    actions = []
    rewards = []
    dones = []
    values = []
    log_probs = []

    pipes_batch = []

    # --------- ROLLOUT ---------
    for _ in range(ROLLOUT_EPISODES):
        episode_counter += 1
        if episode_counter > EPISODES:
            break

        state = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            state_t = torch.tensor(state, dtype=torch.float32, device=DEVICE)
            logits, value = model(state_t)
            dist = torch.distributions.Categorical(logits=logits)

            action = dist.sample()
            log_prob = dist.log_prob(action)

            next_state, reward, done = env.step(action.item(), controller="PPO")

            states.append(state_t)
            actions.append(action)
            rewards.append(reward)
            dones.append(done)
            values.append(value)
            log_probs.append(log_prob)

            state = next_state
            ep_reward += reward

        pipes_batch.append(env.score)

        with open(LOG_PATH, "a", newline="") as f:
            csv.writer(f).writerow([episode_counter, env.score, ep_reward])

    # --------- GAE ---------
    values_np = [v.item() for v in values] + [0.0]

    advantages = []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + GAMMA * values_np[t + 1] * (1 - dones[t]) - values_np[t]
        gae = delta + GAMMA * LAMBDA_GAE * (1 - dones[t]) * gae
        advantages.insert(0, gae)

    advantages = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
    returns = advantages + torch.tensor(values_np[:-1], device=DEVICE)

    # нормализация advantage
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    states = torch.stack(states)
    actions = torch.stack(actions)
    log_probs_old = torch.stack(log_probs).detach()

    # --------- PPO UPDATE ---------
    for _ in range(PPO_EPOCHS):
        logits, values_new = model(states)
        dist = torch.distributions.Categorical(logits=logits)

        log_probs_new = dist.log_prob(actions)
        ratio = torch.exp(log_probs_new - log_probs_old)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = (returns - values_new).pow(2).mean()
        entropy = dist.entropy().mean()

        loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_BONUS * entropy

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    batch_best = max(pipes_batch) if pipes_batch else 0
    batch_mean = float(np.mean(pipes_batch)) if pipes_batch else 0.0

    print(
        f"Episodes: {episode_counter:4d} | "
        f"Best pipes(batch): {batch_best:2d} | "
        f"Mean pipes(batch): {batch_mean:.2f} | "
        f"Global best: {best_pipes}"
    )

    # --------- SAVE BEST ---------
    if batch_best >= best_pipes + DEMO_DELTA_PIPES:
        best_pipes = batch_best
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"=== NEW BEST: {best_pipes} pipes (model saved) ===")

print("=== TRAINING FINISHED ===")
