import os
import csv
import time
import torch
import numpy as np

from env.flappy_env import FlappyEnv
from agents.ppo_agent import ActorCritic

# =========================
# Настройки
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GAMMA = 0.99
LR = 3e-4

EPISODES = 3000

SAVE_DIR = "models"
LOG_DIR = "logs"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

LOG_PATH = os.path.join(LOG_DIR, "ppo_rewards.csv")

# Показываем демо только когда прогресс реально заметный:
DEMO_IMPROVEMENT = 5       # показывать, когда улучшил best_pipes минимум на +5
DEMO_SLEEP_SEC = 0.0       # можно поставить 1.0 если хочешь паузу перед демо

# =========================
# Вспомогательное: один эпизод демо
# =========================
def run_demo(model: ActorCritic):
    # отдельная среда с рендером
    demo_env = FlappyEnv(render=True)
    state = demo_env.reset()
    done = False

    # если у тебя WSLg, окно откроется
    # демо идёт 1 эпизод
    while not done:
        state_t = torch.tensor(state, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            action, _, _ = model.act(state_t)
        state, _, done = demo_env.step(action.item())

    # аккуратное закрытие pygame не обязательно, но полезно
    try:
        import pygame
        pygame.display.quit()
    except Exception:
        pass

# =========================
# Среда тренировки (без окна)
# =========================
env = FlappyEnv(render=False)

# Наблюдение у нас фиксированное: 4 фичи
obs_dim = 4
act_dim = 2  # 0 = nothing, 1 = jump

# =========================
# Модель
# =========================
model = ActorCritic(obs_dim, act_dim).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =========================
# Логи (episode, reward, pipes)
# =========================
with open(LOG_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["episode", "reward", "pipes"])

best_pipes = -1  # лучший результат по трубам

for episode in range(1, EPISODES + 1):
    state = env.reset()
    done = False

    log_probs = []
    values = []
    rewards = []

    while not done:
        state_t = torch.tensor(state, dtype=torch.float32).to(DEVICE)
        action, log_prob, value = model.act(state_t)

        next_state, reward, done = env.step(action.item())

        log_probs.append(log_prob)
        values.append(value)
        rewards.append(reward)

        state = next_state

    # Сколько труб прошёл в этом эпизоде:
    pipes = int(env.score)
    total_reward = float(sum(rewards))

    # returns
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + GAMMA * G
        returns.insert(0, G)

    returns = torch.tensor(returns, dtype=torch.float32).to(DEVICE)
    values = torch.cat(values).squeeze()
    log_probs = torch.stack(log_probs)

    # advantage
    advantage = returns - values.detach()

    # loss (упрощённый actor-critic стиль)
    policy_loss = -(log_probs * advantage).mean()
    value_loss = (returns - values).pow(2).mean()
    loss = policy_loss + 0.5 * value_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # логируем
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([episode, total_reward, pipes])

    # печать статуса
    if episode % 5 == 0:
        print(f"PPO | Ep {episode:4d} | pipes: {pipes:3d} | reward: {total_reward:7.2f} | best: {best_pipes}")

    # =========================
    # Триггер демо: только когда стало лучше минимум на +5 труб
    # =========================
    if pipes >= best_pipes + DEMO_IMPROVEMENT:
        best_pipes = pipes
        ckpt_path = os.path.join(SAVE_DIR, "ppo_best.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"\n=== NEW BEST! pipes={pipes} (saved {ckpt_path}) -> DEMO RUN (render) ===\n")

        if DEMO_SLEEP_SEC > 0:
            time.sleep(DEMO_SLEEP_SEC)

        run_demo(model)

print("=== PPO training done ===")
