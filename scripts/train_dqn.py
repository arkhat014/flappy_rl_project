import os
import csv
import torch

from env.flappy_env import FlappyEnv
from agents.dqn_agent import DQNAgent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =======================
# ГИПЕРПАРАМЕТРЫ
# =======================
EPISODES = 2196
LR = 1e-3
GAMMA = 0.99

EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.995

BATCH_SIZE = 64
BUFFER_SIZE = 100_000
TARGET_UPDATE_STEPS = 1000

# =======================
# ПАПКИ И ФАЙЛЫ
# =======================
os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)

LOG_PATH = "logs/dqn.csv"
MODEL_PATH = "models/dqn_best.pth"

# =======================
# ENV + AGENT
# =======================
env = FlappyEnv(render=False)
obs_dim = 4
act_dim = 2

agent = DQNAgent(
    obs_dim=obs_dim,
    act_dim=act_dim,
    device=DEVICE,
    lr=LR,
    gamma=GAMMA,
    buffer_size=BUFFER_SIZE,
    batch_size=BATCH_SIZE,
    target_update_steps=TARGET_UPDATE_STEPS,
)

# =======================
# ЛОГ
# =======================
with open(LOG_PATH, "w", newline="") as f:
    csv.writer(f).writerow(["episode", "reward", "pipes", "epsilon"])

best_pipes = -1
epsilon = EPS_START

# =======================
# ОБУЧЕНИЕ
# =======================
for episode in range(1, EPISODES + 1):
    state = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action = agent.act(state, epsilon)
        next_state, reward, done = env.step(action, controller="DQN")

        agent.push(state, action, reward, next_state, done)
        agent.train_step()

        state = next_state
        total_reward += reward

    pipes = int(env.score)
    epsilon = max(EPS_END, epsilon * EPS_DECAY)

    with open(LOG_PATH, "a", newline="") as f:
        csv.writer(f).writerow(
            [episode, float(total_reward), pipes, float(epsilon)]
        )

    if episode % 10 == 0:
        print(
            f"DQN | Ep {episode:4d} | "
            f"pipes: {pipes:3d} | "
            f"reward: {total_reward:7.2f} | "
            f"eps: {epsilon:.3f} | "
            f"best: {best_pipes}"
        )

    if pipes > best_pipes:
        best_pipes = pipes
        agent.save(MODEL_PATH)
        print(f"=== NEW BEST DQN: {best_pipes} pipes (model saved) ===")

print("=== DQN TRAINING FINISHED ===")
print(f"Best pipes: {best_pipes}")
