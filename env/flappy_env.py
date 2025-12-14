import pygame
import random
import numpy as np

class FlappyEnv:
    def __init__(self, render=False):
        self.render_mode = render
        self.width = 400
        self.height = 600
        self.gravity = 0.5
        self.jump_strength = -8
        self.pipe_gap = 150
        self.pipe_width = 60
        self.pipe_speed = 3

        # x птицы фиксирован
        self.bird_x = 100

        if self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Flappy Bird RL")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 18)

        self.reset()

    def reset(self):
        self.bird_y = self.height // 2
        self.bird_vel = 0.0

        self.pipe_x = self.width
        self.pipe_y = random.randint(150, self.height - 150)

        self.score = 0
        self.done = False
        self.passed_pipe = False

        # кто управлял последним действием (для визуализации)
        self.last_controller = "PPO"  # PPO / A2C / REINFORCE

        return self._get_state()

    def step(self, action, controller="PPO"):
        """
        action: 0 = ничего, 1 = прыжок
        controller: строка для отображения (кто выбрал действие)
        """
        self.last_controller = controller

        # apply action
        if action == 1:
            self.bird_vel = self.jump_strength

        # physics
        self.bird_vel += self.gravity
        self.bird_y += self.bird_vel
        self.pipe_x -= self.pipe_speed

        reward = 0.0

        # начисляем очко, когда птица реально прошла трубу (а не когда труба исчезла)
        if (not self.passed_pipe) and (self.pipe_x + self.pipe_width < self.bird_x):
            self.score += 1
            reward += 1.0
            self.passed_pipe = True

        # respawn трубы
        if self.pipe_x < -self.pipe_width:
            self.pipe_x = self.width
            self.pipe_y = random.randint(150, self.height - 150)
            self.passed_pipe = False

        # collisions
        if self.bird_y < 0 or self.bird_y > self.height:
            reward -= 1.0
            self.done = True

        # collision with pipe area
        in_pipe_x = (self.pipe_x < self.bird_x < self.pipe_x + self.pipe_width)
        in_gap_y = (self.pipe_y - self.pipe_gap // 2 < self.bird_y < self.pipe_y + self.pipe_gap // 2)
        if in_pipe_x and (not in_gap_y):
            reward -= 1.0
            self.done = True

        if self.render_mode:
            self.render()

        return self._get_state(), reward, self.done

    def _get_state(self):
        # 4 фичи (нормированные) — достаточно для обучения
        return np.array([
            self.bird_y / self.height,
            self.bird_vel / 10.0,
            self.pipe_x / self.width,
            self.pipe_y / self.height
        ], dtype=np.float32)

    def render(self):
        self.screen.fill((135, 206, 235))

        # птица — цвет зависит от того, кто “управлял”
        if self.last_controller == "PPO":
            bird_color = (255, 255, 0)
        elif self.last_controller == "A2C":
            bird_color = (0, 128, 255)
        else:
            bird_color = (255, 80, 80)

        pygame.draw.circle(self.screen, bird_color, (self.bird_x, int(self.bird_y)), 12)

        # трубы
        pygame.draw.rect(self.screen, (0, 200, 0),
                         (self.pipe_x, 0, self.pipe_width, self.pipe_y - self.pipe_gap // 2))
        pygame.draw.rect(self.screen, (0, 200, 0),
                         (self.pipe_x, self.pipe_y + self.pipe_gap // 2, self.pipe_width, self.height))

        # HUD
        txt1 = self.font.render(f"Score(pipes): {self.score}", True, (0, 0, 0))
        txt2 = self.font.render(f"Controller: {self.last_controller}", True, (0, 0, 0))
        self.screen.blit(txt1, (10, 10))
        self.screen.blit(txt2, (10, 30))

        pygame.display.flip()
        self.clock.tick(60)
