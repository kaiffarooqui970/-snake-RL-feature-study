"""
Snake game environment for reinforcement learning.

The game logic runs without any graphics, so training is fast.
Pass render=True to open a pygame window and watch the snake.

State  : 11 binary features (v1), or 14 features with v2=True:
         the 11 plus flood-fill free space after straight / right / left
Actions: 0 = straight, 1 = turn right, 2 = turn left
Reward : +10 eat food, -10 die, 0 otherwise
"""

import random
from collections import deque, namedtuple
from enum import Enum

import numpy as np


class Direction(Enum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


# Clockwise order: turning right = next item, turning left = previous item
CLOCKWISE = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]

Point = namedtuple("Point", "x y")

# Colours for rendering
WHITE = (240, 240, 240)
RED = (220, 60, 60)
GREEN_HEAD = (30, 160, 110)
GREEN_BODY = (90, 200, 150)
BLACK = (20, 20, 20)


class SnakeGame:
    def __init__(self, width=20, height=20, render=False, block=25, speed=30, v2=False):
        """
        width, height : grid size in cells
        render        : open a pygame window if True
        block         : pixel size of one cell (only for rendering)
        speed         : frames per second when rendering
        v2            : add 3 flood-fill features to the state (14 instead of 11)
        """
        self.v2 = v2
        self.w = width
        self.h = height
        self.render_mode = render
        self.block = block
        self.speed = speed

        if self.render_mode:
            import pygame
            self.pygame = pygame
            pygame.init()
            self.font = pygame.font.SysFont("arial", 20)
            self.display = pygame.display.set_mode((self.w * block, self.h * block))
            pygame.display.set_caption("Self-learning Snake (DQN)")
            self.clock = pygame.time.Clock()

        self.reset()

    # ------------------------------------------------------------------ #
    # Core game
    # ------------------------------------------------------------------ #
    def reset(self):
        """Start a new game and return the first state."""
        self.direction = Direction.RIGHT
        cx, cy = self.w // 2, self.h // 2
        self.head = Point(cx, cy)
        self.snake = [self.head, Point(cx - 1, cy), Point(cx - 2, cy)]
        self.score = 0
        self.frame = 0
        self.food = None
        self._place_food()
        return self.get_state()

    def _place_food(self):
        empty = [Point(x, y) for x in range(self.w) for y in range(self.h)
                 if Point(x, y) not in self.snake]
        self.food = random.choice(empty) if empty else None

    def step(self, action):
        """
        Apply one action.
        Returns: next_state, reward, done, score
        """
        self.frame += 1

        if self.render_mode:
            for event in self.pygame.event.get():
                if event.type == self.pygame.QUIT:
                    self.pygame.quit()
                    raise SystemExit

        self._move(action)
        self.snake.insert(0, self.head)

        # Death: hit wall / itself, or wandering too long without eating
        if self.is_collision() or self.frame > 100 * len(self.snake):
            return self.get_state(), -10, True, self.score

        reward = 0
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
            if self.food is None:          # board completely filled: perfect game
                return self.get_state(), reward, True, self.score
        else:
            self.snake.pop()               # no food: tail moves forward

        if self.render_mode:
            self._draw()
            self.clock.tick(self.speed)

        return self.get_state(), reward, False, self.score

    def _move(self, action):
        """Turn relative to the current direction, then move one cell."""
        idx = CLOCKWISE.index(self.direction)
        if action == 1:                    # turn right
            idx = (idx + 1) % 4
        elif action == 2:                  # turn left
            idx = (idx - 1) % 4
        self.direction = CLOCKWISE[idx]

        x, y = self.head
        if self.direction == Direction.RIGHT:
            x += 1
        elif self.direction == Direction.LEFT:
            x -= 1
        elif self.direction == Direction.DOWN:
            y += 1
        elif self.direction == Direction.UP:
            y -= 1
        self.head = Point(x, y)

    def is_collision(self, pt=None):
        pt = self.head if pt is None else pt
        if pt.x < 0 or pt.x >= self.w or pt.y < 0 or pt.y >= self.h:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def flood_fill(self, start, blocked):
        """
        Breadth-first search: how many free cells can be reached from `start`
        moving up/down/left/right without crossing a wall or a `blocked` cell?
        `start` itself counts. Returns 0 if `start` is a wall or blocked.
        """
        if not (0 <= start.x < self.w and 0 <= start.y < self.h) or start in blocked:
            return 0
        seen = {start}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for nb in (Point(x + 1, y), Point(x - 1, y), Point(x, y + 1), Point(x, y - 1)):
                if (0 <= nb.x < self.w and 0 <= nb.y < self.h
                        and nb not in blocked and nb not in seen):
                    seen.add(nb)
                    queue.append(nb)
        return len(seen)

    # ------------------------------------------------------------------ #
    # State: what the agent "sees"
    # ------------------------------------------------------------------ #
    def get_state(self):
        """
        11 binary features:
          [danger straight, danger right, danger left,
           moving left, moving right, moving up, moving down,
           food left, food right, food up, food down]
        v2 adds 3 features in [0, 1]:
          [space straight, space right, space left]
        = cells reachable after that move / (w * h)
        """
        head = self.snake[0]
        p_l = Point(head.x - 1, head.y)
        p_r = Point(head.x + 1, head.y)
        p_u = Point(head.x, head.y - 1)
        p_d = Point(head.x, head.y + 1)

        d_l = self.direction == Direction.LEFT
        d_r = self.direction == Direction.RIGHT
        d_u = self.direction == Direction.UP
        d_d = self.direction == Direction.DOWN

        danger_straight = ((d_r and self.is_collision(p_r)) or (d_l and self.is_collision(p_l)) or
                           (d_u and self.is_collision(p_u)) or (d_d and self.is_collision(p_d)))
        danger_right = ((d_u and self.is_collision(p_r)) or (d_d and self.is_collision(p_l)) or
                        (d_l and self.is_collision(p_u)) or (d_r and self.is_collision(p_d)))
        danger_left = ((d_d and self.is_collision(p_r)) or (d_u and self.is_collision(p_l)) or
                       (d_r and self.is_collision(p_u)) or (d_l and self.is_collision(p_d)))

        food = self.food if self.food is not None else head
        state = [
            danger_straight, danger_right, danger_left,
            d_l, d_r, d_u, d_d,
            food.x < head.x,   # food left
            food.x > head.x,   # food right
            food.y < head.y,   # food up
            food.y > head.y,   # food down
        ]

        if self.v2:
            # Cell the head would enter for each relative action
            idx = CLOCKWISE.index(self.direction)
            step_of = {Direction.RIGHT: p_r, Direction.LEFT: p_l, Direction.UP: p_u, Direction.DOWN: p_d}
            targets = [step_of[CLOCKWISE[idx]],            # straight
                       step_of[CLOCKWISE[(idx + 1) % 4]],  # right
                       step_of[CLOCKWISE[(idx - 1) % 4]]]  # left
            # After one move the tail has slid forward, so it is free; the rest of the body
            # (including the current head, which becomes neck) stays blocked.
            blocked = set(self.snake[:-1])
            area = self.w * self.h
            for p in targets:
                # Entering a deadly cell (wall, body, or the tail itself, which the game's
                # step() treats as a collision) leaves zero space.
                state.append(0.0 if self.is_collision(p) else self.flood_fill(p, blocked) / area)

        return np.array(state, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _draw(self):
        pg, b = self.pygame, self.block
        self.display.fill(BLACK)
        for i, pt in enumerate(self.snake):
            colour = GREEN_HEAD if i == 0 else GREEN_BODY
            pg.draw.rect(self.display, colour, pg.Rect(pt.x * b + 1, pt.y * b + 1, b - 2, b - 2), border_radius=4)
        if self.food is not None:
            pg.draw.rect(self.display, RED, pg.Rect(self.food.x * b + 3, self.food.y * b + 3, b - 6, b - 6),
                         border_radius=8)
        text = self.font.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(text, (8, 6))
        pg.display.flip()
