import numpy as np


class GridWorld:
    def __init__(self):
        self.action_space = [0, 1, 2, 3]
        self.action_meaning = {
            0: "UP",
            1: "DOWN",
            2: "LEFT",
            3: "RIGHT"
        }
        self.reward_map = np.array(
               [[0, 0, 0, 1.0],
                [0, None, 0, -1.0],
                [0, 0, 0, 0]]
        )
        self.goal_state = (0, 3)
        self.wall_state = (1, 1)
        self.start_state = (2, 0)
        self.done = False

    def actions(self):
        return self.action_space

    def states(self):
        for i in range(self.reward_map.shape[0]):
            for j in range(self.reward_map.shape[1]):
                yield (i, j)

    def reset(self):
        self.agent_state = self.start_state
        self.done = False
        return self.agent_state

    def step(self, action):
        if self.done:
            raise ValueError("Episode already done, please reset.")
        action_move_map = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        move = action_move_map[action]
        next_state = (self.agent_state[0] + move[0], self.agent_state[1] + move[1])
        ny, nx = next_state

        if not(nx < 0 or nx >= len(self.reward_map[0])
               or ny < 0 or ny >= len(self.reward_map)
               or next_state == self.wall_state):
            self.agent_state = next_state

        if self.agent_state == self.goal_state or self.agent_state == (1, 3):
            self.done = True

        return self.agent_state, self.reward_map[self.agent_state], self.done