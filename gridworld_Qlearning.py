from collections import defaultdict
import numpy as np
from gridworld_gym import GridWorld
from gridworld_MC import greedy_probs


class QLearningAgent:
    def __init__(self):
        self.gamma = 0.9
        self.epsilon = 0.1
        self.alpha = 0.5
        self.action_size = 4
        random_action = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        self.pi = defaultdict(lambda: random_action.copy())
        self.Q = defaultdict(lambda: 0.0)

    def get_action(self, state):
        action_probs = greedy_probs(self.Q, state, self.epsilon, self.action_size)
        actions = list(action_probs.keys())
        probs = list(action_probs.values())
        return np.random.choice(actions, p=probs)

    def update(self, state, action, reward, next_state, done):
        if done:
            next_q_max = 0
        else:
            next_qs = [self.Q[(next_state, a)] for a in range(self.action_size)]
            next_q_max = np.max(next_qs)
        target = reward + self.gamma * next_q_max
        self.Q[(state, action)] += self.alpha * (target - self.Q[(state, action)])
        self.pi[state] = greedy_probs(self.Q, state, epsilon=0, action_size=self.action_size)


env = GridWorld()
agent = QLearningAgent()
episodes = 1500

for episode in range(episodes):
    state = env.reset()
    while True:
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        agent.update(state, action, reward, next_state, done)
        if done:
            break
        state = next_state