from collections import defaultdict
import numpy as np
from gridworld_gym import GridWorld


def greedy_probs(Q, state, epsilon=0.05, action_size=4):
    qs = [Q[(state, action)] for action in range(action_size)]
    max_action = np.argmax(qs)
    base_prob = epsilon / action_size
    action_probs = {action: base_prob for action in range(action_size)}
    action_probs[max_action] += (1 - epsilon)
    return action_probs


class MCAgent:
    def __init__(self):
        self.gamma = 0.9
        self.alpha = 0.5
        self.action_size = 4
        random_actions = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        self.pi = defaultdict(lambda: random_actions.copy())
        self.Q = defaultdict(lambda: 0.0)
        self.cnts = defaultdict(lambda: 0)
        self.memory = []

    def get_action(self, state):
        action_prob = self.pi[state]
        actions = list(action_prob.keys())
        probs = list(action_prob.values())
        return np.random.choice(actions, p=probs)

    def add(self, state, action, reward):
        self.memory.append((state, action, reward))

    def reset(self):
        self.memory = []

    def eval(self):
        G = 0
        for state, action, reward in reversed(self.memory):
            G = self.gamma * G + reward
            self.Q[(state, action)] += (G - self.Q[(state, action)]) * self.alpha
            self.pi[state] = greedy_probs(self.Q, state, epsilon=0.1, action_size=self.action_size)


agent = MCAgent()
env = GridWorld()

episodes = 1500
for episode in range(episodes):
    state = env.reset()
    agent.reset()
    while True:
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        agent.add(state, action, reward)
        if done:
            agent.eval()
            break
        state = next_state