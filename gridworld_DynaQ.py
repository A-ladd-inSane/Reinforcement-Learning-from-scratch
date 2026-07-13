from collections import defaultdict
import numpy as np
from gridworld_gym import GridWorld
from gridworld_MC import greedy_probs
import random as rd


rd.seed(0)
class DynaQAgent:
    def __init__(self, planning_steps=5):
        self.gamma = 0.9
        self.alpha = 0.5
        self.epsilon = 0.1
        self.action_size = 4
        self.planning_steps = planning_steps
        random_action = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        self.pi = defaultdict(lambda: random_action)
        self.b = defaultdict(lambda: random_action)
        self.Q = defaultdict(lambda: 0.0)
        self.model = {}
        self.visited_states = set()

    def get_action(self, state):
        action_probs = self.b[state]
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
        self.pi[state] = greedy_probs(self.Q, state, epsilon=0)
        self.b[state] = greedy_probs(self.Q, state, self.epsilon)
        self.model[(state, action)] = (reward, next_state)
        self.visited_states.add(state)

        for _ in range(self.planning_steps):
            if not self.visited_states:
                continue
            s_rand = rd.choice(list(self.visited_states))
            a_rand = rd.randrange(0, self.action_size)
            if (s_rand, a_rand) not in self.model:
                continue
            r_rand, s_prime_rand = self.model[(s_rand, a_rand)]
            if s_prime_rand is None or (isinstance(s_prime_rand, tuple) and s_prime_rand == ()):
                next_q_max_rand = 0
            else:
                next_qs_rand = [self.Q[(s_prime_rand, a)] for a in range(self.action_size)]
                next_q_max_rand = np.max(next_qs_rand)
            target_rand = r_rand + self.gamma * next_q_max_rand
            self.Q[(s_rand, a_rand)] += self.alpha * (target_rand - self.Q[(s_rand, a_rand)])
            self.pi[s_rand] = greedy_probs(self.Q, s_rand, epsilon=0)
            self.b[s_rand] = greedy_probs(self.Q, s_rand, self.epsilon)


env = GridWorld()
agent = DynaQAgent()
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