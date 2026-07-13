import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

class Bandit:
    def __init__(self, arms=5):
        self.rates = np.random.rand(arms)

    def play(self, arm):
        rate = self.rates[arm]
        if rate > np.random.rand():
            return 1
        else:
            return 0


class Agent:
    def __init__(self, epsilon, action_size=5):
        self.epsilon = epsilon
        self.Qs = np.zeros(action_size)
        self.ns = np.zeros(action_size)

    def update(self, action, reward):
        self.ns[action] += 1
        self.Qs[action] += (reward - self.Qs[action]) / self.ns[action]

    def get_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(0, len(self.Qs))
        return np.argmax(self.Qs)


bandit = Bandit()
rewards = []
Q = 0
steps = 1000
epsilon = 0.05
agent = Agent(epsilon)
total_reward = 0
total_rewards = []
rates = []

for step in range(steps):
    action = agent.get_action()
    reward = bandit.play(action)
    agent.update(action, reward)
    total_reward += reward
    total_rewards.append(total_reward)
    rates.append(total_reward / (step+1))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(total_rewards)
plt.xlabel('Steps')
plt.ylabel('Cumulative Reward')
plt.title('Cumulative Reward over Time')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(rates)
plt.xlabel('Steps')
plt.ylabel('Average Reward Rate')
plt.title(f'Average Reward Rate (ε={epsilon})')
plt.grid(True, alpha=0.3)

optimal_rate = max(bandit.rates)
plt.axhline(y=optimal_rate, color='r', linestyle='--', label=f'Optimal Rate: {optimal_rate:.3f}')
plt.legend()

plt.tight_layout()
plt.show()


print(f"最优臂的真实回报率: {max(bandit.rates):.3f}")
print(f"最终平均奖励率: {rates[-1]:.3f}")
print(f"各臂的估计价值: {agent.Qs}")
print(f"各臂被选择的次数: {agent.ns}")