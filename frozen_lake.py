import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


environment = gym.make("FrozenLake-v1", is_slippery=False)

obs_n = environment.observation_space.n
act_n = environment.action_space.n
Q_table = np.zeros((obs_n, act_n))

epochs = 1000
alpha = 0.5
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.998

outcomes = []

print('Q-table before training:')
print(Q_table)

for _ in range(epochs):
    state, _ = environment.reset()
    done = False
    outcomes.append('Failure')

    while not done:
        if np.max(Q_table[state]) > 0:
            action = np.argmax(Q_table[state])
        else:
            action = environment.action_space.sample()
        new_state, reward, done, truncated, info = environment.step(action)
        Q_table[state, action] = (Q_table[state, action] +
                                  alpha * (reward +
                                           gamma * np.max(Q_table[new_state]) - Q_table[state, action]))
        state = new_state
        if reward:
            outcomes[-1] = 'Success'

print()
print('===========================================')
print('Q-table after training:')
print(Q_table)


plt.figure(figsize=(12, 5))
plt.xlabel("Run number")
plt.ylabel("Outcome")
ax = plt.gca()
ax.set_facecolor('#efeeea')
plt.bar(range(len(outcomes)), outcomes, color="#0A047A", width=1.0)
plt.show()


from gymnasium.wrappers import RecordVideo

video_env = RecordVideo(
    gym.make("FrozenLake-v1", is_slippery=False, render_mode="rgb_array"),
    "./videos",
)

state, _ = video_env.reset()
done = False

while not done:
    action = np.argmax(Q_table[state])
    state, reward, done, truncated, info = video_env.step(action)

video_env.close()
print("Video saved to ./videos/")