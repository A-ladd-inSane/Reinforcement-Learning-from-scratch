import random as rd
import gymnasium as gym
import numpy as np
import torch as th
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import deque
from tqdm import tqdm



class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        transitions = rd.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done

    def size(self):
        return len(self.buffer)


class Qnet(th.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Qnet, self).__init__()
        self.fc1 = th.nn.Linear(state_dim, hidden_dim)
        self.fc2 = th.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = th.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.silu(self.fc1(x))
        x = F.leaky_relu(self.fc2(x))
        return self.fc3(x)


class DDQN:
    def __init__(self,
                 state_dim,
                 action_dim,
                 hidden_dim=128,
                 learning_rate=0.0005,
                 gamma=0.98,
                 epsilon=0.15,
                 epsilon_decay=0.98,
                 target_update=50,
                 device=th.device("cuda") if th.cuda.is_available() else th.device("cpu")):
        self.action_dim = action_dim
        self.q_net = Qnet(state_dim, hidden_dim, action_dim).to(device)
        self.target_q_net = Qnet(state_dim, hidden_dim, action_dim).to(device)
        self.optimizer = th.optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.device = device
        self.count = 0

    def get_action(self, state):
        self.epsilon *= self.epsilon_decay
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = th.tensor([state], dtype=th.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action

    def max_q_value(self, state):
        state = th.tensor([state], dtype=th.float).to(self.device)
        return self.q_net(state).max().item()

    def update(self, transition_dict):
        states = th.tensor(transition_dict["state"], dtype=th.float).to(self.device)
        actions = th.tensor(transition_dict["action"]).view(-1, 1).to(self.device)
        rewards = th.tensor(transition_dict["reward"], dtype=th.float).view(-1, 1).to(self.device)
        next_states = th.tensor(transition_dict["next_state"], dtype=th.float).to(self.device)
        dones = th.tensor(transition_dict['done'], dtype=th.float).view(-1, 1).to(self.device)

        q_values = self.q_net(states).gather(1, actions)
        max_action = self.q_net(next_states).max(1)[1].view(-1, 1)
        max_a_next_q_values = self.target_q_net(next_states).gather(1, max_action)
        q_targets = rewards + self.gamma * max_a_next_q_values * (1 - dones)

        dqn_loss = th.mean(F.mse_loss(q_values, q_targets))
        self.optimizer.zero_grad()
        dqn_loss.backward()
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.count += 1


num_episodes = 1500
buffer_size = 5000
minimal_size = 500
batch_size = 64
device = th.device("cuda") if th.cuda.is_available() else th.device("cpu")

env = gym.make('LunarLander-v3')
rd.seed(0)
np.random.seed(0)
env.reset(seed=0)
th.manual_seed(0)

replay_buffer = ReplayBuffer(buffer_size)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = DDQN(state_dim, action_dim, device=device)

return_list = []

for episode in tqdm(range(num_episodes), desc="DDQN Training"):
    state, _ = env.reset()
    episode_return = 0
    done = False
    while not done:
        action = agent.get_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay_buffer.add(state, action, reward, next_state, done)
        state = next_state
        episode_return += reward

        if replay_buffer.size() > minimal_size:
            states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
            transition_dict = {
                'state': states,
                'action': actions,
                'reward': rewards,
                'next_state': next_states,
                'done': dones
            }
            agent.update(transition_dict)

    return_list.append(episode_return)

    if (episode + 1) % 50 == 0:
        print(f"Episode {episode+1}, Average Return (last 10): {np.mean(return_list[-10:]):.2f}")

plt.figure(figsize=(10, 5))
plt.plot(return_list, alpha=0.6, label='Episode Return')
window = 20
smooth_returns = np.convolve(return_list, np.ones(window)/window, mode='valid')
plt.plot(np.arange(window-1, num_episodes), smooth_returns, 'r', label=f'Moving Avg ({window} episodes)')
plt.xlabel('Episode')
plt.ylabel('Return')
plt.title('DDQN on LunarLander-v3')
plt.legend()
plt.grid(True)
plt.show()


from moviepy import ImageSequenceClip

# 创建用于录制的环境（rgb_array 模式，不显示窗口）
env_video = gym.make('LunarLander-v3', render_mode='rgb_array')
state, _ = env_video.reset()
frames = []
done = False
episode_return_video = 0

while not done:
    frame = env_video.render()
    frames.append(frame)

    action = agent.get_action(state)
    next_state, reward, terminated, truncated, _ = env_video.step(action)
    done = terminated or truncated
    state = next_state
    episode_return_video += reward

env_video.close()

print(f"Last episode return (video): {episode_return_video}")

clip = ImageSequenceClip(frames, fps=30)
clip.write_videofile("ddqn_lunar_lander_last_episode.mp4", codec='libx264')
print("Video saved as ddqn_lunar_lander_last_episode.mp4")