# gridworld_results.py
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from gridworld_gym import GridWorld
from gridworld_MC import MCAgent
from gridworld_SARSA import SarsaAgent
from gridworld_Qlearning import QLearningAgent
from gridworld_DynaQ import DynaQAgent
from gridworld_DP import policy_iteration

# 修复原环境 states() 方法
def patched_states(self):
    for i in range(self.reward_map.shape[0]):
        for j in range(self.reward_map.shape[1]):
            yield (i, j)
GridWorld.states = patched_states

# ========== 超参数 ==========
SEEDS = [42, 123, 456, 789, 101112]   # 5个随机种子
EPISODES = 1500
GAMMA = 0.9
WINDOW = 5        # 滑动平均窗口（较小，保留细节）
N_SEEDS = len(SEEDS)

# ========== 通用训练函数（单种子） ==========
def train_agent_single_seed(agent_class, env, episodes, seed, **agent_kwargs):
    random.seed(seed)
    np.random.seed(seed)
    agent = agent_class(**agent_kwargs)
    episode_returns = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        if hasattr(agent, 'reset'):
            agent.reset()

        while not done:
            action = agent.get_action(state)
            next_state, reward, done = env.step(action)
            total_reward += reward

            if agent_class == SarsaAgent:
                agent.update(state, action, reward, done)
                if done:
                    agent.update(next_state, None, None, None)
            elif agent_class == MCAgent:
                agent.add(state, action, reward)
            else:  # Q-learning, Dyna-Q
                agent.update(state, action, reward, next_state, done)

            state = next_state

        if agent_class == MCAgent:
            agent.eval()

        episode_returns.append(total_reward)

    return episode_returns

# ========== 多种子运行，返回均值和标准差 ==========
def train_agent_multiseed(agent_class, env, episodes, seeds, **agent_kwargs):
    all_returns = []
    for seed in seeds:
        returns = train_agent_single_seed(agent_class, env, episodes, seed, **agent_kwargs)
        all_returns.append(returns)
    all_returns = np.array(all_returns)          # shape: (n_seeds, episodes)
    mean_returns = np.mean(all_returns, axis=0)
    std_returns = np.std(all_returns, axis=0)
    return mean_returns, std_returns

# ========== DP 最优策略评估 ==========
def evaluate_dp_policy(env, pi, num_episodes=1000):
    total_returns = 0.0
    for _ in range(num_episodes):
        state = env.reset()
        ep_return = 0.0
        done = False
        while not done:
            action = max(pi[state], key=pi[state].get)
            next_state, reward, done = env.step(action)
            ep_return += reward
            state = next_state
        total_returns += ep_return
    return total_returns / num_episodes

# ========== 计算收敛速度（达到最优性能 90% 的 episode） ==========
def convergence_episode(returns, optimal_return, ratio=0.9):
    target = optimal_return * ratio
    for i, ret in enumerate(returns):
        if ret >= target:
            return i
    return len(returns)

# ========== 平滑函数 ==========
def smooth(data, window=WINDOW):
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i+1]))
    return np.array(smoothed)

# ========== 主函数 ==========
def main():
    env = GridWorld()

    # 1. DP 策略迭代（离线最优）
    print("Running Policy Iteration (DP)...")
    V_init = defaultdict(lambda: 0.0)
    pi_init = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})
    optimal_pi, _ = policy_iteration(pi_init, V_init, env, gamma=GAMMA)
    dp_baseline = evaluate_dp_policy(env, optimal_pi)
    print(f"DP optimal average return: {dp_baseline:.3f}")

    # 2. 定义要对比的算法
    agents_config = [
        ("MC", MCAgent, {}),
        ("SARSA", SarsaAgent, {}),
        ("Q-learning", QLearningAgent, {}),
        ("Dyna-Q (5 steps)", DynaQAgent, {"planning_steps": 5})
    ]

    results = {}   # name -> (mean_returns, std_returns)
    convergence_info = {}

    for name, agent_cls, kwargs in agents_config:
        print(f"Training {name} with {N_SEEDS} seeds...")
        mean_ret, std_ret = train_agent_multiseed(agent_cls, env, EPISODES, SEEDS, **kwargs)
        results[name] = (mean_ret, std_ret)
        # 计算收敛 episode（使用平滑后的均值，减少噪声）
        smoothed_mean = smooth(mean_ret, window=10)
        conv_ep = convergence_episode(smoothed_mean, dp_baseline, ratio=0.9)
        convergence_info[name] = conv_ep
        print(f"  Final avg return (last 100 eps): {np.mean(mean_ret[-100:]):.3f} ± {np.std(std_ret[-100:]):.3f}")
        print(f"  Converges to 90% of optimal at episode: {conv_ep}")

    # 3. 绘图：均值 ± 标准差（带置信带）
    plt.figure(figsize=(14, 7))
    colors = ['blue', 'green', 'red', 'purple']
    for (name, (mean_ret, std_ret)), color in zip(results.items(), colors):
        episodes_range = np.arange(len(mean_ret))
        # 平滑均值和标准差（可选，使曲线更清晰）
        mean_smooth = smooth(mean_ret, window=WINDOW)
        std_smooth = smooth(std_ret, window=WINDOW)
        plt.plot(episodes_range, mean_smooth, label=name, linewidth=2, color=color)
        plt.fill_between(episodes_range, mean_smooth - std_smooth, mean_smooth + std_smooth,
                         alpha=0.2, color=color)

    # DP 最优基线
    plt.axhline(y=dp_baseline, color='black', linestyle='--', linewidth=1.5,
                label=f"DP optimal ({dp_baseline:.2f})")

    plt.xlabel("Episode")
    plt.ylabel("Total Return per Episode")
    plt.title(f"Learning Curves (mean ± 1 std over {N_SEEDS} seeds, smoothed w={WINDOW})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("comparison_curves.png", dpi=150)
    plt.show()

    # 4. 额外输出收敛对比表
    print("\n=== Convergence Comparison (episodes to reach 90% of optimal) ===")
    for name, ep in sorted(convergence_info.items(), key=lambda x: x[1]):
        print(f"{name:20s}: {ep:4d} episodes")

if __name__ == "__main__":
    main()