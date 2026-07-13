from collections import defaultdict
from gridworld_gym import GridWorld

def transition(env, state, action):
    if state == env.goal_state or state == (1, 3):
        return state, 0.0, True
    action_move_map = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    move = action_move_map[action]
    ny, nx = state[0] + move[0], state[1] + move[1]
    next_state = (ny, nx)
    if (nx < 0 or nx >= len(env.reward_map[0]) or
        ny < 0 or ny >= len(env.reward_map) or
        next_state == env.wall_state):
        next_state = state
    reward = env.reward_map[next_state]
    done = (next_state == env.goal_state) or (next_state == (1, 3))
    return next_state, reward, done

def eval_onestep(pi, V, env, gamma=0.9):
    new_V = V.copy()
    for state in env.states():
        if state == env.wall_state:
            continue
        if state == env.goal_state or state == (1, 3):
            new_V[state] = 0
            continue
        action_probs = pi[state]
        total = 0
        for action, action_prob in action_probs.items():
            next_state, reward, done = transition(env, state, action)
            next_val = 0 if done else V[next_state]
            total += action_prob * (reward + gamma * next_val)
        new_V[state] = total
    return new_V

def policy_eval(pi, V, env, gamma=0.9, threshold=0.0005):
    while True:
        old_V = dict(V)
        V = eval_onestep(pi, V, env, gamma)
        delta = 0
        for state in V:
            if state == env.wall_state:
                continue
            delta = max(delta, abs(V[state] - old_V.get(state, 0)))
        if delta < threshold:
            break
    return V

def policy_iteration(pi, V, env, gamma=0.9, threshold=0.0005):
    while True:
        V = policy_eval(pi, V, env, gamma, threshold)
        policy_stable = True
        for state in env.states():
            if state == env.wall_state or state == env.goal_state or state == (1, 3):
                continue
            old_action = max(pi[state], key=pi[state].get)
            action_values = {}
            for action in range(4):
                next_state, reward, done = transition(env, state, action)
                next_val = 0 if done else V[next_state]
                action_values[action] = reward + gamma * next_val
            best_action = max(action_values, key=action_values.get)
            new_pi = {a: 1.0 if a == best_action else 0.0 for a in range(4)}
            pi[state] = new_pi
            if old_action != best_action:
                policy_stable = False
        if policy_stable:
            break
    return pi, V

def value_iteration(pi, V, env, gamma=0.9, threshold=0.0005):
    while True:
        old_V = dict(V)
        for state in env.states():
            if state == env.wall_state:
                continue
            if state == env.goal_state or state == (1, 3):
                V[state] = 0
                continue
            action_values = {}
            for action in range(4):
                next_state, reward, done = transition(env, state, action)
                next_val = 0 if done else old_V[next_state]
                action_values[action] = reward + gamma * next_val
            V[state] = max(action_values.values())
        delta = 0
        for state in V:
            if state == env.wall_state:
                continue
            delta = max(delta, abs(V[state] - old_V.get(state, 0)))
        if delta < threshold:
            break
    for state in env.states():
        if state == env.wall_state or state == env.goal_state or state == (1, 3):
            continue
        action_values = {}
        for action in range(4):
            next_state, reward, done = transition(env, state, action)
            next_val = 0 if done else V[next_state]
            action_values[action] = reward + gamma * next_val
        best_action = max(action_values, key=action_values.get)
        pi[state] = {a: 1.0 if a == best_action else 0.0 for a in range(4)}
    return pi, V

env = GridWorld()
V = defaultdict(lambda: 0)
pi = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})

pi, V = policy_iteration(pi, V, env)