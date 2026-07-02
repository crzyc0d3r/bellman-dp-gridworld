"""Dynamic programming on a known MDP: the four classic algorithms.

All four are direct translations of the Bellman equations:

- iterative policy evaluation  <- Bellman EXPECTATION equation as an update
- policy improvement           <- greedy step over Q(s, a)
- policy iteration             <- evaluate / improve until the policy is stable
- value iteration              <- Bellman OPTIMALITY equation as an update
"""

import numpy as np


def q_from_v(env, V, s, gamma):
    """Compute Q(s, a) for every action from the current value estimate V."""
    q = np.zeros(env.n_actions)
    for a in range(env.n_actions):
        for prob, nxt, reward, done in env.transitions[s][a]:
            q[a] += prob * (reward + (0.0 if done else gamma * V[nxt]))
    return q


def policy_evaluation(env, policy, gamma=0.99, theta=1e-8, max_sweeps=10_000):
    """Iterate the Bellman expectation equation until V_pi converges.

    `policy` is an (n_states, n_actions) array of action probabilities.
    Returns (V, sweeps).
    """
    V = np.zeros(env.n_states)
    for sweep in range(1, max_sweeps + 1):
        delta = 0.0
        for s in range(env.n_states):
            v_new = float(policy[s] @ q_from_v(env, V, s, gamma))
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            return V, sweep
    return V, max_sweeps


def policy_improvement(env, V, gamma=0.99):
    """Return the deterministic policy greedy with respect to V."""
    return np.array([int(np.argmax(q_from_v(env, V, s, gamma)))
                     for s in range(env.n_states)])


def policy_iteration(env, gamma=0.99, theta=1e-8):
    """Alternate full evaluation and greedy improvement until stable."""
    policy = np.zeros(env.n_states, dtype=int)  # start: always "up"
    iterations = 0
    total_eval_sweeps = 0
    while True:
        iterations += 1
        stochastic = np.eye(env.n_actions)[policy]  # one-hot rows
        V, sweeps = policy_evaluation(env, stochastic, gamma, theta)
        total_eval_sweeps += sweeps
        new_policy = policy_improvement(env, V, gamma)
        if np.array_equal(new_policy, policy):
            return V, policy, iterations, total_eval_sweeps
        policy = new_policy


def value_iteration(env, gamma=0.99, theta=1e-8, max_sweeps=10_000):
    """Iterate the Bellman optimality equation; extract the greedy policy."""
    V = np.zeros(env.n_states)
    for sweep in range(1, max_sweeps + 1):
        delta = 0.0
        for s in range(env.n_states):
            v_new = float(q_from_v(env, V, s, gamma).max())
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            return V, policy_improvement(env, V, gamma), sweep
    return V, policy_improvement(env, V, gamma), max_sweeps
