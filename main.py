"""Solve the gridworld with all four dynamic-programming algorithms.

Usage:
    python main.py
"""

import numpy as np

from dp import policy_evaluation, policy_iteration, value_iteration
from gridworld import GridWorld

GAMMA = 0.99


def main() -> None:
    env = GridWorld(slip=0.2, step_reward=-1.0)

    # 1) Iterative policy evaluation of the uniform-random policy
    #    (pure Bellman EXPECTATION equation, no control).
    uniform = np.full((env.n_states, env.n_actions), 1.0 / env.n_actions)
    v_rand, sweeps = policy_evaluation(env, uniform, gamma=GAMMA)
    print("=" * 60)
    print(f"1) V of the uniform-random policy  (converged in {sweeps} sweeps)")
    print("=" * 60)
    print(env.render_values(v_rand))
    print()

    # 2) Policy iteration (evaluate -> improve -> repeat).
    v_pi, pi_policy, pi_iters, eval_sweeps = policy_iteration(env, gamma=GAMMA)
    print("=" * 60)
    print(f"2) Policy iteration: {pi_iters} improvement rounds, "
          f"{eval_sweeps} total evaluation sweeps")
    print("=" * 60)
    print(env.render_values(v_pi))
    print()
    print(env.render_policy(pi_policy))
    print()

    # 3) Value iteration (pure Bellman OPTIMALITY equation).
    v_vi, vi_policy, vi_sweeps = value_iteration(env, gamma=GAMMA)
    print("=" * 60)
    print(f"3) Value iteration: converged in {vi_sweeps} sweeps")
    print("=" * 60)
    print(env.render_values(v_vi))
    print()
    print(env.render_policy(vi_policy))
    print()

    # 4) Agreement check: both control algorithms find the same optimum.
    max_gap = float(np.max(np.abs(v_pi - v_vi)))
    same_policy = bool(np.array_equal(pi_policy, vi_policy))
    print("=" * 60)
    print("4) Agreement between policy iteration and value iteration")
    print("=" * 60)
    print(f"max |V_pi - V_vi| = {max_gap:.2e}")
    print(f"identical greedy policies: {same_policy}")
    print()
    print("Both algorithms are fixed-point solvers for the same Bellman")
    print("optimality equation; they must agree on V* (and on the greedy")
    print("policy, up to exact ties in Q-values).")


if __name__ == "__main__":
    main()
