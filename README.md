# bellman-dp-gridworld

The Bellman equations and the four classic dynamic-programming algorithms of
reinforcement learning, implemented from scratch on a small stochastic
gridworld. CPU-only, numpy-only, runs in a second.

## What it does

Given a fully known MDP (a 4x4 gridworld with a goal, a pit, a wall, slip
probability, and a per-step cost), the demo:

1. **Iterative policy evaluation** — applies the Bellman *expectation*
   equation as an update rule to compute `V` for the uniform-random policy.
2. **Policy improvement** — acts greedily with respect to `Q(s, a)` derived
   from any value estimate.
3. **Policy iteration** — alternates full evaluation and greedy improvement
   until the policy stops changing.
4. **Value iteration** — applies the Bellman *optimality* equation directly,
   then extracts the greedy policy.

It prints the value function as a grid, the policy as arrows, the sweep
counts for each method, and verifies that policy iteration and value
iteration converge to the same `V*` and the same optimal policy — because
both are fixed-point solvers for the same equation.

The dynamics are deliberately stochastic (the agent slips sideways 20% of
the time), so the optimal policy visibly routes *around* the pit instead of
hugging it.

## CODE MAP

| File | Responsibility |
| --- | --- |
| `gridworld.py` | Inline MDP: 4x4 grid, slip dynamics, full transition table `P(s', r \| s, a)`, ASCII renderers for values and policies |
| `dp.py` | The algorithms: `q_from_v`, `policy_evaluation`, `policy_improvement`, `policy_iteration`, `value_iteration` |
| `main.py` | Runs all four, prints grids/arrows/sweep counts, checks PI-vs-VI agreement |

## Architecture

```mermaid
flowchart LR
    G[gridworld.py<br/>transition model P] --> E[policy_evaluation<br/>Bellman expectation]
    G --> V[value_iteration<br/>Bellman optimality]
    E --> I[policy_improvement<br/>greedy over Q]
    I -->|loop until stable| E
    E --> PI[policy_iteration result]
    I --> PI
    V --> OUT[main.py<br/>grids, arrows, agreement check]
    PI --> OUT
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction*, ch. 4 (Dynamic
  Programming): http://incompleteideas.net/book/the-book-2nd.html
- Gymnasium's FrozenLake, a similar slip-dynamics gridworld:
  https://github.com/Farama-Foundation/Gymnasium
