# Bellman updates and dynamic programming in a gridworld

Compare policy evaluation, policy improvement, policy iteration and
value iteration on the same stochastic gridworld. The implementation
uses NumPy and runs on the CPU.

## What it does

Given a fully known MDP (a 4x4 gridworld with a goal, a pit, a wall, slip
probability, and a per-step cost), the demo:

1. **Iterative policy evaluation** — applies the Bellman *expectation*
   equation as an update rule to compute `V` for the uniform-random policy.
2. **Policy improvement** — acts greedily with respect to $`Q(s,a)`$ derived
   from any value estimate.
3. **Policy iteration** — alternates full evaluation and greedy improvement
   until the policy stops changing.
4. **Value iteration** — applies the Bellman *optimality* equation directly,
   then extracts the greedy policy.

The script prints value grids, policy arrows and sweep counts. It
compares the two solvers' optimal values and greedy policies for this
grid. Multiple actions can tie for the best value, so matching optimal
values alone need not imply identical policies.

For each state and action, the code weights rewards and discounted
continuation values by transition probability.

```math
Q_V(s,a)=\sum_{s',r}P(s',r\mid s,a)\bigl[r+\gamma V(s')\bigr]
```

Terminal states contribute zero continuation value. Policy evaluation
averages action values under the chosen policy. Value iteration takes
the largest action value.

The dynamics are deliberately stochastic (the agent slips sideways 20% of
the time), so the optimal policy visibly routes *around* the pit instead of
hugging it.

## Code map

| File | Responsibility |
| --- | --- |
| `gridworld.py` | Inline MDP: 4x4 grid, slip dynamics, full transition table $`P(s',r\mid s,a)`$, ASCII renderers for values and policies |
| `dp.py` | The algorithms: `q_from_v`, `policy_evaluation`, `policy_improvement`, `policy_iteration`, `value_iteration` |
| `main.py` | Runs all four, prints grids/arrows/sweep counts, checks PI-vs-VI agreement |

## Architecture

![Bellman updates and dynamic programming in a gridworld workflow from gridworld.py to main.py](docs/architecture.svg)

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
