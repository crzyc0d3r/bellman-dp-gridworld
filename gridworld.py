"""A small stochastic gridworld MDP, defined inline (numpy only).

Layout (rows x cols = 4 x 4):

    .  .  .  G      G = goal, terminal, reward +10 on entry
    .  #  .  P      P = pit, terminal, reward -10 on entry
    .  .  .  .      # = wall (impassable)
    S  .  .  .      S = conventional start (any non-terminal state works)

Dynamics: the agent moves in the intended direction with probability
1 - slip; with probability slip/2 each, it veers to one of the two
perpendicular directions. Bumping into a wall or the grid edge leaves the
agent in place. Every non-terminal transition also pays a step reward,
so shorter (but not reckless) paths are preferred.

The full transition model P(s' , r | s, a) is exposed as a table, which is
exactly what the Bellman equations and dynamic programming need.
"""

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
ACTION_NAMES = ["^", "v", "<", ">"]


class GridWorld:
    def __init__(self, rows=4, cols=4, slip=0.2, step_reward=-1.0):
        self.rows = rows
        self.cols = cols
        self.slip = slip
        self.step_reward = step_reward

        self.goal = (0, cols - 1)
        self.pit = (1, cols - 1)
        self.walls = {(1, 1)}
        self.terminals = {self.goal, self.pit}
        self.terminal_reward = {self.goal: 10.0, self.pit: -10.0}

        self.n_states = rows * cols
        self.n_actions = len(ACTIONS)
        # transitions[s][a] = list of (prob, next_state, reward, done)
        self.transitions = self._build_model()

    # -- state indexing -----------------------------------------------------
    def to_index(self, cell):
        return cell[0] * self.cols + cell[1]

    def to_cell(self, index):
        return divmod(index, self.cols)

    def is_blocked(self, cell):
        r, c = cell
        return (cell in self.walls or r < 0 or r >= self.rows
                or c < 0 or c >= self.cols)

    # -- transition model ---------------------------------------------------
    def _move(self, cell, action):
        """Return the resulting cell and reward for one attempted move."""
        target = (cell[0] + action[0], cell[1] + action[1])
        if self.is_blocked(target):
            target = cell  # bump: stay in place
        reward = self.step_reward + self.terminal_reward.get(target, 0.0)
        done = target in self.terminals
        return target, reward, done

    def _build_model(self):
        model = {}
        for s in range(self.n_states):
            cell = self.to_cell(s)
            model[s] = {}
            for a, action in enumerate(ACTIONS):
                outcomes = []
                if cell in self.terminals or cell in self.walls:
                    # absorbing: stay put, no further reward
                    outcomes.append((1.0, s, 0.0, True))
                else:
                    perp = [(action[1], action[0]), (-action[1], -action[0])]
                    moves = [(1.0 - self.slip, action)]
                    moves += [(self.slip / 2.0, p) for p in perp]
                    for prob, mv in moves:
                        nxt, reward, done = self._move(cell, mv)
                        outcomes.append((prob, self.to_index(nxt), reward, done))
                model[s][a] = outcomes
        return model

    # -- pretty printing ----------------------------------------------------
    def render_values(self, V):
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                cell = (r, c)
                if cell in self.walls:
                    row.append("  #### ")
                else:
                    row.append(f"{V[self.to_index(cell)]:7.2f}")
            lines.append(" ".join(row))
        return "\n".join(lines)

    def render_policy(self, policy):
        """Render a greedy policy (array of action indices) as arrows."""
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                cell = (r, c)
                if cell in self.walls:
                    row.append("#")
                elif cell == self.goal:
                    row.append("G")
                elif cell == self.pit:
                    row.append("P")
                else:
                    row.append(ACTION_NAMES[policy[self.to_index(cell)]])
            lines.append(" ".join(row))
        return "\n".join(lines)
