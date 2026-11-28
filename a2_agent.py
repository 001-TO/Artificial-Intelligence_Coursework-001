"""
a2_agent.py - Task 2: the Agent class for the Hinger game

# ------------------------------------------------------------------
#   Group number : B24
#   Student ID   : 100476024
#   Partner IDs  : 100487430, 100426221, 100396081
# ------------------------------------------------------------------

"""

import math
import random
from functools import lru_cache

N = 5                      # board is N x N
CELLS = N * N
BONUS = 100                # bonus for moving on a hinger
WIN = 10_000               # added to the value of a won game (subtracted if lost)
NAME = "B24"               
DEFAULT_MODE = "alphabeta"  

# Board = flat tuple of 25 counter counts, index = row * 5 + col (0='A', 24='Y').
# NEIGH[i] = indices of the cells adjacent to cell i (horizontal/vertical/diagonal).
NEIGH = tuple(
    tuple(r2 * N + c2
          for r2 in range(max(0, r - 1), min(N, r + 2))
          for c2 in range(max(0, c - 1), min(N, c + 2))
          if (r2, c2) != (r, c))
    for r in range(N) for c in range(N))


def regions(cells):
    """Number of active regions (flood fill over adjacent active cells)."""
    seen, count = set(), 0
    for start in range(CELLS):
        if cells[start] > 0 and start not in seen:
            count += 1
            seen.add(start)
            stack = [start]
            while stack:
                for nb in NEIGH[stack.pop()]:
                    if cells[nb] > 0 and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
    return count


def remove(cells, i):
    """New board with one counter removed from cell i."""
    return cells[:i] + (cells[i] - 1,) + cells[i + 1:]


def gain(cells, i, regions_before):
    """Net points of moving on cell i: bonus - cost."""
    cost = sum(cells[nb] > 0 for nb in NEIGH[i])
    hinger = cells[i] == 1 and regions(remove(cells, i)) > regions_before
    return (BONUS if hinger else 0) - cost


@lru_cache(maxsize=30000)
def moves(cells):
    """All legal moves as (cell_index, gain). Empty tuple = game over.
    Cached because different move orders reach the same board."""
    before = regions(cells)
    return tuple((i, gain(cells, i, before)) for i in range(CELLS) if cells[i] > 0)


def terminal_value(diff):
    """Utility of a finished game; diff = our points - opponent's points."""
    return WIN + diff if diff > 0 else (-WIN + diff if diff < 0 else 0)


class _Node:
    """A node of the MCTS tree."""

    def __init__(self, cells, parent=None, agent_to_move=True, diff=0):
        self.cells, self.parent = cells, parent
        self.agent_to_move, self.diff = agent_to_move, diff
        self.untried = list(moves(cells))      # moves not yet expanded
        self.children, self.wins, self.visits = [], 0.0, 0
        self.move = None                       # cell index that led to this node


class Agent:
    """Hinger-playing agent. Variables: name (str), modes (list of str)."""

    # 2.1 initialiser
    def __init__(self, name=NAME):
        self.name = name
        self.modes = ["minimax", "alphabeta", "mcts"]
        self.depth = {"minimax": 3, "alphabeta": 5}   # plies to look ahead
        self.iterations = 1000                        # MCTS iterations per move
        self.c = 1.4                                  # UCT exploration constant
        self.nodes = 0                                # positions visited (stats)
        self.last_value = None

    # 2.2 str method
    def __str__(self):
        return "Agent '{}' (modes: {})".format(self.name, ", ".join(self.modes))

    # 2.3 next_move
    def next_move(self, state, mode=DEFAULT_MODE):
        """Return the chosen move as a letter 'A'..'Y', or None if no counters are left."""
        if mode not in self.modes:
            raise ValueError("Unknown mode '{}', choose from {}".format(mode, self.modes))
        cells = tuple(v for row in state.grid for v in row)
        if not moves(cells):
            return None
        self.nodes = 0
        if mode == "mcts":
            i = self._mcts(cells)
        else:
            i, self.last_value = self._root_search(cells, mode)
        return chr(ord("A") + i)

    # 2.4 supporting methods ------------------------------------------------
    def _root_search(self, cells, mode):
        """Score every first move with minimax/alpha-beta; return (best index, value).
        Value = (our points - opponent points) over the moves searched."""
        prune = mode == "alphabeta"
        options = sorted(moves(cells), key=lambda m: -m[1]) if prune else moves(cells)
        best_i, best_v, alpha = None, -math.inf, -math.inf
        for i, g in options:
            v = self._search(remove(cells, i), self.depth[mode] - 1, False, g,
                             alpha, math.inf, prune)
            if v > best_v:                      # strict '>' keeps the first best move
                best_i, best_v = i, v
            alpha = max(alpha, best_v)
        return best_i, best_v

    def _search(self, cells, depth, is_max, diff, alpha, beta, prune):
        """Depth-limited minimax. With prune=True it is alpha-beta.
        is_max=True : our turn (OR node, take the maximum child value)
        is_max=False: opponent's turn (AND node, take the minimum child value)
        diff        : our points - opponent points so far on this path."""
        self.nodes += 1
        options = moves(cells)
        if not options:                         # game over: all counters removed
            return terminal_value(diff)
        if depth == 0:                          # evaluation function: the mover
            best = max(g for _, g in options)   # will at least take their best move
            return diff + (best if is_max else -best)
        if prune:                               # best moves first = more pruning
            options = sorted(options, key=lambda m: -m[1])
        value = -math.inf if is_max else math.inf
        for i, g in options:
            child = remove(cells, i)
            if is_max:
                value = max(value, self._search(child, depth - 1, False, diff + g,
                                                alpha, beta, prune))
                alpha = max(alpha, value)
            else:                               # opponent's gain is our loss
                value = min(value, self._search(child, depth - 1, True, diff - g,
                                                alpha, beta, prune))
                beta = min(beta, value)
            if prune and alpha >= beta:         # opponent would never allow this
                break
        return value

    def _mcts(self, cells):
        """Monte Carlo Tree Search; returns the index of the most-visited move."""
        root = _Node(cells)
        for _ in range(self.iterations):
            node = root
            # 1. Selection: follow the child with the best UCT score
            while not node.untried and node.children:
                node = max(node.children, key=lambda ch: ch.wins / ch.visits +
                           self.c * math.sqrt(math.log(node.visits) / ch.visits))
            # 2. Expansion: add one new child
            if node.untried:
                i, g = node.untried.pop(random.randrange(len(node.untried)))
                d = node.diff + (g if node.agent_to_move else -g)
                child = _Node(remove(node.cells, i), node, not node.agent_to_move, d)
                child.move = i
                node.children.append(child)
                node = child
            # 3. Simulation: random playout to the end of the game
            result = self._playout(node)
            # 4. Back-propagation: credit each node from its mover's viewpoint
            while node.parent:
                node.visits += 1
                node.wins += result if node.parent.agent_to_move else 1 - result
                node = node.parent
            root.visits += 1
        self.nodes = root.visits
        return max(root.children, key=lambda ch: ch.visits).move

    @staticmethod
    def _playout(node):
        """Play random moves to the end; 1 = we win, 0.5 = draw, 0 = we lose."""
        cells, diff, ours = node.cells, node.diff, node.agent_to_move
        while True:
            active = [i for i in range(CELLS) if cells[i] > 0]
            if not active:
                break
            i = random.choice(active)
            g = gain(cells, i, regions(cells))
            diff += g if ours else -g
            cells, ours = remove(cells, i), not ours
        return 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)


# 2.5 tester - runs when the file is executed directly, not when imported
def _state(grid):
    """Use the group's State class if a1_state.py exists, else a stand-in."""
    try:
        from a1_state import State
        return State(grid)
    except ImportError:
        class Stand:
            def __init__(self, g):
                self.grid = g
        return Stand(grid)


def tester():
    s1 = [[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1],
          [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]]              # State s1, Figure 1.1
    s2 = [row[:] for row in s1]
    s2[4][4] = 0                                          # after Alice's move 'Y'
    flat = lambda g: tuple(v for row in g for v in row)
    agent = Agent()
    print(agent)

    # Scoring must match the worked example in the brief
    assert dict(moves(flat(s1)))[24] == -2                # 'Y': bonus 0, cost 2
    assert dict(moves(flat(s2)))[12] == 97                # 'M': hinger +100, cost 3
    assert (regions(flat(s1)), regions(flat(s2)),
            regions(remove(flat(s2), 12))) == (2, 2, 3)   # s1, s2, s3
    print("scoring matches Figure 1.1: Y=-2, M=+97, regions 2 -> 2 -> 3")

    # Every mode must return a legal move on an active cell, never 'Z'
    for name, grid in (("s1", s1), ("s2", s2)):
        for mode in agent.modes:
            m = agent.next_move(_state(grid), mode)
            assert m != "Z" and flat(grid)[ord(m) - 65] > 0
            print("{} | {:9s} -> {}  ({} nodes)".format(name, mode, m, agent.nodes))

    # Edge cases
    assert agent.next_move(_state([[0] * N for _ in range(N)])) is None
    try:
        agent.next_move(_state(s1), "bad")
        raise AssertionError("bad mode should raise ValueError")
    except ValueError:
        pass

    # Alpha-beta must give the same value as minimax, with fewer nodes
    cmp = Agent()
    cmp.depth = {"minimax": 4, "alphabeta": 4}
    _, v1 = cmp._root_search(flat(s1), "minimax")
    n1 = cmp.nodes
    cmp.nodes = 0
    _, v2 = cmp._root_search(flat(s1), "alphabeta")
    assert v1 == v2
    print("same value {}: minimax {} nodes, alpha-beta {} nodes".format(v1, n1, cmp.nodes))
    print("All tests passed.")


if __name__ == "__main__":
    tester()
