"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: B24 (100487430, 100426221, 100396081)

"""


import string
 
LETTERS = string.ascii_uppercase  # up to 26 cells
HINGER_BONUS = 100
 
class State:
    """A Hinger game state. `grid[r][c]` = number of counters in that cell."""
 
    # the initialiser - 1.1
    def __init__(self, grid):
        if not grid or not grid[0]:
            raise ValueError("grid must be a non-empty 2D list")
        width = len(grid[0])
        for row in grid:
            if len(row) != width:
                raise ValueError("all rows must have the same length")
            for v in row:
                if not isinstance(v, int) or v < 0:
                    raise ValueError("cells must be non-negative integers")
        if len(grid) * width > len(LETTERS):
            raise ValueError("board too large to label with letters")
        # Copy so the caller's list is never modified through this object.
        self.grid = [list(row) for row in grid]
 
    # str method - 1.2
    def __str__(self):
        """Matrix without borders, columns right-aligned."""
        w = max(len(str(v)) for row in self.grid for v in row)
        return "\n".join(" ".join(str(v).rjust(w) for v in row)
                         for row in self.grid)
 
    def __repr__(self):
        return f"State({self.grid!r})"
 
    def __eq__(self, other):
        return isinstance(other, State) and self.grid == other.grid
 
    def __hash__(self):
        return hash(tuple(tuple(row) for row in self.grid))
 
    # utilities to support game logic - 1.7
    def rows(self):
        return len(self.grid)
 
    def cols(self):
        return len(self.grid[0])
 
    def copy(self):
        """Independent copy of this state."""
        return State(self.grid)
 
    def isActive(self, r, c):
        return self.grid[r][c] > 0
 
    def activeCells(self):
        """List of (row, col) for every active cell, in row-major order."""
        return [(r, c) for r in range(self.rows())
                for c in range(self.cols()) if self.grid[r][c] > 0]
 
    def isEmpty(self):
        """True when no counters are left (the game is over)."""
        return not self.activeCells()
 
    def totalCounters(self):
        return sum(map(sum, self.grid))
 
    def neighbours(self, r, c):
        """All on-board cells touching (r, c), including diagonals."""
        return [(y, x)
                for y in range(max(0, r - 1), min(self.rows(), r + 2))
                for x in range(max(0, c - 1), min(self.cols(), c + 2))
                if (y, x) != (r, c)]
 
    def letterToCell(self, letter):
        """Convert a move letter (any case) to (row, col), or None if invalid."""
        if not isinstance(letter, str) or len(letter) != 1 or not letter.isascii():
            return None
        idx = LETTERS.find(letter.upper())
        if idx == -1 or idx >= self.rows() * self.cols():
            return None
        return divmod(idx, self.cols())
 
    def cellToLetter(self, r, c):
        return LETTERS[r * self.cols() + c]
 
    def isLegalMove(self, letter):
        cell = self.letterToCell(letter)
        return cell is not None and self.isActive(*cell)
 
    def legalMoves(self):
        """Letters of every active cell."""
        return [self.cellToLetter(r, c) for r, c in self.activeCells()]
 
    #  method to represents moves - 1.3
    def move(self, letter):
        """
        Remove one counter from the cell named `letter`, in place.
        Returns True if the move was performed, False if it was illegal
        (unknown letter, or the cell has no counters). Illegal moves leave
        the state unchanged.
        """
        cell = self.letterToCell(letter)
        if cell is None or not self.isActive(*cell):
            return False
        r, c = cell
        self.grid[r][c] -= 1
        return True

    # generator method - 1.4
    def successors(self):
        """Generator: yield every state reachable in one move."""
        for r, c in self.activeCells():
            nxt = self.copy()
            nxt.grid[r][c] -= 1
            yield nxt
 
    # configuring the regions
    def _countRegions(self):
        """Count 8-connected groups of non-zero cells (iterative DFS)."""
        seen = set()
        regions = 0
        for r, c in self.activeCells():
            if (r, c) in seen:
                continue
            regions += 1
            seen.add((r, c))
            stack = [(r, c)]
            while stack:
                y, x = stack.pop()
                for ny, nx in self.neighbours(y, x):
                    if self.grid[ny][nx] > 0 and (ny, nx) not in seen:
                        seen.add((ny, nx))
                        stack.append((ny, nx))
        return regions

    # method to return the active regions - 1.5
    def numRegions(self):
        """Number of active regions on the board."""
        return self._countRegions()
 
    def isHinger(self, r, c):
        """True if (r, c) has exactly one counter and removing it adds regions."""
        if self.grid[r][c] != 1:
            return False
        before = self.numRegions()
        self.grid[r][c] = 0
        after = self._countRegions()
        self.grid[r][c] = 1              # always restore
        return after > before

    # method to return number of hinger cells - 1.6
    def numHingers(self):
        """Number of hinger cells in the current state."""
        return sum(1 for r, c in self.activeCells() if self.isHinger(r, c))

    # function for scoring
    def moveScore(self, letter):
        """
        Points earned by playing `letter` now: 100 if it is a hinger move,
        minus the number of active neighbours. None if the move is illegal.
        """
        cell = self.letterToCell(letter)
        if cell is None or not self.isActive(*cell):
            return None
        r, c = cell
        cost = sum(1 for y, x in self.neighbours(r, c) if self.grid[y][x] > 0)
        bonus = HINGER_BONUS if self.isHinger(r, c) else 0
        return bonus - cost
 
 
# tester function to validate implementation of task 1  - 1.8
def tester():
    # a. State s1 from Figure 1.1, then s2 and s3
    sa = State([[1, 1, 0, 0, 1],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 1]])
    print("State sa (s1):")
    print(sa)
    print("regions:", sa.numRegions(), "| hingers:", sa.numHingers())
 
    s2 = State([[1, 1, 0, 0, 1],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 0]])
    s3 = State([[1, 1, 0, 0, 1],
                [1, 1, 0, 0, 0],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 0]])
 
    # b. Additional tests ------------------------------------------------
    # Figure 1.1: regions 2 -> 2 -> 3 (the diagonal (1,1)-(2,2) joins the groups)
    assert (sa.numRegions(), s2.numRegions(), s3.numRegions()) == (2, 2, 3)
    assert sa.numHingers() == 2 and sa.isHinger(1, 1) and sa.isHinger(2, 2)
    assert s2.numHingers() == 2
    assert s3.numHingers() == 0
 
    # scoring from the brief: Y = -2 in s1, M = +97 in s2
    assert sa.moveScore("Y") == -2
    assert s2.moveScore("M") == 97
    assert sa.moveScore("B") is not None and sa.moveScore("C") is None
    assert sa.moveScore("Z") is None

    # letters ignore case
    assert sa.letterToCell("m") == sa.letterToCell("M") == (2, 2)
    assert sa.moveScore("y") == -2 and sa.isLegalMove("e") and not sa.isLegalMove("c")
    assert sa.letterToCell("z") is None and sa.letterToCell("\u0131") is None
    lc = s2.copy()
    assert lc.move("m") and lc == s3
 
    # moves s1 -> s2 -> s3, and successors
    t = sa.copy()
    assert t.move("Y") and t == s2
    assert t.move("M") and t == s3
    assert s2 in list(sa.successors()) and s3 in list(s2.successors())
    assert sa.legalMoves() == list("ABEFGMNOSTY")
    print("\ns2 and s3 (reached from s1 via moves Y then M):")
    print(s2, "\n")
    print(s3)
 
    # initialiser copies its input
    raw = [[1, 0], [0, 1]]
    s = State(raw)
    s.move("A")
    assert raw == [[1, 0], [0, 1]]
 
    # diagonals connect
    assert State([[1, 0], [0, 1]]).numRegions() == 1
    assert State([[1, 0, 0], [0, 0, 0], [0, 0, 1]]).numRegions() == 2
 
    # empty board
    empty = State([[0, 0], [0, 0]])
    assert empty.numRegions() == 0 and empty.numHingers() == 0
    assert empty.isEmpty() and list(empty.successors()) == []
 
    # legal / illegal moves
    u = State([[2, 0], [0, 1]])
    assert u.move("A") and u.grid == [[1, 0], [0, 1]]
    assert not u.move("B") and not u.move("Z")
    assert not u.move("AB") and not u.move("")
    assert u.grid == [[1, 0], [0, 1]]      # remain unchanged by illegal moves
 
    # successors: one per active cell, original untouched
    kids = list(sa.successors())
    assert len(kids) == 11 and sa.totalCounters() == 11
    assert all(k.totalCounters() == 10 for k in kids)
 
    # hingers: middle of a line splits the region; needs exactly ONE counter
    h = State([[1, 1, 1]])
    assert h.numHingers() == 1 and h.numRegions() == 1
    assert h.moveScore("B") == 98          # +100 bonus, cost 2
    h.move("B")
    assert h.numRegions() == 2
    h2 = State([[1, 2, 1]])
    assert h2.numHingers() == 0            # middle has 2 counters: not a hinger yet
    h2.move("B")
    assert h2.numHingers() == 1            # now it is
 
    # diagonal chain: only the middle cell is a hinger
    d = State([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert d.numRegions() == 1 and d.numHingers() == 1 and d.isHinger(1, 1)
 
    print("\nAll tests passed.")
 
 
if __name__ == "__main__":
    tester()
