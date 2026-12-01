"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: B24 (100487430, 100426221, 100396081)

"""


import string
 
LETTERS = string.ascii_uppercase + string.ascii_lowercase  # up to 52 cells
 
 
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
        return not self.activeCells()
 
    def letterToCell(self, letter):
        """Convert a move letter to (row, col), or None if invalid."""
        if not isinstance(letter, str) or len(letter) != 1:
            return None
        idx = LETTERS.find(letter)
        if idx == -1 or idx >= self.rows() * self.cols():
            return None
        return divmod(idx, self.cols())
 
    def cellToLetter(self, r, c):
        return LETTERS[r * self.cols() + c]
 
    def isLegalMove(self, letter):
        cell = self.letterToCell(letter)
        return cell is not None and self.isActive(*cell)
 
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
    @staticmethod
    def _countRegions(grid):
        """Count orthogonally connected groups of non-zero cells (DFS)."""
        rows, cols = len(grid), len(grid[0])
        seen = set()
        regions = 0
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] > 0 and (r, c) not in seen:
                    regions += 1
                    stack = [(r, c)]
                    seen.add((r, c))
                    while stack:
                        y, x = stack.pop()
                        for ny, nx in ((y - 1, x), (y + 1, x),
                                       (y, x - 1), (y, x + 1)):
                            if (0 <= ny < rows and 0 <= nx < cols
                                    and grid[ny][nx] > 0
                                    and (ny, nx) not in seen):
                                seen.add((ny, nx))
                                stack.append((ny, nx))
        return regions

    # method to return the active regions - 1.5
    def numRegions(self):
        """Number of active regions on the board."""
        return self._countRegions(self.grid)
 
    def isHinger(self, r, c):
        """True if wiping out the counters in (r, c) increases region count."""
        if not self.isActive(r, c):
            return False
        before = self.numRegions()
        saved = self.grid[r][c]
        self.grid[r][c] = 0
        after = self._countRegions(self.grid)
        self.grid[r][c] = saved          # always restore
        return after > before

    # method to return number of hinger cells - 1.6
    def numHingers(self):
        """Number of hinger cells in the current state."""
        return sum(1 for r, c in self.activeCells() if self.isHinger(r, c))
 
 
# tester function to validate implementation of task 1  - 1.8
def tester():
    # a. States s1, s2, s3 from Figure 1.1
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
 
    # b. Additional tests 
    # Figure 1.1: s1 -> s2 by move Y, s2 -> s3 by move M implementing test from figure 1
    assert sa.numRegions() == 3            # 2x2 block, lone (0,4), bottom-right group
    assert sa.numHingers() == 2            # (2,3) cuts off (2,2); (3,4) cuts off (4,4)
    assert sa.isHinger(2, 3) and sa.isHinger(3, 4)
    t = sa.copy()
    assert t.move("Y") and t == s2
    assert t.move("M") and t == s3
    assert s2 in list(sa.successors())     # s2 is a successor of s1
    assert s3 in list(s2.successors())
    assert s2.numRegions() == s3.numRegions() == 3
    assert s2.numHingers() == 1            # only (2,3) now
    assert s3.numHingers() == 0
    print("\ns2 and s3 (reached from s1 via moves Y then M):")
    print(s2, "\n")
    print(s3)
 
    # initialiser copies its input
    raw = [[1, 0], [0, 1]]
    s = State(raw)
    s.move("A")
    assert raw == [[1, 0], [0, 1]]
 
    # diagonals do not connect
    assert State([[1, 0], [0, 1]]).numRegions() == 2
 
    # empty board
    empty = State([[0, 0], [0, 0]])
    assert empty.numRegions() == 0 and empty.numHingers() == 0
    assert empty.isEmpty() and list(empty.successors()) == []
 
    # legal / illegal moves
    u = State([[2, 0], [0, 1]])
    assert u.move("A") and u.grid == [[1, 0], [0, 1]]
    assert not u.move("B")                 # empty cell
    assert not u.move("Z")                 # off the board
    assert not u.move("AB") and not u.move("")
    assert u.grid == [[1, 0], [0, 1]]      # unchanged by illegal moves
 
    # successors: one per active cell, original untouched, one counter fewer
    kids = list(sa.successors())
    assert len(kids) == len(sa.activeCells()) == 11
    assert sum(map(sum, sa.grid)) == 11
    assert all(sum(map(sum, k.grid)) == 10 for k in kids)
 
    # hingers: middle of a line splits the region when emptied
    h = State([[1, 1, 1]])
    assert h.numHingers() == 1 and h.numRegions() == 1
    h.move("B")
    assert h.numRegions() == 2
 
    # a 2-counter hinger is still a hinger; one move doesn't split yet
    h2 = State([[1, 2, 1]])
    assert h2.numHingers() == 1
    h2.move("B")
    assert h2.numRegions() == 1
 
    # L-shape: the corner is a hinger, the ends are not
    el = State([[1, 0], [1, 1]])
    assert el.numHingers() == 1 and el.isHinger(1, 0)
 
    print("\nAll tests passed.")
 
 
if __name__ == "__main__":
    tester()
