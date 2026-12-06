"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Implements the core gameplay mechanics of the Hinger game for Task 1 
and connect a1_state.py and a2_agent.py so a game of hinger can be 
played and completed

@author: B24 (100487430, 100426221, 100396081)

"""

import json
import sys
import time
 
from a1_state import State
 
TIME_LIMIT = 60.0        # extension to allow 60 seconds per move
HUMAN = "Human"
 
 
#  player wrapper
class Player:
    """One side of the game: wraps an Agent (or None = human) plus statistics."""
 
    def __init__(self, agent, name, mode=None):
        self.agent = agent
        self.name = name
        self.mode = mode          # search mode passed to Agent.next_move (None = its default)
        self.score = 0
        self.moves = 0
        self.time_used = 0.0
 
    @property
    def is_human(self):
        return self.agent is None
 
    def choose(self, state):
        """Ask the agent (or the human) for a move letter."""
        if self.is_human:
            return input("{}, your move ({}): ".format(
                self.name, " ".join(state.legalMoves()))).strip()
        if self.mode is None:
            return self.agent.next_move(state)
        return self.agent.next_move(state, self.mode)
 
    def kind(self):
        return "human" if self.is_human else "agent"
 
 
def _make_players(agentA, agentB, modeA, modeB):
    """Build the two Player objects; make names unique if they clash."""
    names = [HUMAN if a is None else getattr(a, "name", type(a).__name__)
             for a in (agentA, agentB)]
    if names[0] == names[1]:                       # e.g. two agents both called "B24"
        names = [names[0] + " (A)", names[1] + " (B)"]
    return [Player(agentA, names[0], modeA), Player(agentB, names[1], modeB)]
 
 
# ================================================================== display
def _show_state(state, players, turn):
    left = str(state).splitlines()
    right = [" ".join(state.cellToLetter(r, c) for c in range(state.cols()))
             for r in range(state.rows())]
    width = len(left[0]) + 4
    print("\n--- Move {} ---".format(turn + 1))
    print("  " + "counters".ljust(width) + "cells")
    for a, b in zip(left, right):
        print("  " + a.ljust(width) + b)
    print("  Scores: " + " | ".join("{} {}".format(p.name, p.score) for p in players))
 
 
def _print_summary(record):
    res = record["result"]
    print("\n==================== GAME OVER ====================")
    if res["winner"] is None:
        print("Draw.")
    else:
        print("Winner: {} with {} points ({}).".format(
            res["winner"], res["score"], res["reason"]))
    if res["winner"] is not None and res["reason"] != "game over":
        print("(the other player forfeited)")
    print("Moves played: {}".format(len(record["moves"])))
    for p in record["players"]:
        print("  {:<14} score {:>5} | moves {:>3} | time used {:.2f}s".format(
            p["name"], p["score"], p["moves"], p["time_used"]))
 
 
# game engine powering the core gameplay loop
def run_game(state, agentA, agentB, modeA=None, modeB=None,
             time_limit=TIME_LIMIT, verbose=True, history_file=None):
    """
    Play one complete game and return a full record (dict). play() is a thin
    wrapper that turns this record into the (score, name) / None answer.
 
    The caller's `state` is not modified; the game is played on a copy.
    """
    state = state.copy()
    players = _make_players(agentA, agentB, modeA, modeB)
    record = {
        "players": [],
        "initial_board": [row[:] for row in state.grid],
        "time_limit": time_limit,
        "moves": [],
        "result": None,
    }
 
    turn = 0
    loser, reason = None, "game over"
 
    while not state.isEmpty():
        mover = players[turn % 2]
        if verbose:
            _show_state(state, players, turn)
 
        #  ask for a move and it is timed 
        letter, failure = None, None
        start = time.perf_counter()
        try:
            letter = mover.choose(state)
        except EOFError:                       # human closed the input stream
            failure = "resigned"
        except Exception as exc:               # a crashing agent forfeits
            failure = "error in agent ({}: {})".format(type(exc).__name__, exc)
        elapsed = time.perf_counter() - start
        mover.time_used += elapsed
 
        # move timed out 
        gain = None
        if failure is None and elapsed > time_limit:
            failure = "timeout ({:.2f}s > {}s)".format(elapsed, time_limit)
        if failure is None:
            gain = state.moveScore(letter)     # None for an illegal move
            if gain is None:
                failure = "illegal move {!r}".format(letter)
        if failure is not None:
            loser, reason = mover, failure
            if verbose:
                print("{} loses: {}".format(mover.name, failure))
            break
 
        # apply the move
        letter = state.cellToLetter(*state.letterToCell(letter))
        state.move(letter)
        mover.score += gain
        mover.moves += 1
        record["moves"].append({
            "turn": turn + 1,
            "slot": "AB"[turn % 2],
            "player": mover.name,
            "move": letter,
            "gain": gain,
            "score": mover.score,
            "seconds": round(elapsed, 4),
            "board": [row[:] for row in state.grid],
        })
        if verbose:
            print("{} plays {} (gain {:+d}) in {:.2f}s".format(
                mover.name, letter, gain, elapsed))
        turn += 1
 
    # decide the result after moves are made
    if loser is not None:
        winner = players[1] if loser is players[0] else players[0]
    elif players[0].score > players[1].score:
        winner = players[0]
    elif players[1].score > players[0].score:
        winner = players[1]
    else:
        winner = None                                          # draw
 
    record["players"] = [{"slot": "AB"[i], "name": p.name, "type": p.kind(),
                          "mode": p.mode, "score": p.score, "moves": p.moves,
                          "time_used": round(p.time_used, 4)}
                         for i, p in enumerate(players)]
    record["final_board"] = [row[:] for row in state.grid]
    record["result"] = {"winner": None if winner is None else winner.name,
                        "score": None if winner is None else winner.score,
                        "reason": reason}
 
    if verbose:
        _print_summary(record)
    if history_file:
        save_history(record, history_file)
        if verbose:
            print("History saved to {}".format(history_file))
    return record
 
 
def play(state, agentA, agentB, modeA=None, modeB=None,
         time_limit=TIME_LIMIT, verbose=True, history_file=None):
    """
    Simulate a complete game of Hinger.
 
    state   : State with the starting board (left unchanged).
    agentA  : Agent that moves first, or None for a human.
    agentB  : Agent that moves second, or None for a human.
    modeA/B : optional search mode for that agent ("minimax", "alphabeta", "mcts").
 
    Returns (winner_score, winner_name) if somebody wins (including by the
    opponent's illegal move or timeout), or None for a draw.
    """
    record = run_game(state, agentA, agentB, modeA, modeB,
                      time_limit, verbose, history_file)
    res = record["result"]
    return None if res["winner"] is None else (res["score"], res["winner"])
 
 
# history / replay of played games
def save_history(record, filename):
    """Write the game record to a JSON file."""
    with open(filename, "w") as f:
        json.dump(record, f, indent=2)
 
 
def load_history(filename):
    with open(filename) as f:
        return json.load(f)
 
 
def replay(filename, delay=1.0):
    """Re-display a saved game move by move (delay = seconds between moves)."""
    rec = load_history(filename)
    names = " vs ".join(p["name"] for p in rec["players"])
    print("Replay: {}".format(names))
    print("Start:")
    print("\n".join(" ".join(map(str, row)) for row in rec["initial_board"]))
    for m in rec["moves"]:
        if delay:
            time.sleep(delay)
        print("\nMove {}: {} plays {} (gain {:+d}, score {})".format(
            m["turn"], m["player"], m["move"], m["gain"], m["score"]))
        print("\n".join(" ".join(map(str, row)) for row in m["board"]))
    res = rec["result"]
    print("\nResult: " + ("draw" if res["winner"] is None else
                          "{} wins with {} ({})".format(res["winner"], res["score"], res["reason"])))
 
 
def plot_scores(record, filename=None):
    """
    Optional matplotlib chart: score after each move (left) and thinking
    time per move (right). Saves to `filename` if given, otherwise shows it.
    Returns False if matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if isinstance(record, str):
        record = load_history(record)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for p in record["players"]:
        mv = [m for m in record["moves"] if m["slot"] == p["slot"]]
        ax1.plot([m["turn"] for m in mv], [m["score"] for m in mv],
                 marker="o", label=p["name"])
        ax2.bar([m["turn"] + (0.2 if p["slot"] == "B" else -0.2) for m in mv],
                [m["seconds"] for m in mv], width=0.4, label=p["name"])
    ax1.set(title="Score after each move", xlabel="move number", ylabel="score")
    ax2.set(title="Time per move", xlabel="move number", ylabel="seconds")
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    if filename:
        fig.savefig(filename)
        plt.close(fig)
    else:
        plt.show()
    return True
 
 
# playing the game
def human_vs_agent(mode="alphabeta", human_first=True, history_file="hinger_game.json"):
    """Play against the Agent from a2_agent on the Figure 1.1 starting board."""
    from a2_agent import Agent
    s1 = State([[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]])
    agent = Agent()
    if human_first:
        return play(s1, None, agent, modeB=mode, history_file=history_file)
    return play(s1, agent, None, modeA=mode, history_file=history_file)

# tests for 
class _Scripted:
    """Test double: plays a fixed list of moves (an Exception item is raised)."""
 
    def __init__(self, name, moves, delay=0.0):
        self.name, self.moves, self.delay = name, list(moves), delay
 
    def next_move(self, state, mode=None):
        if self.delay:
            time.sleep(self.delay)
        m = self.moves.pop(0)
        if isinstance(m, Exception):
            raise m
        return m
 
 
def tester():
    import builtins
    import contextlib
    import io
    import os
    import tempfile
    from a2_agent import Agent, moves as agent_moves
 
    s1 = State([[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]])
    line = State([[1, 1, 1]])                       # cells A B C in a row
    quiet = dict(verbose=False)
 
    # TEST 1. Full game between two real agents (shown in full)
    print("### Alice (alpha-beta) vs Bob (minimax) on s1 ###")
    alice, bob = Agent("Alice"), Agent("Bob")
    before = [row[:] for row in s1.grid]
    rec = run_game(s1, alice, bob, "alphabeta", "minimax")
    assert s1.grid == before                        # caller's state untouched
    assert rec["result"]["reason"] == "game over"
    assert len(rec["moves"]) == 11                  # one counter removed per move
    assert rec["final_board"] == [[0] * 5 for _ in range(5)]
    for p in rec["players"]:                        # scores = sum of move gains
        assert p["score"] == sum(m["gain"] for m in rec["moves"] if m["slot"] == p["slot"])
    a, b = rec["players"][0]["score"], rec["players"][1]["score"]
    expected = None if a == b else ((a, "Alice") if a > b else (b, "Bob"))
    assert play(s1, Agent("Alice"), Agent("Bob"), "alphabeta", "minimax",
                **quiet) == expected                # these two modes are deterministic
 
    # TEST 2. scoring agrees with the agent's own move table 
    for st in (s1, State([[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1],
                          [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]])):
        flat = tuple(v for row in st.grid for v in row)
        for i, g in agent_moves(flat):
            assert st.moveScore(chr(65 + i)) == g
    print("\nscoring matches the agent for every legal move")
 
    # TEDT 3. a scripted game with a known answer 
    r = play(line, _Scripted("Ann", "BC"), _Scripted("Bob", "A"), **quiet)
    assert r == (98, "Ann")                         # B is a hinger (+100 - 2)
    assert line.grid == [[1, 1, 1]]
    print("scripted win OK:", r)
    # letter case never matters, and history always stores upper case
    rec = run_game(line, _Scripted("Ann", "bC"), _Scripted("Bob", "a"), **quiet)
    assert rec["result"]["winner"] == "Ann" and rec["result"]["score"] == 98
    assert [m["move"] for m in rec["moves"]] == ["B", "A", "C"]
    print("upper/lower case treated the same")
 
    # TEST 4. draw 
    assert play(State([[1]]), _Scripted("Ann", "A"), _Scripted("Bob", ""), **quiet) is None
    assert play(State([[0, 0]]), _Scripted("Ann", ""), _Scripted("Bob", ""), **quiet) is None
    print("draws return None")
 
    # TEST 5. illegal moves lose immediately
    cases = [("empty cell", "C"), ("non-existent cell", "Z"), ("two letters", "AB"),
             ("empty string", ""), ("None", None)]
    for label, bad in cases:
        rec = run_game(s1, _Scripted("Ann", [bad]), _Scripted("Bob", "Y"), **quiet)
        assert rec["result"]["winner"] == "Bob" and "illegal" in rec["result"]["reason"], label
    # illegal move by B after A has scored: A wins with A's score
    assert play(s1, _Scripted("Ann", "Y"), _Scripted("Bob", "Z"), **quiet) == (-2, "Ann")
    # an agent that crashes also forfeits
    rec = run_game(s1, _Scripted("Ann", [RuntimeError("boom")]), _Scripted("Bob", "Y"), **quiet)
    assert rec["result"]["winner"] == "Bob" and "error" in rec["result"]["reason"]
    print("illegal moves / crashes forfeit the game")
 
    # TEST 6. time limit
    rec = run_game(s1, _Scripted("Slow", "Y", delay=0.08), _Scripted("Fast", "Y"),
                   time_limit=0.05, **quiet)
    assert rec["result"]["winner"] == "Fast" and "timeout" in rec["result"]["reason"]
    assert rec["players"][0]["time_used"] >= 0.08
    print("timeout forfeits the game")
 
    # TEST 7. human player (input() is replaced by scripted answers)
    def fake_input(answers):
        it = iter(answers)
        def _inp(prompt=""):
            try:
                return next(it)
            except StopIteration:
                raise EOFError
        return _inp
 
    real_input = builtins.input
    try:
        builtins.input = fake_input(["b", " c "])               # lower-case and spaces OK
        assert play(line, None, _Scripted("Bob", "A"), **quiet) == (98, HUMAN)
        builtins.input = fake_input(["Q"])                      # nonsense input loses
        assert play(line, None, _Scripted("Bob", "A"), **quiet) == (0, "Bob")
        builtins.input = fake_input([])                         # EOF = resignation
        assert play(line, _Scripted("Ann", "B"), None, **quiet) == (98, "Ann")
        builtins.input = fake_input(["A", "B"])                 # human vs human
        rec = run_game(line, None, None, **quiet)
        assert [p["name"] for p in rec["players"]] == ["Human (A)", "Human (B)"]
    finally:
        builtins.input = real_input
    print("human input handled")
 
    # TEST 8. two agents with the same name get unique labels
    rec = run_game(line, _Scripted("X", "BC"), _Scripted("X", "A"), **quiet)
    assert rec["result"]["winner"] == "X (A)"
 
    # TEST 9. history file, replay, plot 
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "game.json")
        play(line, _Scripted("Ann", "BC"), _Scripted("Bob", "A"),
             history_file=path, verbose=False)
        data = load_history(path)
        assert [m["move"] for m in data["moves"]] == ["B", "A", "C"]
        assert data["result"] == {"winner": "Ann", "score": 98, "reason": "game over"}
        assert data["moves"][-1]["board"] == [[0, 0, 0]]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            replay(path, delay=0)
        assert "Ann wins with 98" in out.getvalue()
        try:
            import matplotlib
            matplotlib.use("Agg")
            png = os.path.join(tmp, "game.png")
            if plot_scores(data, png):
                assert os.path.getsize(png) > 0
                print("history saved, replayed and plotted")
        except ImportError:
            print("history saved and replayed (matplotlib not installed: plot skipped)")
 
    # 10. all three agent modes complete a game without forfeiting -----------
    fast = Agent("MC")
    fast.iterations = 100
    for mA, mB in (("alphabeta", "mcts"), ("minimax", "alphabeta"), ("mcts", "minimax")):
        rec = run_game(s1, Agent("P1"), fast, mA, mB, **quiet)
        assert rec["result"]["reason"] == "game over" and len(rec["moves"]) == 11
    print("all modes play full games")
 
    print("\nAll tests passed.")
 
 
if __name__ == "__main__":
    if "--play" in sys.argv:
        human_vs_agent()
    else:
        tester()    