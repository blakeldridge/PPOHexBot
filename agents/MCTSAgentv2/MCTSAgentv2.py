# MCTSAgent.py
import copy
import math
import random
from time import perf_counter_ns

from src.AgentBase import AgentBase
from src.Board import Board
from src.Move import Move
from src.Colour import Colour


def opposite_colour(c: Colour) -> Colour:
    return Colour.BLUE if c == Colour.RED else Colour.RED


class MCTSNode:
    def __init__(
        self,
        board: Board,
        to_move: Colour,
        mcts_colour: Colour,
        parent=None,
        move: Move | None = None,
    ):
        self.board = board
        self.to_move = to_move
        self.mcts_colour = mcts_colour
        self.parent = parent
        self.move = move

        self.children: list[MCTSNode] = []
        self.untried_moves = self._legal_moves()

        self.visits = 0
        self.wins = 0
        self.name = "MCTS v2"

    def _legal_moves(self) -> list[Move]:
        moves = []
        for x in range(self.board.size):
            for y in range(self.board.size):
                if self.board.tiles[x][y].colour is None:
                    moves.append(Move(x, y))
        return moves

    def fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0

    def is_terminal(self) -> bool:
        return self.board.has_ended(opposite_colour(self.to_move))

    def expand(self):
        move = self.untried_moves.pop()
        new_board = copy.deepcopy(self.board)
        new_board.set_tile_colour(move.x, move.y, self.to_move)

        child = MCTSNode(
            new_board,
            opposite_colour(self.to_move),
            self.mcts_colour,
            parent=self,
            move=move,
        )
        self.children.append(child)
        return child

    def best_child(self, c_p: float):
        return max(
            self.children,
            key=lambda ch: (ch.wins / ch.visits)
            + c_p * math.sqrt(math.log(self.visits) / ch.visits),
        )

    def rollout(self) -> Colour | None:
        board = copy.deepcopy(self.board)
        player = self.to_move

        moves = [
            Move(x, y)
            for x in range(board.size)
            for y in range(board.size)
            if board.tiles[x][y].colour is None
        ]
        random.shuffle(moves)

        for m in moves:
            board.set_tile_colour(m.x, m.y, player)
            if board.has_ended(player):
                return player
            player = opposite_colour(player)

        return None

    def backpropagate(self, winner: Colour | None):
        self.visits += 1
        if winner == self.mcts_colour:
            self.wins += 1
        if self.parent:
            self.parent.backpropagate(winner)


class MCTSAgent(AgentBase):
    """
    Weak, curriculum-grade MCTS agent.
    Designed to take PPO agents from 'rubbish' to 'average'.
    """

    def __init__(
        self,
        colour: Colour,
        time_limit_ns: int = 500_000_000,  # 0.5 seconds
        max_rollouts: int = 1000,
        exploration: float = 1.4,
    ):
        super().__init__(colour)
        self.time_limit_ns = time_limit_ns
        self.max_rollouts = max_rollouts
        self.exploration = exploration

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        start = perf_counter_ns()

        root = MCTSNode(
            copy.deepcopy(board),
            self.colour,
            self.colour,
        )

        rollouts = 0
        while (
            perf_counter_ns() - start < self.time_limit_ns
            and rollouts < self.max_rollouts
        ):
            node = root

            # Selection
            while not node.is_terminal() and node.fully_expanded():
                node = node.best_child(self.exploration)

            # Expansion
            if not node.is_terminal() and not node.fully_expanded():
                node = node.expand()

            # Simulation
            winner = node.rollout()

            # Backpropagation
            node.backpropagate(winner)
            rollouts += 1

        # Choose the most visited child (robust choice)
        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.move
