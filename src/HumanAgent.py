from src.AgentBase import AgentBase
from src.Board import Board
from src.Move import Move

class HumanAgent(AgentBase):
    def __init__(self, colour):
        super().__init__(colour)
        self.name = "Human"
        self.move_time = 0.000001

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """Makes a move based on the current board state."""
        x = int(input("Enter the x coord of move : "))
        y = int(input("Enter the y coord of the move : "))
        return Move(x, y)