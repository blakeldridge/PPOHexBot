import AgentBase
import NormalisedBoard
from src.Colour import Colour
from src.Board import Board
from src.Move import Move
import torch
import torch.nn as nn
import numpy as np
class CNNAgent(AgentBase):
    def __init__(self, colour, bot_brain: nn.Module, device: torch.device = torch.device("cpu")):
        super().__init__(colour)
        self.bot_brain = bot_brain.to(device)
        self.normal_board = NormalisedBoard()
        
    def make_move(self, turn: int, board: Board, opp_move: Move | None, train=False) -> Move:
        """Makes a move based on the current board state."""
        # This should get replaced later with Joe and Jacob's board class.
        self.normal_board.update_board_state(opp_move,Colour.RED if self.colour == Colour.Blue else Colour.BLUE, self.colour, turn)
        board_tensor = self.normal_board.get_board().unsqueeze(0) # TODO: Figure out if I need to unsqueeze this. I'm not sure how it does on this.
        # Get move probabilities from the neural network
        self.bot_brain.eval()
        with torch.no_grad():
            move_probs, _ = self.bot_brain(board_tensor).squeeze() # Squeeze gets rid of this stupid batch dimension.
        
        move = self.normal_board.get_best_valid_move(move_probs, board.board, turn, self.colour, board._size, board._size, train)
        self.normal_board.update_board_state(move, self.colour, turn,)
        return move