import AgentBase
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
        # Convert board to tensor
        # This should get replaced later with Joe and Jacob's board class.
        self.normal_board.update_board_state(opp_move,Colour.RED if self.colour == Colour.Blue else Colour.BLUE)
        board_tensor = self.normal_board.get_board()
        # board_tensor = torch.zeros((1, board._size, board._size), device=self.bot_brain.device) # The extra one is because torch expects things in batches
        # for i in range(board._size):
        #     for j in range(board._size):
        #         if board._tiles[i][j].colour == self.colour:
        #             board_tensor[0,  i, j] = 1
        #         elif board._tiles[i][j].colour == self.opp_colour():
        #             board_tensor[0, i, j] = -1
        
        # Get move probabilities from the neural network
        self.bot_brain.eval()
        with torch.no_grad():
            move_probs = self.bot_brain(board_tensor).squeeze().cpu().numpy() # Squeeze gets rid of this stupid batch dimension.
        
        # This should also be covered by the smarter 
        # Select the move with the highest probability that is valid
        action_mask = get_numpy_action_masks(self, board)
        move_probs *= action_mask  # Mask invalid moves
        flat_index = move_probs.argmax()
        row = flat_index // board._size
        col = flat_index % board._size

        m = Move(row, col)
        self.normal_board.update_board_state(opp_move, self.colour)
        return m
    
def get_numpy_action_masks( board: Board) -> list[int]:
    """Returns a numpy array representing the valid actions on the board."""
    action_mask = np.zeros((board._size * board._size,), dtype=int)
    for i in range(board._size):
        for j in range(board._size):
            if board._tiles[i][j].colour == Colour.EMPTY:
                action_mask[i * board._size + j] = 1
    return action_mask