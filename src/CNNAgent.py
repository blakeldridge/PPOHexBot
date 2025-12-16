from src.AgentBase import AgentBase
from src.NormalisedBoard import NormalisedBoard
from src.Colour import Colour
from src.Board import Board
from src.Move import Move
import torch
import torch.nn as nn
import numpy as np
from tensordict import TensorDict

class CNNAgent(AgentBase):
    def __init__(self, colour, bot_brain: nn.Module, device):
        super().__init__(colour)
        self.bot_brain = bot_brain
        self.normal_board = NormalisedBoard(colour)
        self.name = "Best Hex Bot"
        self.move_time = 0.000001

        self.device = device

        self.num_actions = 121
        self.all_indices = torch.tensor(range(self.num_actions))
        self.move_list = self.normal_board.cell_id_to_coordinates(self.all_indices)

        # From the perspective of a normalised board
        self.swap_move_probabilities = torch.tensor([
            # TODO: Update
            [], 
            [], 
            [], 
            [], 
            [], 
            [], 
            [], 
            [], 
            [], 
            [], 
            []
        ], dtype=torch.float)
    
        
    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """Makes a move based on the current board state."""
        
        if opp_move:
            self.normal_board.update_board_state(opp_move,Colour.RED if self.colour == Colour.BLUE else Colour.BLUE)

            # Apply swap move map if applicable
            if turn == 2:
                # Turn will be 2 in order to apply swap move
                pass

        board_tensor = self.normal_board.board #Don't need to unsqueeze it anymore, because I do that in the board getter.
        moves_validity = self.normal_board.is_valid_move_core(self.move_list)
        
        td = TensorDict({"observation": board_tensor, "mask": moves_validity.clone()}).to(self.device)
        # Get move probabilities from the neural network
        self.bot_brain.eval()
        with torch.no_grad():
            chosen_index = self.bot_brain.get_policy_operator()(td)["action"] # Squeeze gets rid of this stupid batch dimension. I'm not sure if it will be there, or nto.

            # TODO: Find out if there's a flaky bug here where it just picks an invalid move, even though the mask says that it's False, so shouldn't pick it.
            # Agent move
            chosen_index = chosen_index.reshape(1,1)
            coordinates = self.normal_board.cell_id_to_coordinates(chosen_index)
            coordinates = torch.squeeze(coordinates)
            move = Move(coordinates[0], coordinates[1])
        
        self.normal_board.update_board_state(move, self.colour)
        return move