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
    def __init__(self, colour, bot_brain: nn.Module, device: torch.device = torch.device("cpu")):
        super().__init__(colour)
        self.bot_brain = bot_brain.to(device)
        self.normal_board = NormalisedBoard(colour)
        self.name = "Best Hex Bot"
        self.move_time = 0.000001
        
    def make_move(self, turn: int, board: Board, opp_move: Move | None, train=False) -> Move:
        """Makes a move based on the current board state."""
        
        
        # I'm not sure if we should update its state based on the opponent move. From how it seems to get called in the environment, we might have to get a proper board state before we do this
        if not train: # In normal play, update the board here. During training, it will be updated before this anyway.
            self.normal_board.update_board_state(opp_move,Colour.RED if self.colour == Colour.BLUE else Colour.BLUE)
        board_tensor = self.normal_board.board.unsqueeze(0) # TODO: Figure out if I need to unsqueeze this. I'm not sure how it does on this.
        td = TensorDict({"observation": board_tensor})
        # Get move probabilities from the neural network
        self.bot_brain.eval()
        with torch.no_grad():
            move_probs= self.bot_brain.get_policy_operator()(td)["action"] # Squeeze gets rid of this stupid batch dimension. I'm not sure if it will be there, or nto.
        
        move = self.normal_board.get_best_valid_move(move_probs)
        self.normal_board.update_board_state(move, self.colour)
        return move