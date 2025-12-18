from src.AgentBase import AgentBase
from src.NormalisedBoard import NormalisedBoard
from src.Colour import Colour
from src.Board import Board
from src.Move import Move
from src.opening.opening_a2_d8_b8_h4_j4 import OpeningA2D8B8H4J4
from src.opening.opening_a2_d8_h7_h4 import OpeningA2D8H7H4
from src.opening.opening_a2_f6_h7_h5_b5_d7_b8 import OpeningA2F6H7H5B5D7B8
from src.opening.opening_a2_g8_d8_d5 import OpeningA2G8D8D5
from src.opening.opening_b2_d8_b8_h4_j4 import OpeningB2D8B8H4J4
from src.opening.opening_b2_d8_h7_h4 import OpeningB2D8H7H4
from src.opening.opening_b2_f6_h7_h5_b5_d7_b8 import OpeningB2F6H7H5B5D7B8
from src.opening.opening_b2_g8_d8_d5 import OpeningB2G8D8D5
from src.opening.opening_c2_d8_b8_h4_j4 import OpeningC2D8B8H4J4
from src.opening.opening_c2_d8_h7_h4 import OpeningC2D8H7H4
from src.opening.opening_c2_f6_h7_h5_b5_d7_b8 import OpeningC2F6H7H5B5D7B8
from src.opening.opening_c2_g8_d8_d5 import OpeningC2G8D8D5
from src.opening.opening_d2 import OpeningD2
import torch
import torch.nn as nn
from tensordict import TensorDict
import random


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
        self.move_list = self.normal_board.cell_id_to_coordinates(
            self.all_indices)

        # Swap move
        # From the perspective of a normalised board
        self.swap_move_probabilities = torch.tensor([
            [0.3065, 0.3145, 0.2845, 0.279, 0.2925, 0.28,
                0.3015, 0.286, 0.307, 0.3265, 0.59],
            [0.44, 0.4545, 0.4525, 0.428, 0.4095, 0.4035,
                0.4065, 0.4255, 0.4575, 0.7045, 0.603],
            [0.4385, 0.6455, 0.643, 0.598, 0.609, 0.58,
                0.567, 0.619, 0.734, 0.568, 0.4275],
            [0.565, 0.512, 0.7325, 0.6795, 0.659, 0.6995,
                0.6325, 0.7415, 0.6495, 0.705, 0.61],
            [0.5955, 0.687, 0.6225, 0.728, 0.6915, 0.687,
                0.762, 0.6025, 0.739, 0.69, 0.576],
            [0.569, 0.711, 0.7065, 0.6975, 0.7275, 0.709,
                0.7275, 0.6975, 0.7065, 0.711, 0.569],
            [0.576, 0.69, 0.739, 0.6025, 0.762, 0.687,
                0.6915, 0.728, 0.6225, 0.687, 0.5955],
            [0.61, 0.705, 0.6495, 0.7415, 0.6325, 0.6995,
                0.659, 0.6795, 0.7325, 0.512, 0.565],
            [0.4275, 0.568, 0.734, 0.619, 0.567, 0.58,
                0.609, 0.598, 0.643, 0.6455, 0.4385],
            [0.603, 0.7045, 0.4575, 0.4255, 0.4065, 0.4035,
                0.4095, 0.428, 0.4525, 0.4545, 0.44],
            [0.59, 0.3265, 0.307, 0.286, 0.3015, 0.28,
                0.2925, 0.279, 0.2845, 0.3145, 0.3065]
        ], dtype=torch.float)

        # Opening move
        # NOTE: C2 >= B2 >= A2 -> need to put C2 opening first
        self.opening_move_databases = [
            # C2
            OpeningC2D8B8H4J4(),
            OpeningC2D8H7H4(),
            OpeningC2F6H7H5B5D7B8(),
            OpeningC2G8D8D5(),
            # B2
            OpeningB2D8B8H4J4(),
            OpeningB2D8H7H4(),
            OpeningB2F6H7H5B5D7B8(),
            OpeningB2G8D8D5(),
            # A2
            OpeningA2D8B8H4J4(),
            OpeningA2D8H7H4(),
            OpeningA2F6H7H5B5D7B8(),
            OpeningA2G8D8D5(),
            # D2
            OpeningD2()
        ]

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """
        Makes a move based on the current board state.

        :param turn: Turn number -> expect to be 1 right before player 1 makes his first move
        """
        if opp_move:
            self.normal_board.update_board_state(
                opp_move, Colour.RED if self.colour == Colour.BLUE else Colour.BLUE)

            # Apply swap move map if applicable
            if turn == 2:
                # Turn will be 2 in order to apply swap move
                # We know opp_move will not be None
                swap_move_probability = self.swap_move_probabilities[opp_move.y][opp_move.x]

                n = random.random()  # Generate a float between 0 and 1

                if n <= swap_move_probability:
                    # Apply swap move
                    return Move(-1, -1)

        # Check opening move databases
        for opening_move_database in self.opening_move_databases:
            if opp_move is None:
                opponent_move_coordinates = None
            else:
                opponent_move_coordinates = (opp_move.x, opp_move.y)

            best_move_coordinates = opening_move_database.best_move(
                turn=turn, opponent_move=opponent_move_coordinates)

            if not best_move_coordinates is None:
                # Can follow an opening
                best_move = Move(
                    best_move_coordinates[0], best_move_coordinates[1])

                self.normal_board.update_board_state(best_move, self.colour)

                return best_move

        # Cannot use opening move -> use neural network

        # Don't need to unsqueeze it anymore, because I do that in the board getter.
        board_tensor = self.normal_board.board
        moves_validity = self.normal_board.is_valid_move_core(self.move_list)

        td = TensorDict({"observation": board_tensor,
                        "mask": moves_validity.clone()}).to(self.device)
        # Get move probabilities from the neural network
        self.bot_brain.eval()
        with torch.no_grad():
            # Squeeze gets rid of this stupid batch dimension. I'm not sure if it will be there, or nto.
            chosen_index = self.bot_brain.get_policy_operator()(td)["action"]

            # TODO: Find out if there's a flaky bug here where it just picks an invalid move, even though the mask says that it's False, so shouldn't pick it.
            # Agent move
            chosen_index = chosen_index.reshape(1, 1)
            coordinates = self.normal_board.cell_id_to_coordinates(
                chosen_index)
            coordinates = torch.squeeze(coordinates)
            move = Move(coordinates[0], coordinates[1])

        self.normal_board.update_board_state(move, self.colour)
        return move
