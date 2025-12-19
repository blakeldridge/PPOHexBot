# For import
# =============================
# import sys
# import os

# VENDOR_DIR = os.path.join(os.path.dirname(__file__), "vendor")
# sys.path.insert(0, VENDOR_DIR)
# =============================
# import subprocess

# # Run the pip install command
# subprocess.run("pip install pytest tensordict torch torchrl tqdm", shell=True, check=True)
# =============================
# import zipfile
# import os
# import sys

# # Path to the directory where the .whl files are stored
# wheel_dir = os.path.join(os.path.dirname(__file__), "vendor")

# # Scan for all .whl files in the directory
# wheel_files = [f for f in os.listdir(wheel_dir) if f.endswith(".whl")]

# # Extract each wheel file and add its path to sys.path
# for wheel in wheel_files:
#     wheel_path = os.path.join(wheel_dir, wheel)
#     extract_dir = os.path.join(wheel_dir, wheel.replace(".whl", ""))

#     # Extract the .whl file
#     with zipfile.ZipFile(wheel_path, "r") as zip_ref:
#         zip_ref.extractall(extract_dir)

#     # Add the extracted directory to sys.path so that Python can find the modules
#     sys.path.append(extract_dir)
# =============================
import sys
sys.path.append("/home/hex/agents/Group022")
# =============================
# CNNAgent
from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Board import Board
from src.Move import Move
import torch
import torch.nn as nn
from tensordict import TensorDict
import random
# =============================
# NormalisedBoard
import copy
# =============================
# CNNBot
from tensordict.nn import TensorDictModule, InteractionType
from torchrl.modules import ActorValueOperator, ValueOperator, ProbabilisticActor, MaskedCategorical
# =============================
"""
Classes needed: 
- OpeningMoveDatabase
- OpeningC2
- NormalisedBoard
- CNNAgent
- BotBrain
- ResidualBlock
- Common
- Policy
- Value
- CNNBot
"""

# ==============================================================================================================


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + x)
        return out


class Common(nn.Module):
    def __init__(self, layers):
        super(Common, self).__init__()

        if layers == 4:
            kernel_size = 3
        else:
            kernel_size = 5

        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1) if layers == 4 else nn.Conv2d(
                1, 64, 5, padding=2),
            nn.ReLU()
        )

        # residual layer
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(64) for _ in range(layers)]
        )

        # fully connected layer
        if layers == 4:
            self.fc = nn.Sequential(
                nn.Linear(64 * 11 * 11, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(64 * 11 * 11, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
            )

    # This gets called with other arguments at some point.
    def forward(self, x, args):
        is_super_batched = x.ndim == 5
        prev_shape = x.shape
        if is_super_batched:
            x = torch.flatten(x, start_dim=0, end_dim=1)
        # x = torch.flatten(x,start_dim=-5,end_dim=-4) # Let's see if this throws an error when there aren't that many.
        x = self.stem(x)

        x = self.res_blocks(x)
        # I'm going to assume the batch dimension is dimension 0 (but it may not be there), then it's the channel dimension, then the board height, then width
        x = torch.flatten(x, start_dim=-3)
        # Now that I've actually gotten into the training loop, I've seen that when it does sub_batches, the input size is (sub_batch_size, frames_per_batch,1(for the channels),11,11)
        # So I need to go flatten that down
        x = self.fc(x)
        # x = torch.reshape(x,(*prev_shape,128))
        if is_super_batched:
            # The -1 just fills in the rest, which should be the dimension of the last Linear layer
            x = torch.reshape(x, (prev_shape[0], prev_shape[1], -1))
        return x


class Policy(nn.Module):
    def __init__(self):
        super(Policy, self).__init__()
        self.policy = nn.Linear(128, 121)
        # self.softmax = nn.Softmax(dim=-1)
        self.logSigmoid = nn.LogSigmoid()

    def forward(self, x):
        return self.policy(x)


class Value(nn.Module):
    def __init__(self):
        super(Value, self).__init__()
        self.value = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.value(x)
        # Right now, we're assuming that losses sit between -1 and 1, so use sigmoid for it.
        return self.sigmoid(x)


class CNNBot():
    def __init__(self, layers, path=None):
        common = TensorDictModule(Common(layers), in_keys=[
                                  "observation", "mask"], out_keys=["hidden"])
        # policy_head = Actor(Policy(), in_keys=["hidden"] , out_keys=["action","action_log_prob"])
        policy_module = TensorDictModule(
            Policy(), in_keys=["hidden"], out_keys=["logits"])
        policy_head = ProbabilisticActor(policy_module,
                                         in_keys=["logits", "mask"],
                                         out_keys=["action"],
                                         return_log_prob=True,
                                         default_interaction_type=InteractionType.RANDOM,
                                         distribution_class=MaskedCategorical)
        value_head = ValueOperator(Value(), in_keys=["hidden"])
        self.model = ActorValueOperator(common, policy_head, value_head)

        if path:
            self.model.load_state_dict(torch.load(path))

    def get_model(self):
        return self.model


class OpeningMoveDatabase:
    def __init__(self, row_num=11, column_num=11):
        self.rotate_board = False
        self.is_following_opening = True
        self.opening_moves = None

        self.row_num = row_num
        self.column_num = column_num

    def rotate_cell(self, coordinates: tuple) -> tuple:
        """
        Rotate coordinates clockwise 180
        Example: 
        (2, 1) -> (8, 9)
        (3, 7) -> (7, 3)
        (7, 6) -> (3, 4)

        :param coordinates: Coordinates in the form of (x, y)
        :return: Coordinates in the form of (x, y)
        """
        if coordinates is None:
            return None
        else:
            return ((self.column_num - 1) - coordinates[0], (self.row_num - 1) - coordinates[1])

    def best_move(self, turn: int, opponent_move: tuple) -> tuple | None:
        """
        Get the next best move according to the opening

        :param turn: Current turn (expected to be 1 before player 1 makes his first move)
        :param opponent_move: Coordinates of opponent move (None if turn == 1) in the form of (x, y)
        :return: Coordinates of the next best move (None if not applicable) in the form of (x, y)
        """
        if not opponent_move is None:
            assert turn > 1, f"Invalid turn number (expect > 1 because opponent move has been provided): {turn}"
        else:
            assert turn == 1, f"Invalid turn number (expect 1 because opponent move has not been provided): {turn}"

        if self.opening_moves is None or len(self.opening_moves) == 0:
            # Should not happen -> wrong configuration of child class
            return None

        if not self.is_following_opening:
            # Opening does not apply anymore
            return None

        if turn == 2:
            # Check if we need to rotate board
            # self.opening_moves at least has 1 element for sure
            first_move = self.opening_moves[0]

            # No need to check if follows the opening as that will be checked later
            # Only check whether after rotation, opponent move matches the 1st opening move
            if first_move == self.rotate_cell(coordinates=opponent_move):
                # Need to rotate cell
                self.rotate_board = True

        if self.rotate_board:
            # Rotate opponent move if applicable
            opponent_move = self.rotate_cell(coordinates=opponent_move)

        if turn <= len(self.opening_moves):
            # Check if opponent's move has followed the opening
            if not opponent_move is None:
                # turn > 1 for sure
                last_move = self.opening_moves[turn - 2]

                if last_move != opponent_move:
                    # Opponent did not follow opening
                    self.is_following_opening = False

                    return None

            # Can use opening move as our next best move
            next_best_move = self.opening_moves[turn - 1]

            if self.rotate_board:
                # Rotate our move if applicable
                next_best_move = self.rotate_cell(coordinates=next_best_move)

            return next_best_move
        else:
            # Opening has finished
            self.is_following_opening = False

            return None


class OpeningA2D8B8H4J4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(0, 1), (3, 7), (1, 7), (7, 3), (9, 3)]


class OpeningA2D8H7H4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(0, 1), (3, 7), (7, 6), (7, 3)]


class OpeningA2F6H7H5B5D7B8(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(0, 1), (5, 5), (7, 6),
                              (7, 4), (1, 4), (3, 6), (1, 7)]


class OpeningA2G8D8D5(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(0, 1), (6, 7), (3, 7), (3, 4)]


class OpeningB2D8B8H4J4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(1, 1), (3, 7), (1, 7), (7, 3), (9, 3)]


class OpeningB2D8H7H4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(1, 1), (3, 7), (7, 6), (7, 3)]


class OpeningB2F6H7H5B5D7B8(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(1, 1), (5, 5), (7, 6),
                              (7, 4), (1, 4), (3, 6), (1, 7)]


class OpeningB2G8D8D5(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(1, 1), (6, 7), (3, 7), (3, 4)]


class OpeningC2D8B8H4J4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (3, 7), (1, 7), (7, 3), (9, 3)]


class OpeningC2D8H7H4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (3, 7), (7, 6), (7, 3)]


class OpeningC2F6H7H5B5D7B8(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (5, 5), (7, 6),
                              (7, 4), (1, 4), (3, 6), (1, 7)]


class OpeningC2G8D8D5(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (6, 7), (3, 7), (3, 4)]


class OpeningD2(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (3, 4)]


"""
1 - RED
0 - Nothing
-1 - BLUE
"""


class NormalisedBoard:

    def __init__(self, our_colour: Colour, row_num=11, column_num=11):
        # NOTE: To access (x, y), do self.__board[y][x]
        self.__board = torch.zeros((row_num, column_num), dtype=torch.float32)
        self.__last_move = None
        self.__turn = 0
        self.__our_colour = our_colour
        self.__row_num = row_num
        self.__column_num = column_num

        # For optimisation
        # It is slower to create a PyTorch tensor than setting the value of an existing PyTorch tensor
        self.__tensor_buffer = torch.tensor([[-10, -10]], dtype=torch.long)

    def update_board_state(self, move: Move, move_colour: Colour) -> None:
        """
        Update the board state by playing the given move
        Docstring for update_board_state

        :param move: The Move instance (x, y) coordinates might be transformed automatically based on the colour
        :type move: Move
        """
        # Top to bottom is red here - also red goes first. We need to know the current colour and who's move it is.
        # Someone should probably check this again? Also maybe more validation?
        # UPDATE: Red always goes first

        if move.x == -1 and move.y == -1:
            # Swap move
            # NOTE: We do not check whether the colour of this move matches the colour of the second player -> we only check the turn number
            # We expect self.__turn == 1 here because we only increment self.__turn after we expect to have 1 piece only
            assert self.__turn == 1, f"Invalid turn number to do swap move (expect 1): {self.__turn}"

            last_move_x = self.__last_move.x
            last_move_y = self.__last_move.y

            # Find the correct coordinates of the cell to be updated
            normalised_last_move_x = last_move_x
            normalised_last_move_y = last_move_y

            if self.__our_colour == Colour.BLUE:
                # Transformation is needed
                normalised_last_move_x, normalised_last_move_y = last_move_y, last_move_x

            # Remove the old piece
            self.__board[normalised_last_move_y][normalised_last_move_x] = 0

            # Determine the new cell value
            # NOTE: We have used self.__board[x][y] here because the new cell is the reflection of the last_move cell along the diagonal (from top-left to bottom-right)
            if self.__our_colour == move_colour:
                self.__board[normalised_last_move_x][normalised_last_move_y] = 1
            else:
                self.__board[normalised_last_move_x][normalised_last_move_y] = -1

            # Update self.__our_colour
            if self.__our_colour == Colour.RED:
                self.__our_colour = Colour.BLUE
            elif self.__our_colour == Colour.BLUE:
                self.__our_colour = Colour.RED
            else:
                raise Exception(f"Invalid our_colour: {self.__our_colour}")
        else:
            # Normal move
            assert self.is_valid_move(
                move=move), f"Not a valid move: ({move.x}, {move.y})"

            normalised_move_x = move.x
            normalised_move_y = move.y

            if self.__our_colour == Colour.BLUE:
                normalised_move_x = move.y
                normalised_move_y = move.x

            if move_colour == self.__our_colour:
                self.__board[normalised_move_y][normalised_move_x] = 1
            else:
                self.__board[normalised_move_y][normalised_move_x] = -1

        self.__last_move = move
        self.__turn += 1

    def get_best_valid_move(self, move_probabilities: torch.Tensor) -> Move:
        """
        If we are red, don't rotate. If we are blue, rotate.

        :param move_probabilities: A list of softmax probabilities of the moves (including invalid moves)
            - Go in the order [0, 0], [0, 1], [0, 2], ..., [0, 10], [1, 0], [1, 1], ...
            - Note that this is from the perspective of AI
        """
        # Swap move probability is placed at the end -> need + 1
        assert len(move_probabilities) == (
            self.__row_num * self.__column_num + 1), f"Invalid shape of move_probabilities (expect {self.__row_num * self.__column_num + 1}): {len(move_probabilities)}"

        probaiblities_sorted, cell_ids_sorted = torch.sort(
            move_probabilities, descending=True)

        move_coordinates_sorted = self.cell_id_to_coordinates(
            cell_ids=cell_ids_sorted)

        moves_validity = self.is_valid_move_core(
            move_coordinates=move_coordinates_sorted)

        valid_move_indices = torch.nonzero(moves_validity, as_tuple=True)[0]

        if len(valid_move_indices) == 0:
            raise ValueError("No valid moves found")

        best_valid_move_index = valid_move_indices[0]

        # Get probability of the first valid move
        best_valid_move_coordinates = move_coordinates_sorted[best_valid_move_index]

        return Move(best_valid_move_coordinates[0], best_valid_move_coordinates[1])

    def cell_id_to_coordinates(self, cell_ids: torch.Tensor) -> torch.Tensor:
        """
        Converts integer move IDs to (x, y) coordinates
        NOTE: Swap move is expected to have cell_id 121, which will be converted to the coordinates (0, 11)

        :param cell_ids: A PyTorch tensor with dtype int64 and shape [N] representing the ids of cells going in the order [0, 0], [0, 1], [0, 2], ..., [0, 10], [1, 0], [1, 1], ...
        :return: A 2D tensor in the form of [[x_1, y_1], [x_2, y_2], ...]
        """
        xs = cell_ids % self.__column_num
        ys = cell_ids // self.__row_num

        # Swap move is the last probability in move_probabilities, which is expected to have cell_id = 121, i.e. (0, 11)
        is_swap_move = (xs == 0) & (ys == 11)

        # Replace the corresponding element in the tensors
        xs = torch.where(is_swap_move, torch.tensor(-1, device=xs.device), xs)
        ys = torch.where(is_swap_move, torch.tensor(-1, device=ys.device), ys)

        return torch.stack([xs, ys], dim=1)

    def is_valid_move_core(self, move_coordinates: torch.Tensor) -> torch.Tensor:
        """
        NOTE: Will not throw an error if the move coordinates are out-of-bound -> will only return False

        :param move_coordinates: A 2D tensor in the form of [[move_1_x, move_1_y], [move_2_x, move_2_y], ...]
        :type move_coordinates: torch.Tensor
        """
        xs = move_coordinates[:, 0]
        ys = move_coordinates[:, 1]

        # NOTE: This is True if the move is a swap move despite the fact that the current turn != 1, i.e. it is an invalid swap move (is_swap_move will still be True)
        is_swap_move = (xs == -1) & (ys == -1)

        if self.__our_colour == Colour.BLUE:
            # Need transformation
            normalised_xs = ys
            normalised_ys = xs
        elif self.__our_colour == Colour.RED:
            # No need transformation
            normalised_xs = xs
            normalised_ys = ys
        else:
            raise Exception(f"Invalid our_colour: {self.__our_colour}")

        # A tensor of boolean values -> can be used to index another tensor (all values with True-index will be selected)
        is_out_of_bound = (~is_swap_move) & ((xs < 0) | (
            xs >= self.__column_num) | (ys < 0) | (ys >= self.__row_num))

        normalised_xs_clamped = torch.clamp(
            normalised_xs, 0, self.__column_num - 1)
        normalised_ys_clamped = torch.clamp(
            normalised_ys, 0, self.__row_num - 1)

        # NOTE: If the coordinates are out-of-bound or it is a swap move, we set the cell value to a non-0 value, e.g. 10, so that there will not be an index error while making sure the logic works
        cells = torch.where(is_out_of_bound | is_swap_move, torch.tensor(
            10), self.__board[normalised_ys_clamped, normalised_xs_clamped])
        is_cells_empty = cells == 0

        # NOTE: Order matter -> must check is_swap_move first so that we do not need to check it again when checking is_cells_empty
        return (is_swap_move & (self.__turn == 1)) | ((~is_out_of_bound) & is_cells_empty)

    def is_valid_move(self, move: Move) -> bool:
        """
        Checks if the move can be made by the given player at the given
        position.
        NOTE: We will do the rotation if the player is blue
        """
        if not isinstance(move, Move):
            return False

        # Update tensor buffer
        # For optimistaion
        self.__tensor_buffer[0, 0] = move.x
        self.__tensor_buffer[0, 1] = move.y

        move_validity = self.is_valid_move_core(
            move_coordinates=self.__tensor_buffer).item()

        # bool() is used here just in case move_validity is a PyTorch bool type instead of Python native type
        return bool(move_validity)

    @property
    def board(self):
        """
        Returns the board as a tensor of shape (1,11,11). The leading 1 is unsqueezed, for the sake of being an input channel, when passing into the CNN
        """
        # Need to unsqueeze it once for number of channels. There's only 1 channel though, so it looks stupid
        return self.__board.unsqueeze(0)

    @property
    def last_move(self) -> Move:
        return self.__last_move

    @property
    def our_colour(self) -> Colour:
        return self.__our_colour

    @property
    def tensor_buffer(self) -> torch.Tensor:
        return self.__tensor_buffer

    @property
    def row_num(self) -> int:
        return self.__row_num

    @row_num.setter
    def row_num(self, row_num: int) -> None:
        self.__row_num = row_num

    @property
    def column_num(self) -> int:
        return self.__column_num

    @column_num.setter
    def column_num(self, column_num: int) -> None:
        self.__column_num = column_num

    @property
    def turn(self) -> int:
        return self.__turn

    @turn.setter
    def turn(self, turn: int) -> None:
        self.__turn = turn

    def __eq__(self, value: torch.Tensor) -> bool:
        return torch.equal(self.board, value.board)

    def set_board_state(self, normalised_x: int, normalised_y: int, value: int):
        """
        For testing

        :param normalised_x: The final x-coordinate
        :param normalised_y: The final y-coordinate
        """
        assert value == - \
            1 or value == 0 or value == 1, f"Invalid cell value (expect -1, 0, -1): {value}"

        # TODO: Maybe some days later, I will have the time to understand this work but not return copy.deepcopy(self) after modifying self.__board
        new_board = copy.deepcopy(self)

        # Board has been unsqueezed so we need the 0
        new_board.board[0][normalised_y][normalised_x] = value

        return new_board

    def __str__(self) -> str:
        board_string = "\n"

        for row in self.__board:
            for cell in row:
                board_string += f"[{cell}]"

            board_string += f"\n"

        return board_string


class CNNAgent(AgentBase):
    def __init__(self, colour):
        super().__init__(colour)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        # TODO: Update me if applicable
        self.NUM_LAYERS = 16
        self.MODEL_PATH = f"agents/Group022/checkpoint_110.pth"

        self.bot_brain = CNNBot(
            self.NUM_LAYERS, self.MODEL_PATH).get_model().to(self.device)
        self.normal_board = NormalisedBoard(colour)
        self.name = "Best Hex Bot"
        self.move_time = 0.000001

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


    def candidate_moves(self, board: Board) -> list[Move]:
        """ Identify all empty tiles with neighbouring stones """
        size = board.size
        candidates = set()

        for x in range(size):
            for y in range(size):
                if board.tiles[x][y].colour is not None:
                    for dx, dy in [(-1,0),(1,0),(0,-1),(0,1),(-1,1),(1,-1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < size and 0 <= ny < size:
                            if board.tiles[nx][ny].colour is None:
                                candidates.add((nx, ny))

        return [Move(x, y) for x, y in candidates]

    def immediate_tactics(self, board, colour):
        """ Set of basic strategies to choose moves with immediate wins and blocking opponent wins or threats"""
        opponent = Colour.opposite(colour)
        legal = self.candidate_moves(board)

        best_score = 0
        best_move = None

        for m in legal:
            score = 0

            # Identifies winning moves (weighted highest)
            if self.is_win_after_move(board, m, colour):
                score = 100
            else:
                # Identifies opponent winning moves
                b_op = copy.deepcopy(board)
                b_op.set_tile_colour(m.x, m.y, opponent)
                if b_op.has_ended(opponent):
                    score = 90

                # Identifies opponent moves with multiple threats
                next_threats = sum(
                    1 for nm in self.candidate_moves(b_op)
                    if self.is_win_after_move(b_op, nm, opponent)
                )
                if next_threats >= 2:
                    score = max(score, 80)

            # Keeps the move with the largest weight
            if score > best_score:
                best_score = score
                best_move = m

        return best_move

    def is_win_after_move(self, board: Board, move: Move, colour: Colour) -> bool:
        """ Checks whether the board has ended in a win after a move """
        b = copy.deepcopy(board)
        b.set_tile_colour(move.x, move.y, colour)
        return b.has_ended(colour)

    def forced_win_in_two(self, board: Board, colour: Colour, max_opponent=3) -> Move | None:
        """ Finds any forced 2 move win combinations """
        opponent = Colour.opposite(colour)
        # only checks for moves with neighbouring tiless=
        m1_candidates = self.candidate_moves(board)

        # for each move, checks each following opponent move and whether we have a winning move afterwards
        for m1 in m1_candidates:
            b1 = copy.deepcopy(board)
            b1.set_tile_colour(m1.x, m1.y, colour)

            if b1.has_ended(colour):
                return m1

            opponent_moves = self.candidate_moves(b1)
            random.shuffle(opponent_moves)
            # Reduce number of opponent moves we look at to save computation
            opponent_moves = opponent_moves[:max_opponent]

            forced = True
            for r in opponent_moves:
                b2 = copy.deepcopy(b1)
                b2.set_tile_colour(r.x, r.y, opponent)

                # checks for winning moves
                can_win = False
                for m2 in self.candidate_moves(b2):
                    if self.is_win_after_move(b2, m2, colour):
                        can_win = True
                        break

                if not can_win:
                    forced = False
                    break

            if forced:
                return m1

        return None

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

        # Employs tactics and identifies any instantly winning moves
        move = self.immediate_tactics(board, self.colour)
        if move:
            return move

        # Checks for two move mates after 30 moves
        # Our bot doesn't usually get close to winning in two moves by move 30 - 50
        if turn >= 30:
            move = self.forced_win_in_two(board, self.colour)
            if move:
                return move
        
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
