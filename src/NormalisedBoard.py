import copy
from src.Move import Move
from src.Colour import Colour
import torch

from src.Board import Board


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

    def update_board_from_board(self, board: Board):
        """Update the NormalisedBoard from a given Board object."""
        self.__board = torch.zeros_like(self.__board)
        for x in range(board.size):
            for y in range(board.size):
                tile_colour = board.tiles[x][y].colour
                if tile_colour is None:
                    val = 0
                elif tile_colour == self.__our_colour:
                    val = 1
                else:
                    val = -1
                # Apply rotation if our colour is blue
                if self.__our_colour == Colour.BLUE:
                    self.__board[x, y] = val  # or swap x/y depending on your convention
                else:
                    self.__board[y, x] = val