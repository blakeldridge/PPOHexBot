import copy
from src.Move import Move
from src.Colour import Colour
import torch


"""
1 - RED
0 - Nothing
-1 - BLUE
"""


class NormalisedBoard:

    def __init__(self, our_colour: Colour):
        # NOTE: To access (x, y), do self.__board[y][x]
        self.__board = torch.tensor(
            [[0 for j in range(11)] for i in range(11)])
        self.__last_move = None
        self.__turn = 0
        self.__our_colour = our_colour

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

    def get_best_valid_move(self, move_probabilities, colour: Colour, row_num=11, column_num=11):
        """
        If we are red, don't rotate. If we are blue, rotate. 

        :param move_probabilities: A list of softmax probabilities of the moves (including invalid moves)
            - Go in the order [0, 0], [0, 1], [0, 2], ..., [0, 10], [1, 0], [1, 1], ...
            - Note that this is from the perspective of AI
        :param row_num: Number of rows of the board
        :param column_num: Number of columns of the board
        """
        # TODO: Update
        # # Don't think sorting is an optimisation here
        # max_probability = float("-inf")
        # max_probability_index = -1

        # for move_probability_index in range(len(move_probabilities)):
        #     move_probability = move_probabilities[move_probability_index]

        #     if move_probability <= max_probability:
        #         # Not the best move
        #         continue

        #     # In the form of [column_index_from_left, row_index_from_top]
        #     # Assumed we are red
        #     x, y = move_probability_index % column_num, move_probability_index // row_num
        #     x, y = self.rotate_cell_coordinates_anticlockwise_90(
        #         x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

        #     move = Move(x, y)

        #     if not self.is_valid_move(move=move, our_colour=colour):
        #         # Not a valid move
        #         continue

        #     # Found a better valid move
        #     max_probability = move_probability
        #     max_probability_index = move_probability_index

        # move_x, move_y = max_probability_index % column_num, max_probability_index // row_num
        # return Move(move_x, move_y)
        ...

    def rotate_cell_coordinates_anticlockwise_90(self, x: int, y: int, colour: Colour, row_num=11, column_num=11) -> tuple:
        """
        For converting normalised board coordinates to coordinates in the real world. 
        If it is blue, we rotate it anticlockwise 90. 
        If it is red, don't rotate. 

        NOTE: Deprecated
        """
        if colour == Colour.RED:
            return (x, y)
        else:
            # Rotate anti-clockwise by 90 degree
            return (y, column_num - x - 1)

    def rotate_cell_coordinates_clockwise_90(self, x: int, y: int, colour: Colour, row_num=11, column_num=11) -> tuple:
        """
        For converting coordinates in the real world to normalised board coordinates
        If it is blue, we rotate it clockwise 90. 
        If it is red, don't rotate. 

        NOTE: Deprecated
        """
        if colour == Colour.RED:
            return (x, y)
        else:
            # Rotate clockwise by 90 degree
            return (row_num - y - 1, x)

    def is_valid_move(self, move: Move, row_num=11, column_num=11) -> bool:
        """
        Checks if the move can be made by the given player at the given
        position.
        NOTE: We will do the rotation if the player is blue
        """
        if not isinstance(move, Move):
            return False

        if type(move) is not type(Move(0, 0)):
            return False

        if (0 <= move.x < column_num) and (0 <= move.y < row_num):
            if self.__our_colour == Colour.BLUE:
                # Need transformation
                normalised_x, normalised_y = move.y, move.x
            else:
                # No need transformation
                normalised_x, normalised_y = move.x, move.y

            # Is the cell occupied already?
            cell = self.__board[normalised_y][normalised_x].item()

            return cell == 0
        elif move.x == -1 and move.y == -1 and self.__turn == 1:
            # self.__turn should be 1 instead of 2 as we expect is_valid_move() to be invoked before incrementing self.__turn
            # Is a swap move?
            return True
        else:
            return False

    @property
    def board(self):
        return self.__board

    @property
    def last_move(self) -> Move:
        return self.__last_move

    @property
    def turn(self) -> int:
        return self.__turn

    @property
    def our_colour(self) -> Colour:
        return self.__our_colour

    def __eq__(self, value: torch.tensor) -> bool:
        return torch.equal(self.__board, value.board)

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

        new_board.board[normalised_y][normalised_x] = value

        return new_board

    def __str__(self) -> str:
        board_string = "\n"

        for row in self.__board:
            for cell in row:
                board_string += f"[{cell}]"

            board_string += f"\n"

        return board_string
