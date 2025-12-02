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

    def __init__(self):
        # NOTE: To access (x, y), do self.__board[y][x]
        self.__board = [[0 for j in range(11)] for i in range(11)]
        self.__last_move = None
        # self.__turn = 0

    def update_board_state(self, move: Move, moveColour: Colour, ourColour: Colour, turn: int) -> None:
        """
        Update the board state by playing the given move
        Docstring for update_board_state

        :param move: The Move instance (x, y) coordinates might be transformed automatically based on the colour
        :type move: Move
        """
        # Top to bottom is red here - also red goes first. We need to know the current colour and who's move it is.
        # Someone should probably check this again? Also maybe more validation?
        # UPDATE: Red always goes first

        if turn == 2 and move.x == -1 and move.y == -1:
            # Swap move
            # NOTE: We do not check whether the colour of this move matches the colour of the second player -> we only check the turn number
            # We set 1 here because we only increment self.__turn after we expect to have 1 piece only
            # assert self.__turn == 1, f"Invalid turn number to do swap move (expect 1): {self.__turn}"

            last_move_x = self.__last_move.x
            last_move_y = self.__last_move.y

            # Remove the old RED piece
            self.__board[last_move_y][last_move_x] = 0
            self.__board[last_move_x][last_move_y] = 1 if ourColour == moveColour else -1
        else:
            # Normal move
            assert self.is_valid_move(
                move=move, colour=moveColour), f"Not a valid move: ({move.x}, {move.y})"

            normalised_move_x = move.x
            normalised_move_y = move.y
            if ourColour == Colour.BLUE:
                normalised_move_x = move.y
                normalised_move_y = move.x

            if moveColour == ourColour:
                self.__board[normalised_move_y][normalised_move_x] = 1
            else:
                self.__board[normalised_move_y][normalised_move_x] = -1

        self.__last_move = move
        self.__turn += 1

    def get_best_valid_move(self, move_probabilities, turn: int, colour: Colour, row_num=11, column_num=11):
        """
        If we are red, don't rotate. If we are blue, rotate. 

        :param move_probabilities: A list of softmax probabilities of the moves (including invalid moves)
            - Go in the order [0, 0], [0, 1], [0, 2], ..., [0, 10], [1, 0], [1, 1], ...
            - Note that this is from the perspective of AI
        :param row_num: Number of rows of the board
        :param column_num: Number of columns of the board
        """
        # Don't think sorting is an optimisation here
        max_probability = float("-inf")
        max_probability_index = -1

        for move_probability_index in range(len(move_probabilities)):
            move_probability = move_probabilities[move_probability_index]

            if move_probability <= max_probability:
                # Not the best move
                continue

            # In the form of [column_index_from_left, row_index_from_top]
            # Assumed we are red
            x, y = move_probability_index % column_num, move_probability_index // row_num
            x, y = self.rotate_cell_coordinates_anticlockwise_90(
                x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

            move = Move(x, y)

            if not self.is_valid_move(move=move, turn=turn, colour=colour):
                # Not a valid move
                continue

            # Found a better valid move
            max_probability = move_probability
            max_probability_index = move_probability_index

        move_x, move_y = max_probability_index % column_num, max_probability_index // row_num
        return Move(move_x, move_y)
    
    
    #TODO: GET YOUR HOUSE IN ORDER. Are you rotating, or are you reflecting? It's very easy to just reflect by swapping x and y, what's up with rotating one way or the other.
    def rotate_cell_coordinates_anticlockwise_90(self, x: int, y: int, colour: Colour, row_num=11, column_num=11) -> tuple:
        """
        For converting normalised board coordinates to coordinates in the real world. 
        If it is blue, we rotate it anticlockwise 90. 
        If it is red, don't rotate. 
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
        """
        if colour == Colour.RED:
            return (x, y)
        else:
            # Rotate clockwise by 90 degree
            return (row_num - y - 1, x)

    def is_valid_move(self, move: Move, colour: Colour, row_num=11, column_num=11) -> bool:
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
            normalised_x, normalised_y = self.rotate_cell_coordinates_clockwise_90(
                move.x, move.y, colour=colour, row_num=row_num, column_num=column_num)

            # Is the cell occupied already?
            cell = self.__board[normalised_y][normalised_x]

            return cell == 0
        elif move.x == -1 and move.y == -1 and self.__turn == 2:
            # is a swap move?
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

    def __eq__(self, value) -> bool:
        return self.__board == value.board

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
        board_string = ""

        for row in self.__board:
            for cell in row:
                board_string += f"[{cell}]"

            board_string += f"\n"

        return board_string
