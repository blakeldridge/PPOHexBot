from src.Move import Move
from src.Colour import Colour


class NormalisedBoard:

    def __init__(self, playerColour: Colour, opponentColour: Colour):
        self.board = [[1 for j in range(11)] for i in range(11)]
        self.lastMove = None
        self.playerColour = playerColour
        self.opponentColour = opponentColour

    def update_board_state(self, move: Move, colour: Colour) -> None:
        """
        Docstring for update_board_state

        :param move: Description
        :type move: Move
        """
        # Top to bottom is red here - also red goes first. We need to know the current colour and who's move it is.
        # Someone should probably check this again? Also maybe more validation?
        if move._x == -1 and move._y == -1:
            if colour == self.playerColour:
                self.board[self.lastMove._y][10 - self.lastMove._x] = 0
                self.board[self.lastMove._x][self.lastMove._y] = 1
            else:
                self.board[self.lastMove._x][self.lastMove._y] = 0
                self.board[self.lastMove._y][10 - self.lastMove._x] = -1
            temp = self.playerColour
            self.playerColour = self.opponentColour
            self.opponentColour = temp

        if colour == Colour.RED:
            if self.playerColour == Colour.RED:
                self.board[move._x][move.y] = 1
            else:
                self.board[move._y][10 - move._x] = -1
        else:
            if self.playerColour == Colour.BLUE:
                self.board[move._y][10 - move._x] = 1
            else:
                self.board[move._x][move._y] = -1
        self.lastMove = move

    def get_best_valid_move(self, move_probabilities, board: list[list[int]], turn: int, colour: Colour, row_num=11, column_num=11):
        """
        If we are red, don't rotate. If we are blue, rotate. 

        :param: move_probabilities: A list of softmax probabilities of the moves (including invalid moves)
            - Go in the order [0, 0], [0, 1], [0, 2], ..., [0, 10], [1, 0], [1, 1], ...
            - Note that this is from the perspective of AI
        :param: row_num: Number of rows of the board
        :param: column_num: Number of columns of the board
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

    def is_valid_move(self, move: Move, turn: int, colour: Colour, row_num=11, column_num=11) -> bool:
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
            normalised_x, normalised_y = self.rotate_cell_coordinates_clockwise_90(move.x, move.y, colour=colour, row_num=row_num, column_num=column_num)

            # Is the cell occupied already? 
            cell = self.board[normalised_x][normalised_y]

            return cell == 0
        elif move.x == -1 and move.y == -1 and turn == 2:
            # is a swap move?
            return True
        else:
            return False

    def get_board(self):
        return self.board
