from src.Board import Board
import src.Colour as Colour
from src.Move import Move
import src.Tile as Tile

class Utilities:

    # This method will update our state with the latest opponent move to pass into the CNN.
    @classmethod
    def normalise_game_state(cls, opMove: Move.Move | None, colour: Colour.Colour, normalisedBoard: list[list[int]], ourLastMove: Move.Move) -> list[list[int]]:
        # If we are red, don't rotate. If we are blue, rotate.
        if colour == 0:
            if opMove != None:
                if opMove._x == -1 and opMove._y == -1:
                    normalisedBoard[ourLastMove._x
                                    ][ourLastMove._y] = -1
                else:
                    normalisedBoard[opMove._x][opMove._y] = -1
        else:
            normalisedBoard[opMove._y][opMove._x] = -1
            pass
        return normalisedBoard

    @classmethod
    def get_best_valid_move(cls, move_probabilities, board: Board, turn: int, colour: Colour, row_num=11, column_num=11) -> Move:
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
            x, y = Utilities.rotate_cell_coordinates(x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

            move = Move(x, y)

            if not Utilities.is_valid_move(move=move, turn=turn, board=board):
                # Not a valid move
                continue

            # Found a better valid move
            max_probability = move_probability
            max_probability_index = move_probability_index
        
        move_x, move_y = max_probability_index % column_num, max_probability_index // row_num
        return Move(move_x, move_y)


    @classmethod
    def rotate_cell_coordinates(cls, x: int, y: int, colour: Colour, row_num=11, column_num=11) -> tuple:
        """
        If it is red, don't rotate. If it is blue, rotate. 
        """
        if colour == Colour.RED:
            return (x, y)
        else:
            # Rotate anti-clockwise by 90 degree
            return (y, column_num - x - 1)


    @classmethod
    def is_valid_move(cls, move: Move, turn: int, board: Board) -> bool:
        """
        Checks if the move can be made by the given player at the given
        position.
        """
        if not isinstance(move, Move):
            return False

        if type(move) is not type(Move(0, 0)):
            return False

        if (0 <= move.x < board.size) and (0 <= move.y < board.size):
            # is in bound?
            tile = board.tiles[move.x][move.y]
            return tile.colour is None
        elif move.x == -1 and move.y == -1 and turn == 2:
            # is a swap move?
            return True
        else:
            return False
