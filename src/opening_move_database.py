class OpeningMoveDatabase:
    def __init__(self):
        self.__rotate_board = False
        self.__is_following_opening = True
        self.__opening_moves = None

    def best_move(self) -> tuple | None:
        pass

    @property
    def rotate_board(self) -> bool:
        return self.__rotate_board

    @property
    def is_following_board(self) -> bool:
        return self.__is_following_opening

    @property
    def opening_moves(self) -> list:
        return self.__opening_moves
