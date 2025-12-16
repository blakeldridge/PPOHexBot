class OpeningMoveDatabase:
    def __init__(self):
        self.__rotate_board = False

    def best_move(self) -> tuple | None:
        pass

    @property
    def rotate_board(self) -> bool:
        return self.__rotate_board
