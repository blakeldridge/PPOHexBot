from src.opening.opening_move_database import OpeningMoveDatabase


class OpeningC2D8H7H4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (3, 7), (7, 6), (7, 3)]
