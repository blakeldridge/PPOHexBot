from src.opening.opening_move_database import OpeningMoveDatabase


class OpeningD2(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(2, 1), (3, 4)]
