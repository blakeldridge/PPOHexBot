from src.opening.opening_move_database import OpeningMoveDatabase


class OpeningA2F6H7H5B5D7B8(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(0, 1), (5, 5), (7, 6),
                              (7, 4), (1, 4), (3, 6), (1, 7)]
