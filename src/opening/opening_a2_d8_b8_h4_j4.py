from src.opening.opening_move_database import OpeningMoveDatabase


class OpeningA2D8B8H4J4(OpeningMoveDatabase):
    def __init__(self, row_num=11, column_num=11):
        super().__init__(row_num=row_num, column_num=column_num)

        self.opening_moves = [(0, 1), (3, 7), (1, 7), (7, 3), (9, 3)]
