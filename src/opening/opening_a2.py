from src.opening.opening_move_database import OpeningMoveDatabase


class OpeningA2(OpeningMoveDatabase):
    def __init__(self):
        super().__init__()

        self.opening_moves = [(2, 1), (3, 7), (7, 6), (7, 3)]
