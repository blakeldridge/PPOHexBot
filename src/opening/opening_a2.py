from src.opening.opening_move_database import OpeningMoveDatabase


class OpeningA2(OpeningMoveDatabase):
    def __init__(self):
        super().__init__()

        self.opening_moves = [1]

    def best_move(self, turn: int) -> tuple | None:
        pass
