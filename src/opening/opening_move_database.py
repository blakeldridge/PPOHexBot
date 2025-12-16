class OpeningMoveDatabase:
    def __init__(self):
        self.rotate_board = False
        self.is_following_opening = True
        self.opening_moves = None

    def best_move(self, turn: int) -> tuple | None:
        raise Exception(f"Abstract method in OpeningMoveDatabase invoked")
