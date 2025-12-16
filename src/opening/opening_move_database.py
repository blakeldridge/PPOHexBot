class OpeningMoveDatabase:
    def __init__(self, row_num=11, column_num=11):
        self.rotate_board = False
        self.is_following_opening = True
        self.opening_moves = None

        self.row_num = row_num
        self.column_num = column_num

    def rotate_cell(self, coordinates: tuple) -> tuple:
        """
        Rotate coordinates clockwise 180
        Example: 
        (2, 1) -> (8, 9)
        (3, 7) -> (7, 3)
        (7, 6) -> (3, 4)

        :param coordinates: Coordinates in the form of (x, y)
        :return: Coordinates in the form of (x, y)
        """
        if coordinates is None:
            return None
        else:
            return ((self.column_num - 1) - coordinates[0], (self.row_num - 1) - coordinates[1])

    def best_move(self, turn: int, opponent_move: tuple) -> tuple | None:
        """
        Get the next best move according to the opening

        :param turn: Current turn (expected to be 1 before player 1 makes his first move)
        :param opponent_move: Coordinates of opponent move (None if turn == 1) in the form of (x, y)
        :return: Coordinates of the next best move (None if not applicable) in the form of (x, y)
        """
        if not opponent_move is None:
            assert turn > 1, f"Invalid turn number (expect > 1 because opponent move has been provided): {turn}"
        else:
            assert turn == 1, f"Invalid turn number (expect 1 because opponent move has not been provided): {turn}"

        if self.opening_moves is None or len(self.opening_moves) == 0:
            # Should not happen -> wrong configuration of child class
            return None

        if not self.is_following_opening:
            # Opening does not apply anymore
            return None

        if turn == 2:
            # Check if we need to rotate board
            # self.opening_moves at least has 1 element for sure
            first_move = self.opening_moves[0]

            # No need to check if follows the opening as that will be checked later
            # Only check whether after rotation, opponent move matches the 1st opening move
            if first_move == self.rotate_cell(coordinates=opponent_move):
                # Need to rotate cell
                self.rotate_board = True

        if self.rotate_board:
            # Rotate opponent move if applicable
            opponent_move = self.rotate_cell(coordinates=opponent_move)

        if turn <= len(self.opening_moves):
            # Check if opponent's move has followed the opening
            if not opponent_move is None:
                # turn > 1 for sure
                last_move = self.opening_moves[turn - 2]

                if last_move != opponent_move:
                    # Opponent did not follow opening
                    self.is_following_opening = False

                    return None

            # Can use opening move as our next best move
            next_best_move = self.opening_moves[turn - 1]

            if self.rotate_board:
                # Rotate our move if applicable
                next_best_move = self.rotate_cell(coordinates=next_best_move)

            return next_best_move
        else:
            # Opening has finished
            self.is_following_opening = False

            return None
