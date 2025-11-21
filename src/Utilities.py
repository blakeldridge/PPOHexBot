import src.Colour as Colour
import src.Tile as Tile
import src.Move as Move


class Utilities:
    # This method will update our state with the latest opponent move to pass into the CNN.
    @classmethod
    def normalise_game_state(cls, opMove: Move.Move | None, colour: Colour.Colour, normalisedBoard: list[list[int]], ourLastMove: Move.Move) -> list[list[int]]:
        # If we are red, don't rotate. If we are blue, rotate.
        if colour == 0:
            if opMove != None:
                if opMove._x == -1 and opMove._y == -1:
                    normalisedBoard[ourLastMove._x
                                    ][ourLastMove._y] = -1
                else:
                    normalisedBoard[opMove._x][opMove._y] = -1
        else:
            normalisedBoard[opMove._y][opMove._x] = -1
            pass
        return normalisedBoard
