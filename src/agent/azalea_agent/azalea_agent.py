import re
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
import subprocess


"""
Start container in detached mode first
docker run --rm -dit -v .\data\model:/app/models --name azalea-agent azalea-agent
"""


class AzaleaAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)

        # Constant
        self.MODEL_NAME = f"hex11-20180712-3362.policy.pth"
        self.RAW_MOVE_PATTERN = r"\b([a-k])(1[0-1]|[1-9])\b"

        # True means Azalea agent is the first player and the other agent is the second player
        self.__is_first_player = True
        # NOTE: No -t as we are not typing to the terminal
        self.__commands = ["docker", "exec", "-i", "azalea-agent", "python",
                           "-u", "-m", "azalea.play_cli", f"models/{self.MODEL_NAME}"]

        # For interacting with container
        self.__process = subprocess.Popen(
            self.__commands,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        # For swap move
        self.__first_move = None

    @property
    def is_first_player(self) -> bool:
        return self.__is_first_player

    @is_first_player.setter
    def is_first_player(self, is_first_player: bool) -> None:
        if is_first_player:
            self.__commands = ["docker", "exec", "-i", "azalea-agent", "python",
                               "-u", "-m", "azalea.play_cli", f"models/{self.MODEL_NAME}"]
        else:
            self.__commands = ["docker", "exec", "-i", "azalea-agent", "python",
                               "-u", "-m", "azalea.play_cli", f"models/{self.MODEL_NAME}", "--first"]

        self.__is_first_player = is_first_player

    @property
    def commands(self) -> list:
        return self.__commands

    @classmethod
    def to_int_coordinates(cls, raw_coordinates: tuple) -> tuple:
        """
        Convert coordinates from raw form to int form (form used by professor)
        Coordinates in the form of (x, y)
        Raw form example: ("e", 7)
        int form example: (4, 6)

        :param raw_coordinates: The raw form of coordinates, e.g. ("e", 7)
        :return: The int form of coordinates, e.g. (4, 6)
        """
        # Error checking
        assert len(
            raw_coordinates) == 2, f"Invalid raw coordinates format (expect in the form of (x, y)): {raw_coordinates}"
        assert isinstance(
            raw_coordinates[0], str), f"Invalid type of raw x-coordinate (expect string): {raw_coordinates[0]} has type {type(raw_coordinates[0])}"
        try:
            int(raw_coordinates[1])
        except Exception as e:
            raise Exception(
                f"Cannot convert raw y-coordinate to int (error: {e}): {raw_coordinates[1]}")

        BASE_RAW_X = ord("a")

        int_x = ord(raw_coordinates[0].lower()) - BASE_RAW_X
        int_y = int(raw_coordinates[1]) - 1

        return (int_x, int_y)

    @classmethod
    def to_raw_coordinates(cls, int_coordinates: tuple) -> tuple:
        """
        Convert coordinates from int form (form used by professor) to raw form
        Coordinates in the form of (x, y)
        int form example: (4, 6)
        Raw form example: ("e", 7)
        NOTE: Do not expect swap move (-1, -1) because Azalea agent does not support swap move

        :param int_coordinates: The int form of coordinates, e.g. (4, 6)
        :return: The raw form of coordinates, e.g. ("e", 7)
        """
        # Error checking
        assert len(
            int_coordinates) == 2, f"Invalid int coordinates format (expect in the form of (x, y)): {int_coordinates}"
        assert isinstance(
            int_coordinates[0], int), f"Invalid type of int x-coordinate (expect int): {int_coordinates[0]} has type {type(int_coordinates[0])}"
        assert int_coordinates[0] >= 0 and int_coordinates[
            0] < 11, f"Invalid int x-coordinate (expect in the range [0, 10]): {int_coordinates[0]}"
        assert int_coordinates[1] >= 0 and int_coordinates[
            1] < 11, f"Invalid int y-coordinate (expect in the range [0, 10]): {int_coordinates[1]}"
        assert isinstance(
            int_coordinates[1], int), f"Invalid type of int y-coordinate (expect int): {int_coordinates[1]} has type {type(int_coordinates[1])}"

        BASE_RAW_X = ord("a")

        raw_x = chr(BASE_RAW_X + int_coordinates[0])
        raw_y = int_coordinates[1] + 1

        return (raw_x, raw_y)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """
        NOTE: Need to handle swap move manually because Azalea does not support swap move
        """
        if not opp_move is None:
            if opp_move.x == -1 and opp_move.y == -1:
                # Is a swap move
                assert turn == 2, f"Invalid turn to apply swap move (expect 2 according to Game.py): {turn}"
                assert self.__is_first_player, f"Expect Azalea agent to be the first player originally but original value of is_first_player: {self.__is_first_player}"

                # Need to reconstruct the board state as azalea does not support swap move
                self.is_first_player = False

                # TODO: To be removed
                print(f"Update command: {self.__commands}")

                # For interacting with container
                # NOTE: Technically, the original self.__process still still be running in the docker container but I do not know how to kill it
                # For now, it is fine to leave it cause it's just 1 process
                self.__process = subprocess.Popen(
                    self.__commands,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )

                int_first_move_coordinates = (
                    self.__first_move.x, self.__first_move.y)
                raw_first_move_coordinates = AzaleaAgent.to_raw_coordinates(
                    int_coordinates=int_first_move_coordinates)

                # Need to make a move
                self.__process.stdin.write(
                    f"{raw_first_move_coordinates[0]}{raw_first_move_coordinates[1]}\n")
                self.__process.stdin.flush()
            else:
                int_move_coordinates = (opp_move.x, opp_move.y)
                raw_move_coordinates = AzaleaAgent.to_raw_coordinates(
                    int_coordinates=int_move_coordinates)

                # Need to make a move
                self.__process.stdin.write(
                    f"{raw_move_coordinates[0]}{raw_move_coordinates[1]}\n")
                self.__process.stdin.flush()

                if turn == 1:
                    self.__first_move = Move(
                        raw_move_coordinates[0], raw_move_coordinates[1])

        # Get move from azalea
        azalea_output = self.__process.stdout.readline()

        azalea_move_raw = re.findall(self.RAW_MOVE_PATTERN, azalea_output)

        assert len(
            azalea_move_raw) == 1, f"Invalid text to locate azalea_move_raw: {azalea_output}"

        azalea_move_raw_coordinates = azalea_move_raw[0]

        # TODO: To be removed
        print(f"azalea_move_raw_coordinates: {azalea_move_raw_coordinates}")

        azalea_move_int_coordinates = AzaleaAgent.to_int_coordinates(
            raw_coordinates=azalea_move_raw_coordinates)

        return Move(azalea_move_int_coordinates[0], azalea_move_int_coordinates[1])


if __name__ == "__main__":
    agent = AzaleaAgent(colour=Colour.RED)

    # Red plays first
    agent_move = agent.make_move(1, None, None)

    print(f"agent_move: {agent_move}")

    my_move = Move(0, 0)

    agent_move = agent.make_move(1, None, my_move)

    print(f"agent_move: {agent_move}")
