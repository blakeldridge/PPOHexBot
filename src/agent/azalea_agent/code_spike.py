import re
import subprocess

"""
Start container in detached mode first
docker run --rm -dit -v .\data\model:/app/models --name azalea-agent azalea-agent
"""

MODEL_NAME = f"hex11-20180712-3362.policy.pth"

player_first = False
commands = ["docker", "exec", "-i", "azalea-agent", "python", "-u", "-m",
            "azalea.play_cli", f"models/{MODEL_NAME}"]
if player_first:
    commands.append(f"--first")


if __name__ == "__main__":
    # Interact with container via exec
    # NOTE: No -t
    proc = subprocess.Popen(
        commands,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    count = 3
    loop_index = 0

    if player_first:
        answer = input("Please enter some input: ")

        proc.stdin.write(f"{answer}\n")
        proc.stdin.flush()

    while loop_index < count:
        output = proc.stdout.readline()

        last_move_pattern = r"\b([a-k])(1[0-1]|[1-9])\b"
        last_moves = re.findall(last_move_pattern, output)

        assert len(
            last_moves) == 1, f"Invalid text to locate last_move: {output}"
        last_move = last_moves[0]

        print(f"last_move: {last_move}")

        answer = input("Please enter some input: ")

        proc.stdin.write(f"{answer}\n")
        proc.stdin.flush()

        loop_index += 1

    print(f"Program finished running ...")
