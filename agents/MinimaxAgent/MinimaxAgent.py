from src.Colour import Colour
from src.AgentBase import AgentBase
from src.Move import Move
from src.Board import Board
from src.Game import logger
from src.Tile import Tile

class MinimaxAgent(AgentBase):
    """
    Simple AlphaBeta minimax agent
    Inspired by https://github.com/williamcorsel/hexai/blob/main/hexai/players/alphabetaplayer.py for heuristic
    """

    def __init__(self, colour, max_depth = 2):
        super().__init__(colour)
        self.max_depth = max_depth
        self.firstTurn = True

    def make_move(self, turn, board, opp_move):
        swapPos = None
        if self.firstTurn:
            self.firstTurn = False
            if opp_move is not None:
                swapPos = opp_move
        score, move = self.alphaBeta(board, self.max_depth, -(float("inf")), float("inf"), True, self.colour, swapPos)
        if opp_move is not None:
            if move[0] == opp_move.x and move[1] == opp_move.y:
                return Move(-1,-1)
        return Move(move[0], move[1])

    def alphaBeta(self, board: Board, depth, alpha, beta, maximizing, colour, swapPos = None):
        if depth == 0 or board.has_ended(Colour.RED) or board.has_ended(Colour.BLUE):
            return self.eval(board, colour), None
        
        moves = self.getMoves(board)

        if moves == None:
            return self.eval(board, colour), None
        
        best_move = None

        if maximizing:
            value = -(float("inf"))
            for move in moves:
                board.tiles[move[0]][move[1]] = Tile(move[0],move[1],colour)
                score, _ = self.alphaBeta(board, depth-1, alpha, beta, False, self.opposite(colour))
                if swapPos:
                    board.tiles[move[0]][move[1]] = Tile(move[0],move[1],self.opposite(colour))
                else:
                    board.tiles[move[0]][move[1]] = Tile(move[0],move[1])

                if score > value:
                    value = score
                    best_move = move
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value, best_move
        else:
            value = float("inf")
            for move in moves:
                board.tiles[move[0]][move[1]] = Tile(move[0],move[1],colour)
                score, _ = self.alphaBeta(board, depth-1, alpha, beta, False, self.opposite(colour))
                board.tiles[move[0]][move[1]] = Tile(move[0],move[1])

                if score < value:
                    value = score
                    best_move = move
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value, best_move
        
    def opposite(self, colour):
        """
        Helper to flip the colour.
        """
        if colour == Colour.RED:
            return Colour.BLUE
        else:
            return Colour.RED
        
    def getMoves(self, board: Board, swapPos = None):
        """
        Don't think there is a way to get moves so just brute forcing it.
        """
        moves = []
        if swapPos:
            moves.append((swapPos.x, swapPos.y))
        for i in range(0, board.size):
            for j in range(0, board.size):
                if board.tiles[i][j].colour == None:
                    moves.append((i,j))

        return moves

    def eval(self, board, colour):
        return self.get_dijkstra_score(board, self.opposite(colour)) - self.get_dijkstra_score(board, colour)
    
    def get_dijkstra_score(self, board: Board, colour: Colour, LOSE = 100000):
        size = board.size
        scores = [[LOSE for _ in range(size)] for _ in range(size)]
        updated = [[True for _ in range(size)] for _ in range(size)]

        alignment = (0, 1) if colour == Colour.BLUE else (1, 0)

        # Initialize starting edge
        for i in range(size):
            x, y = i*alignment[0], i*alignment[1]
            updated[x][y] = False
            tile = board.tiles[x][y]
            if tile.colour == colour:
                scores[x][y] = 0
            elif tile.colour is None:
                scores[x][y] = 1
            else:
                scores[x][y] = LOSE

        # Iteratively propagate scores
        updating = True
        while updating:
            updating = False
            for x in range(size):
                for y in range(size):
                    if not updated[x][y]:
                        updated[x][y] = True
                        for k in range(Tile.NEIGHBOUR_COUNT):
                            nx = x + Tile.I_DISPLACEMENTS[k]
                            ny = y + Tile.J_DISPLACEMENTS[k]
                            if 0 <= nx < size and 0 <= ny < size:
                                neighbor = board.tiles[nx][ny]
                                cost = 0 if neighbor.colour == colour else 1 if neighbor.colour is None else LOSE
                                if scores[nx][ny] > scores[x][y] + cost:
                                    scores[nx][ny] = scores[x][y] + cost
                                    updated[nx][ny] = False
                                    updating = True

        # Shortest path to opposite edge
        best = LOSE
        for i in range(size):
            if colour == Colour.BLUE:
                best = min(best, scores[i][size-1])
            else:
                best = min(best, scores[size-1][i])

        return best