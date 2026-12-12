import unittest

import chess
import chess.engine

from server import analysis


class FakePool:
    """Stands in for Stockfish: answers with the evaluations it was given.

    `evals` maps a FEN to (centipawns for White, best move in UCI); `alt_cp`
    is what a search restricted to the other moves returns."""

    def __init__(self, evals=None, alt_cp=0):
        self.evals, self.alt_cp, self.calls = evals or {}, alt_cp, 0

    def analyse(self, board, nodes, root_moves=None):
        self.calls += 1
        cp, best = (self.alt_cp, None) if root_moves is not None else self.evals.get(board.fen(), (0, None))
        score = chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)
        return {"score": score, "pv": [chess.Move.from_uci(best)] if best else []}


def after(fen, uci):
    board = chess.Board(fen)
    board.push_uci(uci)
    return board.fen()


START = chess.STARTING_FEN


class LegalMoves(unittest.TestCase):
    def test_start_position(self):
        out = analysis.legal_moves(START)
        self.assertEqual(len(out["moves"]), 20)
        self.assertIsNone(out["over"])
        e4 = next(m for m in out["moves"] if m["uci"] == "e2e4")
        self.assertEqual(e4["san"], "e4")
        self.assertEqual(e4["fen"], after(START, "e2e4"))

    def test_castling_is_a_two_square_king_move(self):
        out = analysis.legal_moves("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        sans = {m["uci"]: m["san"] for m in out["moves"]}
        self.assertEqual(sans["e1g1"], "O-O")
        self.assertEqual(sans["e1c1"], "O-O-O")
        short = next(m for m in out["moves"] if m["uci"] == "e1g1")
        self.assertTrue(short["fen"].startswith("r3k2r/8/8/8/8/8/8/R4RK1 b kq"))

    def test_en_passant(self):
        out = analysis.legal_moves("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        ep = next(m for m in out["moves"] if m["uci"] == "e5d6")
        self.assertEqual(ep["san"], "exd6")
        self.assertTrue(ep["fen"].startswith("4k3/8/3P4/8/8/8/8/4K3 b"))     # the d5 pawn is gone

    def test_promotion_offers_four_pieces(self):
        out = analysis.legal_moves("8/4P3/8/8/8/8/k7/4K3 w - - 0 1")
        promos = sorted(m["uci"] for m in out["moves"] if m["uci"].startswith("e7e8"))
        self.assertEqual(promos, ["e7e8b", "e7e8n", "e7e8q", "e7e8r"])

    def test_game_over(self):
        mate = analysis.legal_moves("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        self.assertEqual((mate["moves"], mate["over"]), ([], "checkmate"))
        self.assertEqual(analysis.legal_moves("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")["over"], "stalemate")
        self.assertEqual(analysis.legal_moves("8/8/4k3/8/8/4K3/8/8 w - - 0 1")["over"], "draw")

    def test_bad_positions_are_refused(self):
        for fen in ("", "not a fen", "8/8/8/8/8/8/8/8 w - - 0 1"):
            with self.assertRaises(ValueError):
                analysis.legal_moves(fen)


class ExploreMove(unittest.TestCase):
    def explore(self, uci, cp_after, *, fen=START, cp_before=30, best="e2e4", prev_loss=0.0, alt_cp=0, reply=None):
        pool = FakePool({after(fen, uci): (cp_after, reply)}, alt_cp)
        return analysis.explore_move(fen, uci, cp_before, best, prev_loss, pool, 50_000), pool

    def test_best_move(self):
        out, pool = self.explore("e2e4", 25, reply="e7e5")
        self.assertEqual((out["cls"], out["loss"]), ("best", 0.0))
        self.assertEqual(out["eval"], {"cp": 25, "mate": None})
        self.assertEqual((out["best_uci"], out["pv"]), ("e7e5", ["e5"]))
        self.assertAlmostEqual(out["wp_white"], analysis.win_pct(25), places=1)
        self.assertEqual(pool.calls, 1)                    # one search per move

    def test_loss_is_measured_from_the_movers_side(self):
        white, _ = self.explore("g2g4", -400)              # White drops from +0.3 to -4
        self.assertEqual(white["cls"], "blunder")
        self.assertAlmostEqual(white["loss"], round(analysis.win_pct(30) - analysis.win_pct(-400), 1))
        fen = after(START, "e2e4")
        black, _ = self.explore("g7g5", 400, fen=fen, cp_before=30, best="e7e5")    # Black drops to +4 for White
        self.assertEqual(black["cls"], "blunder")
        self.assertAlmostEqual(black["loss"], round(analysis.win_pct(-30) - analysis.win_pct(-400), 1))

    def test_small_losses(self):
        self.assertEqual(self.explore("d2d4", 28)[0]["cls"], "excellent")
        self.assertEqual(self.explore("a2a3", -40)[0]["cls"], "inaccuracy")

    def test_a_better_evaluation_than_the_engine_move_loses_nothing(self):
        out, _ = self.explore("d2d4", 60)
        self.assertEqual((out["cls"], out["loss"]), ("excellent", 0.0))

    def test_miss_after_the_opponents_blunder(self):
        out, _ = self.explore("a2a3", 20, cp_before=500, prev_loss=30.0)
        self.assertEqual(out["cls"], "miss")

    def test_forced_move(self):
        fen = "k7/8/8/8/8/8/6q1/7K w - - 0 1"              # in check, and the king can only take the queen
        self.assertEqual([m.uci() for m in chess.Board(fen).legal_moves], ["h1g2"])
        out, _ = self.explore("h1g2", 0, fen=fen, cp_before=0, best="h1g2")
        self.assertEqual(out["cls"], "forced")

    def test_brilliant_needs_a_sacrifice_that_was_necessary(self):
        fen = "r5k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"     # Qd8+ gives the queen to the rook
        self.assertTrue(analysis.is_sacrifice(chess.Board(fen), chess.Move.from_uci("d1d8")))
        needed, pool = self.explore("d1d8", 300, fen=fen, cp_before=300, best="d1d8", alt_cp=0)
        self.assertEqual(needed["cls"], "brilliant")
        self.assertEqual(pool.calls, 2)                    # the extra search over the other moves
        winning_anyway, _ = self.explore("d1d8", 900, fen=fen, cp_before=900, best="d1d8", alt_cp=800)
        self.assertEqual(winning_anyway["cls"], "best")

    def test_checkmate_needs_no_engine(self):
        fen = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"
        out, pool = self.explore("d8h4", 0, fen=fen, cp_before=-9000, best="d8h4")
        self.assertEqual(out["eval"], {"cp": -analysis.MATE_CP, "mate": 0})
        self.assertEqual((out["cls"], out["best_uci"], out["pv"], pool.calls), ("best", None, [], 0))

    def test_illegal_input_is_refused(self):
        pool = FakePool()
        for fen, uci in ((START, "e2e5"), (START, "zz"), ("nonsense", "e2e4"), (START, "")):
            with self.assertRaises(ValueError):
                analysis.explore_move(fen, uci, 0, None, 0.0, pool, 50_000)
        self.assertEqual(pool.calls, 0)


if __name__ == "__main__":
    unittest.main()
