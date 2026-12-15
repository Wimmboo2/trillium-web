"""Built-in ECO Opening Book (A00-E99) for Trillium Chess Game Review.

All positions are generated programmatically by playing curated SAN sequences via
`python-chess` at module import time and indexing by normalized 4-field FEN
(board placement + turn + castling + ep_square) for O(1) lookup.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import chess


def _norm_fen(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:4])


# Curated classical and modern ECO opening repertoire (ordered from general to specific)
_RAW_ECO_LINES: Tuple[Tuple[str, str, str], ...] = (
    # --- Volume A: Flank & Uncommon Openings ---
    ("A00", "Uncommon Opening", "b4"),
    ("A00", "Polish Opening", "b4 e5 Bb2"),
    ("A00", "Sokolsky Opening", "b4 d5 Bb2"),
    ("A00", "Grob Opening", "g4"),
    ("A00", "Hungarian Opening", "g3"),
    ("A00", "King's Fianchetto Opening", "g3 d5 Bg2"),
    ("A00", "King's Fianchetto Opening: Symmetrical", "g3 g6 Bg2 Bg7"),
    ("A00", "Anderssen's Opening", "a3"),
    ("A00", "Saragossa Opening", "c3"),
    ("A00", "Van't Kruijs Opening", "e3"),
    ("A00", "Barnes Opening", "f3"),
    ("A00", "Dunst Opening", "Nc3"),
    ("A01", "Nimzo-Larsen Attack", "b3"),
    ("A01", "Nimzo-Larsen Attack: Classical", "b3 e5 Bb2 Nc6 e3"),
    ("A01", "Nimzo-Larsen Attack: Modern", "b3 d5 Bb2 Nf6"),
    ("A02", "Bird's Opening", "f4"),
    ("A03", "Bird's Opening: Dutch Variation", "f4 d5 Nf3 Nf6 e3 g6"),
    ("A03", "Bird's Opening: From's Gambit", "f4 e5 fxe5 d6"),
    ("A04", "Zukertort Opening", "Nf3"),
    ("A04", "Reti Opening: Lisitsin Gambit", "Nf3 f5"),
    ("A05", "Zukertort Opening: King's Indian Attack Setup", "Nf3 Nf6 g3"),
    ("A06", "Zukertort Opening: Tennison / Nimzo Setup", "Nf3 d5"),
    ("A07", "King's Indian Attack", "Nf3 d5 g3 Nf6 Bg2"),
    ("A07", "King's Indian Attack: Double Fianchetto", "Nf3 d5 g3 g6 Bg2 Bg7 O-O"),
    ("A09", "Reti Opening", "Nf3 d5 c4"),
    ("A09", "Reti Opening: Advance", "Nf3 d5 c4 d4"),
    ("A09", "Reti Opening: Accepted", "Nf3 d5 c4 dxc4"),
    ("A10", "English Opening", "c4"),
    ("A10", "English Opening: Anglo-Dutch", "c4 f5"),
    ("A13", "English Opening: Agincourt Defense", "c4 e6"),
    ("A14", "English Opening: Neo-Catalan", "c4 e6 Nf3 d5 g3 Nf6 Bg2 Be7 O-O"),
    ("A15", "English Opening: Anglo-Indian", "c4 Nf6"),
    ("A16", "English Opening: Anglo-Grunfeld", "c4 Nf6 Nc3 d5"),
    ("A20", "English Opening: Reversed Sicilian", "c4 e5"),
    ("A21", "English Opening: Reversed Sicilian", "c4 e5 Nc3"),
    ("A22", "English Opening: Bremen System", "c4 e5 Nc3 Nf6 g3"),
    ("A25", "English Opening: Closed System", "c4 e5 Nc3 Nc6 g3 g6 Bg2 Bg7"),
    ("A28", "English Opening: Four Knights", "c4 e5 Nc3 Nf6 Nf3 Nc6"),
    ("A29", "English Opening: Four Knights Kingside Fianchetto", "c4 e5 Nc3 Nf6 Nf3 Nc6 g3"),
    ("A30", "English Opening: Symmetrical", "c4 c5"),
    ("A33", "English Opening: Symmetrical Tarrasch", "c4 c5 Nf3 Nf6 d4 cxd4 Nxd4 e6 Nc3 Nc6"),
    ("A34", "English Opening: Symmetrical", "c4 c5 Nc3 Nc6"),
    ("A36", "English Opening: Ultra-Symmetrical", "c4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7"),
    ("A40", "Queen's Pawn Game", "d4"),
    ("A40", "Modern Defense with d4", "d4 g6"),
    ("A40", "Englund Gambit", "d4 e5"),
    ("A41", "Queen's Pawn Game: Old Indian / Wade", "d4 d6"),
    ("A43", "Old Benoni Defense", "d4 c5"),
    ("A44", "Old Benoni: Schmid Benoni", "d4 c5 d5 e5"),
    ("A45", "Trompowsky Attack", "d4 Nf6 Bg5"),
    ("A45", "Trompowsky Attack: 2...Ne4", "d4 Nf6 Bg5 Ne4 Bf4"),
    ("A46", "Torre Attack", "d4 Nf6 Nf3 e6 Bg5"),
    ("A47", "Queen's Indian Setup", "d4 Nf6 Nf3 b6"),
    ("A48", "London System: East Indian", "d4 Nf6 Nf3 g6 Bf4 Bg7 e3"),
    ("A50", "Indian Defense", "d4 Nf6 c4"),
    ("A51", "Budapest Gambit", "d4 Nf6 c4 e5"),
    ("A52", "Budapest Gambit: Adler Variation", "d4 Nf6 c4 e5 dxe5 Ng4 Bf4 Nc6 Nf3 Bb4+"),
    ("A53", "Old Indian Defense", "d4 Nf6 c4 d6"),
    ("A56", "Benoni Defense", "d4 Nf6 c4 c5"),
    ("A57", "Benko Gambit", "d4 Nf6 c4 c5 d5 b5"),
    ("A58", "Benko Gambit Accepted", "d4 Nf6 c4 c5 d5 b5 cxb5 a6 bxa6"),
    ("A60", "Modern Benoni", "d4 Nf6 c4 c5 d5 e6"),
    ("A65", "Modern Benoni: Classical", "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6 e4 g6"),
    ("A70", "Modern Benoni: Main Line", "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6 e4 g6 Nf3 Bg7 Be2 O-O"),
    ("A80", "Dutch Defense", "d4 f5"),
    ("A81", "Dutch Defense: Fianchetto", "d4 f5 g3 Nf6 Bg2"),
    ("A84", "Dutch Defense: Classical", "d4 f5 c4 e6"),
    ("A85", "Dutch Defense: Queen's Knight", "d4 f5 c4 Nf6 Nc3"),
    ("A87", "Dutch Defense: Leningrad", "d4 f5 c4 Nf6 g3 g6 Bg2 Bg7 Nf3 O-O"),
    ("A90", "Dutch Defense: Stonewall", "d4 f5 c4 Nf6 g3 e6 Bg2 Be7 Nf3 O-O O-O d5"),

    # --- Volume B: Semi-Open Games (1. e4 without 1...e5 or 1...e6) ---
    ("B00", "King's Pawn Opening", "e4"),
    ("B00", "Nimzowitsch Defense", "e4 Nc6"),
    ("B00", "Owen's Defense", "e4 b6"),
    ("B00", "St. George Defense", "e4 a6"),
    ("B01", "Scandinavian Defense", "e4 d5"),
    ("B01", "Scandinavian Defense: Main Line", "e4 d5 exd5 Qxd5 Nc3 Qa5"),
    ("B01", "Scandinavian Defense: Qd6 Variation", "e4 d5 exd5 Qxd5 Nc3 Qd6"),
    ("B01", "Scandinavian Defense: Modern", "e4 d5 exd5 Nf6"),
    ("B01", "Scandinavian Defense: Icelandic Gambit", "e4 d5 exd5 Nf6 c4 e6"),
    ("B02", "Alekhine's Defense", "e4 Nf6"),
    ("B03", "Alekhine's Defense: Four Pawns Attack", "e4 Nf6 e5 Nd5 d4 d6 c4 Nb6 f4"),
    ("B04", "Alekhine's Defense: Modern", "e4 Nf6 e5 Nd5 d4 d6 Nf3"),
    ("B06", "Modern Defense", "e4 g6"),
    ("B06", "Modern Defense: Standard", "e4 g6 d4 Bg7 Nc3 d6"),
    ("B07", "Pirc Defense", "e4 d6 d4 Nf6 Nc3"),
    ("B08", "Pirc Defense: Classical", "e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7 Be2 O-O"),
    ("B09", "Pirc Defense: Austrian Attack", "e4 d6 d4 Nf6 Nc3 g6 f4"),
    ("B10", "Caro-Kann Defense", "e4 c6"),
    ("B11", "Caro-Kann Defense: Two Knights", "e4 c6 Nc3 d5 Nf3"),
    ("B12", "Caro-Kann Defense: Advance", "e4 c6 d4 d5 e5"),
    ("B12", "Caro-Kann Defense: Advance Short Variation", "e4 c6 d4 d5 e5 Bf5 Nf3 e6 Be2"),
    ("B12", "Caro-Kann Defense: Advance Tal Variation", "e4 c6 d4 d5 e5 Bf5 h4"),
    ("B13", "Caro-Kann Defense: Exchange", "e4 c6 d4 d5 exd5 cxd5 Bd3 Nc6 c3"),
    ("B14", "Caro-Kann Defense: Panov Attack", "e4 c6 d4 d5 exd5 cxd5 c4 Nf6 Nc3 e6"),
    ("B15", "Caro-Kann Defense: Main Line", "e4 c6 d4 d5 Nc3"),
    ("B17", "Caro-Kann Defense: Karpov Variation", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nd7"),
    ("B18", "Caro-Kann Defense: Classical", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5"),
    ("B19", "Caro-Kann Defense: Classical Main Line", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7"),
    ("B20", "Sicilian Defense", "e4 c5"),
    ("B21", "Sicilian Defense: Smith-Morra Gambit", "e4 c5 d4 cxd4 c3"),
    ("B21", "Sicilian Defense: Grand Prix Attack", "e4 c5 Nc3 Nc6 f4"),
    ("B22", "Sicilian Defense: Alapin", "e4 c5 c3"),
    ("B22", "Sicilian Defense: Alapin 2...Nf6", "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4"),
    ("B22", "Sicilian Defense: Alapin 2...d5", "e4 c5 c3 d5 exd5 Qxd5 d4"),
    ("B23", "Sicilian Defense: Closed", "e4 c5 Nc3"),
    ("B25", "Sicilian Defense: Closed Chameleon", "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6"),
    ("B27", "Sicilian Defense: Hyperaccelerated Dragon", "e4 c5 Nf3 g6"),
    ("B30", "Sicilian Defense: Old Sicilian", "e4 c5 Nf3 Nc6"),
    ("B30", "Sicilian Defense: Rossolimo", "e4 c5 Nf3 Nc6 Bb5"),
    ("B32", "Sicilian Defense: Open", "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4"),
    ("B32", "Sicilian Defense: Kalashnikov", "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 e5"),
    ("B33", "Sicilian Defense: Sveshnikov", "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5"),
    ("B35", "Sicilian Defense: Accelerated Dragon", "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6"),
    ("B40", "Sicilian Defense: French Variation", "e4 c5 Nf3 e6"),
    ("B41", "Sicilian Defense: Kan", "e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6"),
    ("B44", "Sicilian Defense: Taimanov", "e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6"),
    ("B50", "Sicilian Defense: 2...d6", "e4 c5 Nf3 d6"),
    ("B51", "Sicilian Defense: Moscow Variation", "e4 c5 Nf3 d6 Bb5+"),
    ("B54", "Sicilian Defense: Open 2...d6", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6"),
    ("B56", "Sicilian Defense: Classical", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3"),
    ("B60", "Sicilian Defense: Richter-Rauzer", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6 Bg5"),
    ("B70", "Sicilian Defense: Dragon", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6"),
    ("B76", "Sicilian Defense: Dragon Yugoslav Attack", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6"),
    ("B80", "Sicilian Defense: Scheveningen", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 e6"),
    ("B90", "Sicilian Defense: Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),
    ("B90", "Sicilian Defense: Najdorf English Attack", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3"),
    ("B92", "Sicilian Defense: Najdorf Opocensky", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be2"),
    ("B96", "Sicilian Defense: Najdorf Bg5", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4"),
    ("B97", "Sicilian Defense: Najdorf Poisoned Pawn", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Qb6"),

    # --- Volume C: French Defense & Open Games (1. e4 e5 / 1. e4 e6) ---
    ("C00", "French Defense", "e4 e6"),
    ("C00", "French Defense: Knight Variation", "e4 e6 d4 d5"),
    ("C01", "French Defense: Exchange", "e4 e6 d4 d5 exd5 exd5"),
    ("C02", "French Defense: Advance", "e4 e6 d4 d5 e5"),
    ("C02", "French Defense: Advance Paulsen", "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6"),
    ("C03", "French Defense: Tarrasch", "e4 e6 d4 d5 Nd2"),
    ("C05", "French Defense: Tarrasch Closed", "e4 e6 d4 d5 Nd2 Nf6 e5 Nfd7"),
    ("C07", "French Defense: Tarrasch Open", "e4 e6 d4 d5 Nd2 c5 exd5 Qxd5"),
    ("C10", "French Defense: Paulsen / Rubinstein", "e4 e6 d4 d5 Nc3"),
    ("C10", "French Defense: Rubinstein", "e4 e6 d4 d5 Nc3 dxe4 Nxe4"),
    ("C11", "French Defense: Classical", "e4 e6 d4 d5 Nc3 Nf6"),
    ("C11", "French Defense: Classical Steinitz", "e4 e6 d4 d5 Nc3 Nf6 e5 Nfd7 f4 c5 Nf3 Nc6 Be3"),
    ("C14", "French Defense: Classical Burn / Main", "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7"),
    ("C15", "French Defense: Winawer", "e4 e6 d4 d5 Nc3 Bb4"),
    ("C18", "French Defense: Winawer Main Line", "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7"),
    ("C20", "King's Pawn Game", "e4 e5"),
    ("C21", "Center Game", "e4 e5 d4 exd4"),
    ("C21", "Danish Gambit", "e4 e5 d4 exd4 c3"),
    ("C23", "Bishop's Opening", "e4 e5 Bc4"),
    ("C24", "Bishop's Opening: Berlin Defense", "e4 e5 Bc4 Nf6 d3"),
    ("C25", "Vienna Game", "e4 e5 Nc3"),
    ("C26", "Vienna Game: Falkbeer", "e4 e5 Nc3 Nf6"),
    ("C29", "Vienna Gambit", "e4 e5 Nc3 Nf6 f4"),
    ("C30", "King's Gambit", "e4 e5 f4"),
    ("C31", "King's Gambit Declined: Falkbeer Countergambit", "e4 e5 f4 d5"),
    ("C33", "King's Gambit Accepted", "e4 e5 f4 exf4"),
    ("C34", "King's Gambit Accepted: King's Knight Gambit", "e4 e5 f4 exf4 Nf3"),
    ("C40", "King's Knight Opening", "e4 e5 Nf3"),
    ("C40", "Latvian Gambit", "e4 e5 Nf3 f5"),
    ("C41", "Philidor Defense", "e4 e5 Nf3 d6"),
    ("C42", "Petrov's Defense", "e4 e5 Nf3 Nf6"),
    ("C42", "Petrov's Defense: Classical", "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5"),
    ("C43", "Petrov's Defense: Modern Attack", "e4 e5 Nf3 Nf6 d4"),
    ("C44", "King's Knight Opening: 2...Nc6", "e4 e5 Nf3 Nc6"),
    ("C44", "Ponziani Opening", "e4 e5 Nf3 Nc6 c3"),
    ("C45", "Scotch Game", "e4 e5 Nf3 Nc6 d4"),
    ("C45", "Scotch Game: Classical", "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5"),
    ("C45", "Scotch Game: Mieses", "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7"),
    ("C46", "Three Knights Opening", "e4 e5 Nf3 Nc6 Nc3"),
    ("C47", "Four Knights Game", "e4 e5 Nf3 Nc6 Nc3 Nf6"),
    ("C48", "Four Knights Game: Spanish", "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5"),
    ("C50", "Italian Game", "e4 e5 Nf3 Nc6 Bc4"),
    ("C50", "Italian Game: Giuoco Pianissimo", "e4 e5 Nf3 Nc6 Bc4 Bc5 d3 Nf6 c3"),
    ("C51", "Evans Gambit", "e4 e5 Nf3 Nc6 Bc4 Bc5 b4"),
    ("C53", "Italian Game: Giuoco Piano", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3"),
    ("C54", "Italian Game: Giuoco Piano Main Line", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d4 exd4 cxd4 Bb4+"),
    ("C55", "Italian Game: Two Knights Defense", "e4 e5 Nf3 Nc6 Bc4 Nf6"),
    ("C57", "Italian Game: Two Knights Fried Liver / Ng5", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5"),
    ("C58", "Italian Game: Two Knights Polerio", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Na5"),
    ("C60", "Ruy Lopez", "e4 e5 Nf3 Nc6 Bb5"),
    ("C62", "Ruy Lopez: Old Steinitz", "e4 e5 Nf3 Nc6 Bb5 d6"),
    ("C63", "Ruy Lopez: Schliemann Defense", "e4 e5 Nf3 Nc6 Bb5 f5"),
    ("C65", "Ruy Lopez: Berlin Defense", "e4 e5 Nf3 Nc6 Bb5 Nf6"),
    ("C67", "Ruy Lopez: Berlin Endgame", "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6 dxe5 Nf5 Qxd8+ Kxd8"),
    ("C68", "Ruy Lopez: Exchange Variation", "e4 e5 Nf3 Nc6 Bb5 a6 Bxc6"),
    ("C70", "Ruy Lopez: Morphy Defense", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4"),
    ("C78", "Ruy Lopez: Morphy Defense 5.O-O", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O"),
    ("C80", "Ruy Lopez: Open Variation", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Nxe4"),
    ("C84", "Ruy Lopez: Closed", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7"),
    ("C88", "Ruy Lopez: Closed Anti-Marshall", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 O-O"),
    ("C89", "Ruy Lopez: Marshall Attack", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 O-O c3 d5"),
    ("C92", "Ruy Lopez: Closed Zaitsev / Main Line", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3"),
    ("C95", "Ruy Lopez: Closed Breyer", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8"),

    # --- Volume D: Closed & Semi-Closed Queen's Pawn Games (1. d4 d5 / Grunfeld) ---
    ("D00", "Queen's Pawn Game: Symmetric", "d4 d5"),
    ("D00", "Blackmar-Diemer Gambit", "d4 d5 e4 dxe4 Nc3 Nf6 f3"),
    ("D01", "Richter-Veresov Attack", "d4 d5 Nc3 Nf6 Bg5"),
    ("D02", "London System", "d4 d5 Nf3 Nf6 Bf4"),
    ("D02", "London System: Main Line", "d4 d5 Nf3 Nf6 Bf4 c5 e3 Nc6 c3"),
    ("D04", "Colle System", "d4 d5 Nf3 Nf6 e3 e6 Bd3"),
    ("D06", "Queen's Gambit", "d4 d5 c4"),
    ("D07", "Queen's Gambit Declined: Chigorin Defense", "d4 d5 c4 Nc6"),
    ("D08", "Queen's Gambit Declined: Albin Countergambit", "d4 d5 c4 e5"),
    ("D10", "Slav Defense", "d4 d5 c4 c6"),
    ("D11", "Slav Defense: Modern", "d4 d5 c4 c6 Nf3 Nf6"),
    ("D13", "Slav Defense: Exchange", "d4 d5 c4 c6 cxd5 cxd5 Nf3 Nf6 Nc3 Nc6"),
    ("D15", "Slav Defense: Main Line", "d4 d5 c4 c6 Nf3 Nf6 Nc3 a6"),
    ("D17", "Slav Defense: Czech Slav", "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5"),
    ("D20", "Queen's Gambit Accepted", "d4 d5 c4 dxc4"),
    ("D24", "Queen's Gambit Accepted: Classical", "d4 d5 c4 dxc4 Nf3 Nf6 Nc3"),
    ("D27", "Queen's Gambit Accepted: Main Line", "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6 Bxc4 c5 O-O a6"),
    ("D30", "Queen's Gambit Declined", "d4 d5 c4 e6"),
    ("D31", "Queen's Gambit Declined: Semi-Tarrasch / 3.Nc3", "d4 d5 c4 e6 Nc3"),
    ("D32", "Tarrasch Defense", "d4 d5 c4 e6 Nc3 c5"),
    ("D35", "Queen's Gambit Declined: Exchange Variation", "d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5"),
    ("D37", "Queen's Gambit Declined: Classical", "d4 d5 c4 e6 Nc3 Nf6 Nf3"),
    ("D38", "Queen's Gambit Declined: Ragozin Defense", "d4 d5 c4 e6 Nc3 Nf6 Nf3 Bb4"),
    ("D43", "Semi-Slav Defense", "d4 d5 c4 e6 Nf3 Nf6 Nc3 c6"),
    ("D45", "Semi-Slav Defense: Meran / Anti-Meran", "d4 d5 c4 e6 Nf3 Nf6 Nc3 c6 e3 Nbd7"),
    ("D47", "Semi-Slav Defense: Meran Variation", "d4 d5 c4 e6 Nf3 Nf6 Nc3 c6 e3 Nbd7 Bd3 dxc4 Bxc4 b5"),
    ("D52", "Queen's Gambit Declined: Cambridge Springs", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Nbd7 e3 c6 Nf3 Qa5"),
    ("D53", "Queen's Gambit Declined: Orthodox", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7"),
    ("D58", "Queen's Gambit Declined: Tartakower", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 h6 Bh4 b6"),
    ("D63", "Queen's Gambit Declined: Orthodox Classical", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Rc1"),
    ("D70", "Neo-Grunfeld Defense", "d4 Nf6 c4 g6 g3 d5"),
    ("D80", "Grunfeld Defense", "d4 Nf6 c4 g6 Nc3 d5"),
    ("D85", "Grunfeld Defense: Exchange Variation", "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7"),
    ("D94", "Grunfeld Defense: Closed", "d4 Nf6 c4 g6 Nc3 d5 Nf3 Bg7 e3 O-O"),

    # --- Volume E: Indian Defenses (1. d4 Nf6 2. c4 e6/g6) ---
    ("E00", "Catalan Opening Setup", "d4 Nf6 c4 e6 g3"),
    ("E01", "Catalan Opening: Closed", "d4 Nf6 c4 e6 g3 d5 Bg2"),
    ("E04", "Catalan Opening: Open", "d4 Nf6 c4 e6 g3 d5 Bg2 dxc4 Nf3"),
    ("E06", "Catalan Opening: Closed Classical", "d4 Nf6 c4 e6 g3 d5 Bg2 Be7 Nf3 O-O O-O"),
    ("E10", "Blumenfeld Countergambit", "d4 Nf6 c4 e6 Nf3 c5 d5 b5"),
    ("E11", "Bogo-Indian Defense", "d4 Nf6 c4 e6 Nf3 Bb4+"),
    ("E12", "Queen's Indian Defense", "d4 Nf6 c4 e6 Nf3 b6"),
    ("E15", "Queen's Indian Defense: Fianchetto", "d4 Nf6 c4 e6 Nf3 b6 g3 Ba6"),
    ("E17", "Queen's Indian Defense: Classical", "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7 Bg2 Be7"),
    ("E20", "Nimzo-Indian Defense", "d4 Nf6 c4 e6 Nc3 Bb4"),
    ("E21", "Nimzo-Indian Defense: Three Knights", "d4 Nf6 c4 e6 Nc3 Bb4 Nf3"),
    ("E24", "Nimzo-Indian Defense: Samisch", "d4 Nf6 c4 e6 Nc3 Bb4 a3 Bxc3+ bxc3"),
    ("E32", "Nimzo-Indian Defense: Classical", "d4 Nf6 c4 e6 Nc3 Bb4 Qc2"),
    ("E41", "Nimzo-Indian Defense: Hubner Variation", "d4 Nf6 c4 e6 Nc3 Bb4 e3 c5 Bd3 Nc6 Nf3 Bxc3+ bxc3 d6"),
    ("E46", "Nimzo-Indian Defense: Reshevsky", "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Ne2"),
    ("E54", "Nimzo-Indian Defense: Rubinstein Gligoric", "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Nf3 d5 Bd3 c5 O-O dxc4 Bxc4"),
    ("E60", "King's Indian Defense", "d4 Nf6 c4 g6"),
    ("E61", "King's Indian Defense: Smyslov / Standard", "d4 Nf6 c4 g6 Nc3 Bg7"),
    ("E62", "King's Indian Defense: Fianchetto", "d4 Nf6 c4 g6 Nc3 Bg7 Nf3 d6 g3 O-O Bg2"),
    ("E70", "King's Indian Defense: Normal", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6"),
    ("E73", "King's Indian Defense: Averbakh", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Be2 O-O Bg5"),
    ("E76", "King's Indian Defense: Four Pawns Attack", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 f4"),
    ("E80", "King's Indian Defense: Samisch", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 f3"),
    ("E90", "King's Indian Defense: Classical", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O"),
    ("E92", "King's Indian Defense: Classical Petrosian", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 d5"),
    ("E94", "King's Indian Defense: Classical Orthodox", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O"),
    ("E97", "King's Indian Defense: Mar del Plata", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6"),
)


def _build_book() -> Dict[str, Dict[str, object]]:
    book: Dict[str, Dict[str, object]] = {}
    parsed_lines: List[Tuple[str, str, int, List[str]]] = []

    for eco, name, san_seq in _RAW_ECO_LINES:
        b = chess.Board()
        tokens = san_seq.split()
        fens_along: List[str] = []
        for tok in tokens:
            b.push_san(tok)
            fens_along.append(_norm_fen(b))
        end_key = fens_along[-1]
        ply = len(tokens)
        existing = book.get(end_key)
        if existing is None or ply >= int(existing["ply"]):  # type: ignore[arg-type]
            book[end_key] = {"eco": eco, "name": name, "ply": ply}
        parsed_lines.append((eco, name, ply, fens_along))

    # Fill any intermediate positions not explicitly named by a shorter endpoint
    for eco, name, _end_ply, fens_along in sorted(parsed_lines, key=lambda x: x[2]):
        for idx, fen_key in enumerate(fens_along):
            if fen_key not in book:
                book[fen_key] = {"eco": eco, "name": name, "ply": idx + 1}

    return book


ECO_BOOK: Dict[str, Dict[str, object]] = _build_book()


def lookup_opening(board: chess.Board, max_ply: int = 22) -> Optional[Dict[str, object]]:
    """Returns `{'eco': str, 'name': str, 'ply': int}` if `board` matches a book position."""
    ply = (board.fullmove_number - 1) * 2 + (0 if board.turn == chess.WHITE else 1)
    if ply > max_ply:
        return None
    entry = ECO_BOOK.get(_norm_fen(board))
    if entry is None:
        return None
    return {"eco": entry["eco"], "name": entry["name"], "ply": entry["ply"]}


def detect_game_opening(boards: Sequence[chess.Board]) -> Optional[Dict[str, str]]:
    """Finds the deepest ECO opening matched across a sequence of board states."""
    best: Optional[Dict[str, str]] = None
    for idx, b in enumerate(boards[:25]):
        if idx == 0:
            continue
        hit = lookup_opening(b, max_ply=24)
        if hit is not None:
            best = {"eco": str(hit["eco"]), "name": str(hit["name"])}
    return best
