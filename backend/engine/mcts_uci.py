"""Batched PUCT MCTS, Elo-Calibrated Bot Sampler & UCI Engine (`backend/engine/mcts_uci.py`).

Supports:
- Native PyTorch `TrilliumChessformer` on CUDA (`bfloat16`-AMP on Ampere+, `float16`-AMP on T4/Turing) and CPU (`float32`),
  using exact Lc0 `test80` `input_format == 1` (`canonical=False`, `transform=0`, `canonical_castling=True`).
- Optional ONNX Runtime CPU path when `TRILLIUM_ONNX_PATH` is configured.
- `MockTrilliumEngine` lightweight heuristic fallback when PyTorch is absent or `TRILLIUM_MOCK_ENGINE=1`.
- Calibrated Elo strength sampler (`250`..`3200`) matching the UI stepped strength slider while returning
  honest position evaluations for the optional Live Eval Bar.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import os
import random
import sys
import time

import chess
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from backend.model.trillium import TrilliumChessformer, TrilliumConfig
except ImportError:  # Allows tests/mock mode without PyTorch installed
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TrilliumChessformer = None  # type: ignore[assignment,misc]
    TrilliumConfig = None  # type: ignore[assignment,misc]

from backend.model.move_map import encode_board_to_planes, move_to_lc0_index

DEFAULT_WEIGHTS_CANDIDATES = (
    os.environ.get("TRILLIUM_WEIGHTS_PATH", ""),
    "/app/cache/trillium_75m_final.pt",
    "/tmp/trillium_cache/trillium_75m_final.pt",
    "/content/trillium_arena/weights/trillium_75m_final.pt",
    "/content/drive/MyDrive/trillium/checkpoints/trillium_75m_final.pt",
    "./trillium_75m_final.pt",
)

# (elo, nodes_cpu, nodes_gpu, temperature, top_k, slip_prob, cpu_time_cap_s)
_ELO_PROFILES: Tuple[Tuple[int, int, int, float, int, float, float], ...] = (
    (250, 1, 1, 2.80, 14, 0.38, 1.0),
    (1000, 1, 1, 1.55, 8, 0.16, 1.0),
    (1600, 1, 1, 0.85, 4, 0.04, 1.2),
    (2000, 1, 1, 0.35, 2, 0.00, 1.5),
    (2400, 16, 64, 0.15, 0, 0.00, 1.8),
    (3200, 120, 1600, 0.00, 0, 0.00, 3.5),
)

_PST_PAWN = (
    0,  0,  0,  0,  0,  0,  0,  0,
    5, 10, 10,-20,-20, 10, 10,  5,
    5, -5,-10,  0,  0,-10, -5,  5,
    0,  0,  0, 22, 22,  0,  0,  0,
    5,  5, 10, 27, 27, 10,  5,  5,
   10, 10, 20, 30, 30, 20, 10, 10,
   50, 50, 50, 50, 50, 50, 50, 50,
    0,  0,  0,  0,  0,  0,  0,  0,
)
_PST_KNIGHT = (
  -50,-40,-30,-30,-30,-30,-40,-50,
  -40,-20,  0,  5,  5,  0,-20,-40,
  -30,  5, 10, 15, 15, 10,  5,-30,
  -30,  0, 15, 20, 20, 15,  0,-30,
  -30,  5, 15, 20, 20, 15,  5,-30,
  -30,  0, 10, 15, 15, 10,  0,-30,
  -40,-20,  0,  0,  0,  0,-20,-40,
  -50,-40,-30,-30,-30,-30,-40,-50,
)
_PST_BISHOP = (
  -20,-10,-10,-10,-10,-10,-10,-20,
  -10,  5,  0,  0,  0,  0,  5,-10,
  -10, 10, 10, 10, 10, 10, 10,-10,
  -10,  0, 10, 10, 10, 10,  0,-10,
  -10,  5,  5, 10, 10,  5,  5,-10,
  -10,  0,  5, 10, 10,  5,  0,-10,
  -10,  0,  0,  0,  0,  0,  0,-10,
  -20,-10,-10,-10,-10,-10,-10,-20,
)
_HEURISTIC_VALS = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def win_pct_to_centipawns(win_pct: float) -> int:
    """Converts expected score `win_pct in [0, 1]` to calibrated centipawns (Lc0 tan curve)."""
    clamped = min(max(float(win_pct), 1e-4), 1.0 - 1e-4)
    cp = 90.0 * math.tan(1.5637541897 * (clamped - 0.5))
    return int(round(max(-9999.0, min(9999.0, cp))))


def _interpolate_elo_profile(elo_tier: int, is_gpu: bool) -> Dict[str, Any]:
    elo = max(250, min(3200, int(elo_tier)))
    lo = _ELO_PROFILES[0]
    hi = _ELO_PROFILES[-1]
    for i in range(len(_ELO_PROFILES) - 1):
        if _ELO_PROFILES[i][0] <= elo <= _ELO_PROFILES[i + 1][0]:
            lo = _ELO_PROFILES[i]
            hi = _ELO_PROFILES[i + 1]
            break
    span = max(1, hi[0] - lo[0])
    alpha = (elo - lo[0]) / float(span)

    nodes_lo = lo[2] if is_gpu else lo[1]
    nodes_hi = hi[2] if is_gpu else hi[1]
    nodes = max(1, int(round(nodes_lo + alpha * (nodes_hi - nodes_lo))))
    temp = max(0.0, lo[3] + alpha * (hi[3] - lo[3]))
    top_k = max(0, int(round(lo[4] + alpha * (hi[4] - lo[4]))))
    slip_prob = max(0.0, lo[5] + alpha * (hi[5] - lo[5]))
    cpu_cap = lo[6] + alpha * (hi[6] - lo[6])
    return {
        "elo": elo,
        "nodes": nodes,
        "temperature": temp,
        "top_k": top_k,
        "slip_prob": slip_prob,
        "time_cap_s": None if is_gpu else cpu_cap,
    }


def _wdl_stm_to_white(wdl_stm: Sequence[float], turn: chess.Color) -> Tuple[List[float], float, int]:
    if turn == chess.WHITE:
        w_wdl = [float(wdl_stm[0]), float(wdl_stm[1]), float(wdl_stm[2])]
    else:
        w_wdl = [float(wdl_stm[2]), float(wdl_stm[1]), float(wdl_stm[0])]
    white_win = w_wdl[0] + 0.5 * w_wdl[1]
    return [round(x, 4) for x in w_wdl], round(white_win * 100.0, 2), win_pct_to_centipawns(white_win)


def _sample_elo_candidate(
    ranked_moves: List[Tuple[chess.Move, float]],
    profile: Dict[str, Any],
    rng: random.Random,
) -> chess.Move:
    """Samples a move according to calibrated Elo temperature / top-k / slip settings."""
    if not ranked_moves:
        raise ValueError("No legal moves available")
    temp = float(profile["temperature"])
    if temp <= 1e-4 or len(ranked_moves) == 1:
        return ranked_moves[0][0]

    slip_prob = float(profile["slip_prob"])
    if slip_prob > 0.0 and len(ranked_moves) >= 4 and rng.random() < slip_prob:
        lo_idx = min(2, len(ranked_moves) - 1)
        hi_idx = min(len(ranked_moves), 12 if profile["elo"] <= 500 else 6)
        slip_slice = ranked_moves[lo_idx:hi_idx]
        if slip_slice:
            return rng.choice(slip_slice)[0]

    top_k = int(profile["top_k"])
    pool = ranked_moves[:top_k] if top_k > 0 else ranked_moves
    raw_weights = np.array([max(1e-9, float(s)) for _, s in pool], dtype=np.float64)
    scaled = np.power(raw_weights, 1.0 / max(0.05, temp))
    total = float(np.sum(scaled))
    if total <= 0.0 or not math.isfinite(total):
        return pool[0][0]
    probs = scaled / total
    r = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += float(p)
        if r <= acc:
            return pool[idx][0]
    return pool[0][0]


@dataclass
class EdgeStats:
    move: chess.Move
    prior: float
    visits: int = 0
    virtual_flights: int = 0
    w_sum: float = 0.0
    d_sum: float = 0.0
    l_sum: float = 0.0
    plies_sum: float = 0.0
    child: Optional["MCTSNode"] = None

    @property
    def effective_visits(self) -> int:
        return self.visits + self.virtual_flights

    def q_value(self, fpu_q: float, vloss: float = 1.0) -> float:
        eff_n = self.visits + self.virtual_flights
        if eff_n == 0:
            return fpu_q
        raw_q = (self.w_sum - self.l_sum) - (self.virtual_flights * vloss)
        return raw_q / float(eff_n)

    def calibrated_wdl(self, fallback_wdl: Tuple[float, float, float]) -> List[float]:
        if self.visits <= 0:
            return [float(fallback_wdl[0]), float(fallback_wdl[1]), float(fallback_wdl[2])]
        inv = 1.0 / float(self.visits)
        return [self.w_sum * inv, self.d_sum * inv, self.l_sum * inv]

    def mean_plies_left(self, fallback_plies: float) -> float:
        if self.visits <= 0:
            return float(fallback_plies)
        return self.plies_sum / float(self.visits)


@dataclass
class MCTSNode:
    is_expanded: bool = False
    is_terminal: bool = False
    terminal_wdl: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    nn_wdl: Tuple[float, float, float] = (0.33, 0.34, 0.33)
    nn_plies_left: float = 40.0
    visits: int = 0
    virtual_flights: int = 0
    w_sum: float = 0.0
    d_sum: float = 0.0
    l_sum: float = 0.0
    plies_sum: float = 0.0
    edges: Dict[chess.Move, EdgeStats] = field(default_factory=dict)

    def node_q(self) -> float:
        if self.visits <= 0:
            return self.nn_wdl[0] - self.nn_wdl[2]
        return (self.w_sum - self.l_sum) / float(self.visits)

    def calibrated_wdl(self) -> List[float]:
        if self.visits <= 0:
            return [float(self.nn_wdl[0]), float(self.nn_wdl[1]), float(self.nn_wdl[2])]
        inv = 1.0 / float(self.visits)
        return [self.w_sum * inv, self.d_sum * inv, self.l_sum * inv]

    def mean_plies_left(self) -> float:
        if self.visits <= 0:
            return float(self.nn_plies_left)
        return self.plies_sum / float(self.visits)


class BoundedTranspositionCache:
    """LRU cache mapping `(transposition_key, repetition_flag, rule50_bucket)` -> NN outputs."""

    def __init__(self, max_entries: int = 65_536) -> None:
        self.max_entries = int(max_entries)
        self._store: "OrderedDict[Tuple[Any, bool, int], Tuple[Dict[chess.Move, float], Tuple[float, float, float], float]]" = OrderedDict()

    def clear(self) -> None:
        self._store.clear()

    def get(
        self, key: Tuple[Any, bool, int]
    ) -> Optional[Tuple[Dict[chess.Move, float], Tuple[float, float, float], float]]:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(
        self,
        key: Tuple[Any, bool, int],
        value: Tuple[Dict[chess.Move, float], Tuple[float, float, float], float],
    ) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        if len(self._store) > self.max_entries:
            self._store.popitem(last=False)


class TrilliumMCTSEngine:
    """Batched PUCT MCTS Engine wrapping `TrilliumChessformer` (or optional ONNX Runtime on CPU)."""

    is_mock: bool = False

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: str = "auto",
        use_fp16_on_cuda: bool = False,
        compile_model: bool = False,
        batch_size: int = 32,
        cpuct_init: float = 1.75,
        cpuct_base: float = 19_652.0,
        fpu_reduction: float = 0.30,
        root_fpu_reduction: float = 0.10,
        virtual_loss: float = 1.0,
        cache_size: int = 65_536,
        allow_untrained_fallback: bool = True,
        onnx_path: Optional[str] = None,
    ) -> None:
        if torch is None or TrilliumChessformer is None:
            raise RuntimeError("PyTorch is required to instantiate TrilliumMCTSEngine")

        self.batch_size = max(1, int(batch_size))
        self.cpuct_init = float(cpuct_init)
        self.cpuct_base = float(cpuct_base)
        self.fpu_reduction = float(fpu_reduction)
        self.root_fpu_reduction = float(root_fpu_reduction)
        self.virtual_loss = float(virtual_loss)
        self.cache = BoundedTranspositionCache(max_entries=cache_size)
        self.model_step: int = 130_000
        self._ort_session: Any = None
        self._ort_input_name: Optional[str] = None

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            major, _minor = torch.cuda.get_device_capability(self.device)
            self.amp_dtype = torch.float16 if (use_fp16_on_cuda or major < 8) else torch.bfloat16
            self.precision_label = (
                f"cuda:{'float16' if self.amp_dtype == torch.float16 else 'bfloat16'}-amp"
            )
            self.device_label = f"cuda: {torch.cuda.get_device_name(self.device)}"
        else:
            self.amp_dtype = torch.float32
            self.precision_label = "cpu:float32"
            self.device_label = "cpu"
        self.dtype = torch.float32

        resolved_onnx = onnx_path or os.environ.get("TRILLIUM_ONNX_PATH", "")
        if self.device.type == "cpu" and resolved_onnx and os.path.exists(resolved_onnx):
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
                self._ort_session = ort.InferenceSession(
                    resolved_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"]
                )
                self._ort_input_name = self._ort_session.get_inputs()[0].name
                self.precision_label = "cpu:onnx"
                self.loaded_weights_path = resolved_onnx
                self.model = None  # type: ignore[assignment]
            except Exception:
                self._ort_session = None

        if self._ort_session is None:
            resolved_path = self._resolve_weights_path(weights_path)
            self.loaded_weights_path: Optional[str] = resolved_path

            if resolved_path is not None and os.path.exists(resolved_path):
                payload = torch.load(resolved_path, map_location="cpu", weights_only=False)
                cfg_dict = payload.get("config", {})
                self.model_step = int(payload.get("global_step", 130_000))
                cfg = TrilliumConfig(**cfg_dict) if isinstance(cfg_dict, dict) and cfg_dict else TrilliumConfig()
                base_model = TrilliumChessformer(cfg)
                state_dict = payload.get("model_state_dict", payload)
                cleaned = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
                base_model.load_state_dict(cleaned, strict=True)
            elif allow_untrained_fallback:
                base_model = TrilliumChessformer(TrilliumConfig())
            else:
                raise FileNotFoundError(
                    f"Trillium weights not found (checked {weights_path or DEFAULT_WEIGHTS_CANDIDATES})"
                )

            base_model = base_model.to(device=self.device, dtype=self.dtype)
            base_model.eval()
            if compile_model and self.device.type == "cuda":
                self.model: torch.nn.Module = torch.compile(base_model, mode="default")
            else:
                self.model = base_model

        self._root_node: Optional[MCTSNode] = None
        self._root_fen: Optional[str] = None

    @staticmethod
    def _resolve_weights_path(weights_path: Optional[str]) -> Optional[str]:
        if weights_path is not None and os.path.exists(weights_path):
            return weights_path
        for cand in DEFAULT_WEIGHTS_CANDIDATES:
            if cand and os.path.exists(cand):
                return cand
        return weights_path

    def new_game(self) -> None:
        self._root_node = None
        self._root_fen = None
        self.cache.clear()

    def advance_tree(self, parent_board: chess.Board, played_move: chess.Move) -> None:
        """Reuses searched subtree if `played_move` was explored from current `_root_node`."""
        if self._root_node is not None and self._root_fen == parent_board.fen():
            edge = self._root_node.edges.get(played_move)
            if edge is not None and edge.child is not None:
                next_board = parent_board.copy(stack=False)
                next_board.push(played_move)
                self._root_node = edge.child
                self._root_fen = next_board.fen()
                return
        self._root_node = None
        self._root_fen = None

    @staticmethod
    def _check_terminal(board: chess.Board, rep_count: int) -> Tuple[bool, Tuple[float, float, float]]:
        if board.is_checkmate():
            return True, (0.0, 0.0, 1.0)
        if (
            rep_count >= 3
            or board.halfmove_clock >= 100
            or board.is_stalemate()
            or board.is_insufficient_material()
        ):
            return True, (0.0, 1.0, 0.0)
        return False, (0.0, 1.0, 0.0)

    def _evaluate_leaf_batch(
        self,
        leaf_items: List[Tuple[MCTSNode, chess.Board, List[chess.Board], Tuple[Any, bool, int]]],
    ) -> None:
        if not leaf_items:
            return

        planes_list: List[np.ndarray] = []
        transforms: List[int] = []
        for _, board, hist, _ in leaf_items:
            # Critical: test80 input_format == 1 uses classical (canonical=False) planes
            p_np, tf_bits = encode_board_to_planes(board, hist, canonical=False)
            planes_list.append(p_np)
            transforms.append(tf_bits)

        batch_np = np.stack(planes_list, axis=0)

        if self._ort_session is not None:
            outs = self._ort_session.run(None, {self._ort_input_name: batch_np.astype(np.float32)})
            pol_np = np.asarray(outs[0], dtype=np.float32)
            wdl_raw = np.asarray(outs[1], dtype=np.float32)
            wdl_shift = wdl_raw - np.max(wdl_raw, axis=-1, keepdims=True)
            wdl_exp = np.exp(wdl_shift)
            wdl_np = wdl_exp / np.maximum(np.sum(wdl_exp, axis=-1, keepdims=True), 1e-12)
            plies_np = np.maximum(0.0, np.asarray(outs[2], dtype=np.float32).reshape(-1) * 100.0)
        else:
            with torch.no_grad():
                x = torch.from_numpy(batch_np).to(device=self.device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=(self.device.type == "cuda"),
                ):
                    pol_logits, wdl_logits, mlh_pred = self.model(x)
                pol_np = pol_logits.float().cpu().numpy()
                wdl_np = F.softmax(wdl_logits.float(), dim=-1).cpu().numpy()
                plies_np = (mlh_pred.float().squeeze(-1) * 100.0).clamp_min(0.0).cpu().numpy()

        for i, (node, board, _, cache_key) in enumerate(leaf_items):
            tf_bits = transforms[i]
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                node.is_terminal = True
                node.terminal_wdl = (0.0, 0.0, 1.0) if board.is_check() else (0.0, 1.0, 0.0)
                node.is_expanded = True
                continue

            raw_scores = np.empty(len(legal_moves), dtype=np.float64)
            for m_i, mv in enumerate(legal_moves):
                idx = move_to_lc0_index(mv, board, transform=tf_bits, canonical_castling=True)
                raw_scores[m_i] = float(pol_np[i, idx])

            max_s = float(np.max(raw_scores))
            exp_s = np.exp(raw_scores - max_s)
            priors_arr = exp_s / max(float(np.sum(exp_s)), 1e-12)

            priors_map = {mv: float(priors_arr[m_i]) for m_i, mv in enumerate(legal_moves)}
            wdl_tuple = (float(wdl_np[i, 0]), float(wdl_np[i, 1]), float(wdl_np[i, 2]))
            plies_val = float(plies_np[i])

            self._populate_node(node, priors_map, wdl_tuple, plies_val)
            self.cache.put(cache_key, (priors_map, wdl_tuple, plies_val))

    @staticmethod
    def _populate_node(
        node: MCTSNode,
        priors_map: Dict[chess.Move, float],
        wdl_tuple: Tuple[float, float, float],
        plies_val: float,
    ) -> None:
        node.nn_wdl = wdl_tuple
        node.nn_plies_left = plies_val
        if not node.edges:
            node.edges = {mv: EdgeStats(move=mv, prior=p) for mv, p in priors_map.items()}
        node.is_expanded = True

    def _select_puct_edge(self, node: MCTSNode, is_root: bool) -> EdgeStats:
        total_n = max(1, node.visits + node.virtual_flights)
        cpuct = self.cpuct_init + math.log((total_n + self.cpuct_base + 1.0) / self.cpuct_base)
        sqrt_total = math.sqrt(float(total_n))

        visited_policy = sum(e.prior for e in node.edges.values() if e.effective_visits > 0)
        fpu_red = self.root_fpu_reduction if is_root else self.fpu_reduction
        fpu_q = node.node_q() - fpu_red * math.sqrt(max(0.0, visited_policy))

        best_score = -1e18
        best_edge: Optional[EdgeStats] = None
        for edge in node.edges.values():
            q = edge.q_value(fpu_q=fpu_q, vloss=self.virtual_loss)
            u = cpuct * edge.prior * sqrt_total / (1.0 + float(edge.effective_visits))
            score = q + u
            if score > best_score:
                best_score = score
                best_edge = edge
        assert best_edge is not None
        return best_edge

    @staticmethod
    def _backpropagate(
        root: MCTSNode,
        path: List[Tuple[MCTSNode, EdgeStats]],
        leaf_wdl_stm: Tuple[float, float, float],
        leaf_plies: float,
    ) -> None:
        cur_w, cur_d, cur_l = leaf_wdl_stm
        cur_plies = leaf_plies

        if not path:
            root.virtual_flights = max(0, root.virtual_flights - 1)
            root.visits += 1
            root.w_sum += cur_w
            root.d_sum += cur_d
            root.l_sum += cur_l
            root.plies_sum += cur_plies
            return

        leaf_node = path[-1][1].child
        if leaf_node is not None:
            leaf_node.virtual_flights = max(0, leaf_node.virtual_flights - 1)
            leaf_node.visits += 1
            leaf_node.w_sum += cur_w
            leaf_node.d_sum += cur_d
            leaf_node.l_sum += cur_l
            leaf_node.plies_sum += cur_plies

        for parent_node, edge in reversed(path):
            cur_w, cur_d, cur_l = cur_l, cur_d, cur_w
            cur_plies += 1.0

            edge.virtual_flights = max(0, edge.virtual_flights - 1)
            edge.visits += 1
            edge.w_sum += cur_w
            edge.d_sum += cur_d
            edge.l_sum += cur_l
            edge.plies_sum += cur_plies

            parent_node.virtual_flights = max(0, parent_node.virtual_flights - 1)
            parent_node.visits += 1
            parent_node.w_sum += cur_w
            parent_node.d_sum += cur_d
            parent_node.l_sum += cur_l
            parent_node.plies_sum += cur_plies

    def _extract_pv(
        self, board: chess.Board, start_edge: EdgeStats, max_len: int = 10
    ) -> Tuple[List[chess.Move], List[str], List[str]]:
        pv_moves = [start_edge.move]
        b = board.copy(stack=False)
        pv_san = [b.san(start_edge.move)]
        pv_uci = [start_edge.move.uci()]
        b.push(start_edge.move)

        cur_node = start_edge.child
        while cur_node is not None and cur_node.edges and len(pv_moves) < max_len:
            visited_edges = [e for e in cur_node.edges.values() if e.visits > 0]
            if not visited_edges:
                break
            next_edge = max(visited_edges, key=lambda e: (e.visits, e.w_sum - e.l_sum))
            if next_edge.move not in b.legal_moves:
                break
            pv_san.append(b.san(next_edge.move))
            pv_uci.append(next_edge.move.uci())
            pv_moves.append(next_edge.move)
            b.push(next_edge.move)
            cur_node = next_edge.child

        return pv_moves, pv_uci, pv_san

    def search_position(
        self,
        board: chess.Board,
        history_boards: Optional[Sequence[chess.Board]] = None,
        num_nodes: int = 800,
        multipv: int = 3,
        movetime_sec: Optional[float] = None,
        reuse_tree: bool = True,
    ) -> Dict[str, Any]:
        """Runs batched PUCT MCTS and returns structured evaluation, WDL, MultiPV, and best move."""
        t_start = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            is_mate = board.is_checkmate()
            wdl = [0.0, 0.0, 1.0] if is_mate else [0.0, 1.0, 0.0]
            win_pct = wdl[0] + 0.5 * wdl[1]
            return {
                "best_move": None,
                "best_move_uci": "0000",
                "best_move_san": "--",
                "multipv": [],
                "visits": {},
                "wdl": wdl,
                "win_pct": win_pct,
                "cp": -9999 if is_mate else 0,
                "plies_left": 0.0,
                "nodes": 0,
                "nps": 0,
                "elapsed_sec": 0.0,
            }

        base_hist = list(history_boards[-8:]) if history_boards else [board.copy(stack=False)]
        if base_hist[-1].fen() != board.fen():
            base_hist.append(board.copy(stack=False))
            base_hist = base_hist[-8:]

        fen_now = board.fen()
        if reuse_tree and self._root_node is not None and self._root_fen == fen_now:
            root = self._root_node
        else:
            root = MCTSNode()
            self._root_node = root
            self._root_fen = fen_now

        key_counts_base: Dict[Any, int] = {}
        for hb in base_hist:
            tk = hb._transposition_key()
            key_counts_base[tk] = key_counts_base.get(tk, 0) + 1

        if not root.is_expanded:
            root_tk = board._transposition_key()
            root_ck = (root_tk, key_counts_base.get(root_tk, 0) >= 2, board.halfmove_clock // 4)
            cached = self.cache.get(root_ck)
            if cached is not None:
                self._populate_node(root, cached[0], cached[1], cached[2])
            else:
                self._evaluate_leaf_batch([(root, board, base_hist, root_ck)])
            if root.visits == 0:
                self._backpropagate(root, [], root.nn_wdl, root.nn_plies_left)

        target_nodes = max(1, int(num_nodes))
        sims_done = 1 if target_nodes == 1 else 0

        while sims_done < target_nodes:
            if movetime_sec is not None and (time.perf_counter() - t_start) >= movetime_sec and root.visits >= 2:
                break

            cur_batch_limit = min(self.batch_size, target_nodes - sims_done)
            pending_nn_evals: List[Tuple[MCTSNode, chess.Board, List[chess.Board], Tuple[Any, bool, int]]] = []
            pending_nn_nodes: Dict[int, List[List[Tuple[MCTSNode, EdgeStats]]]] = {}
            pending_nn_meta: Dict[int, MCTSNode] = {}

            for _ in range(cur_batch_limit):
                sim_board = board.copy(stack=False)
                sim_hist = list(base_hist)
                sim_counts = dict(key_counts_base)
                cur = root
                cur.virtual_flights += 1
                path: List[Tuple[MCTSNode, EdgeStats]] = []

                while cur.is_expanded and not cur.is_terminal and cur.edges:
                    edge = self._select_puct_edge(cur, is_root=(cur is root))
                    edge.virtual_flights += 1
                    path.append((cur, edge))

                    sim_board.push(edge.move)
                    b_snap = sim_board.copy(stack=False)
                    sim_hist.append(b_snap)
                    if len(sim_hist) > 8:
                        sim_hist.pop(0)
                    tk = b_snap._transposition_key()
                    sim_counts[tk] = sim_counts.get(tk, 0) + 1

                    if edge.child is None:
                        edge.child = MCTSNode()
                    cur = edge.child
                    cur.virtual_flights += 1

                    is_term, term_wdl = self._check_terminal(b_snap, sim_counts[tk])
                    if is_term:
                        cur.is_terminal = True
                        cur.terminal_wdl = term_wdl
                        cur.is_expanded = True
                        break

                if cur.is_terminal:
                    self._backpropagate(root, path, cur.terminal_wdl, 0.0)
                    sims_done += 1
                    continue

                leaf_b = sim_hist[-1]
                leaf_tk = leaf_b._transposition_key()
                cache_key = (leaf_tk, sim_counts.get(leaf_tk, 0) >= 2, leaf_b.halfmove_clock // 4)
                cached = self.cache.get(cache_key)
                if cached is not None:
                    self._populate_node(cur, cached[0], cached[1], cached[2])
                    self._backpropagate(root, path, cur.nn_wdl, cur.nn_plies_left)
                    sims_done += 1
                    continue

                nid = id(cur)
                if nid not in pending_nn_nodes:
                    pending_nn_nodes[nid] = [path]
                    pending_nn_meta[nid] = cur
                    pending_nn_evals.append((cur, leaf_b, sim_hist, cache_key))
                else:
                    pending_nn_nodes[nid].append(path)

            if pending_nn_evals:
                self._evaluate_leaf_batch(pending_nn_evals)
                for nid, paths in pending_nn_nodes.items():
                    leaf_node = pending_nn_meta[nid]
                    wdl_out = leaf_node.terminal_wdl if leaf_node.is_terminal else leaf_node.nn_wdl
                    plies_out = 0.0 if leaf_node.is_terminal else leaf_node.nn_plies_left
                    for p in paths:
                        self._backpropagate(root, p, wdl_out, plies_out)
                        sims_done += 1

        elapsed = time.perf_counter() - t_start
        root_wdl = root.calibrated_wdl()
        sorted_edges = sorted(
            root.edges.values(),
            key=lambda e: (e.visits, e.q_value(fpu_q=root.node_q(), vloss=0.0), e.prior),
            reverse=True,
        )

        best_edge = sorted_edges[0]
        if target_nodes > 1 and best_edge.visits > 0:
            top_wdl = best_edge.calibrated_wdl(tuple(root_wdl))  # type: ignore[arg-type]
        else:
            top_wdl = root_wdl

        win_pct = float(top_wdl[0] + 0.5 * top_wdl[1])
        cp_score = win_pct_to_centipawns(win_pct)
        plies_pred = root.mean_plies_left()

        k = max(1, min(int(multipv), len(sorted_edges)))
        multipv_lines: List[Dict[str, Any]] = []
        for rank_idx in range(k):
            e = sorted_edges[rank_idx]
            e_wdl = e.calibrated_wdl(tuple(root_wdl)) if e.visits > 0 else list(root_wdl)  # type: ignore[arg-type]
            e_win_pct = float(e_wdl[0] + 0.5 * e_wdl[1])
            pv_moves, pv_uci, pv_san = self._extract_pv(board, e)
            multipv_lines.append({
                "rank": rank_idx + 1,
                "move": e.move,
                "move_uci": e.move.uci(),
                "move_san": board.san(e.move),
                "pv_moves": pv_moves,
                "pv_uci": pv_uci,
                "pv_san": pv_san,
                "visits": int(e.visits),
                "prior": float(e.prior),
                "wdl": [round(x, 4) for x in e_wdl],
                "win_pct": round(e_win_pct, 4),
                "cp": win_pct_to_centipawns(e_win_pct),
                "plies_left": round(e.mean_plies_left(plies_pred), 1),
            })

        visits_dict = {e.move.uci(): int(e.visits) for e in sorted_edges}
        return {
            "best_move": best_edge.move,
            "best_move_uci": best_edge.move.uci(),
            "best_move_san": board.san(best_edge.move),
            "multipv": multipv_lines,
            "visits": visits_dict,
            "wdl": [round(x, 4) for x in top_wdl],
            "win_pct": round(win_pct, 4),
            "cp": cp_score,
            "plies_left": round(plies_pred, 1),
            "nodes": int(root.visits),
            "nps": int(round(root.visits / max(elapsed, 1e-6))),
            "elapsed_sec": round(elapsed, 4),
        }

    def choose_bot_move(
        self,
        board: chess.Board,
        history_boards: Optional[Sequence[chess.Board]] = None,
        elo_tier: int = 1600,
        max_nodes: Optional[int] = None,
        time_limit_s: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Selects a strength-calibrated bot move and returns honest post-move White-POV evaluation."""
        t0 = time.perf_counter()
        is_gpu = self.device.type == "cuda"
        profile = _interpolate_elo_profile(elo_tier, is_gpu=is_gpu)
        target_nodes = int(max_nodes) if max_nodes is not None else int(profile["nodes"])
        t_cap = float(time_limit_s) if time_limit_s is not None else profile["time_cap_s"]

        res = self.search_position(
            board=board,
            history_boards=history_boards,
            num_nodes=target_nodes,
            multipv=3,
            movetime_sec=t_cap,
            reuse_tree=False,
        )
        if res["best_move"] is None or self._root_node is None:
            raise ValueError("Position has no legal moves")

        root = self._root_node
        if target_nodes > 1:
            ranked = sorted(
                ((e.move, float(e.visits) if e.visits > 0 else float(e.prior) * 0.25) for e in root.edges.values()),
                key=lambda x: x[1],
                reverse=True,
            )
        else:
            ranked = sorted(
                ((e.move, float(e.prior)) for e in root.edges.values()),
                key=lambda x: x[1],
                reverse=True,
            )

        rng = random.Random(seed)
        chosen_mv = _sample_elo_candidate(ranked, profile, rng=rng)
        chosen_san = board.san(chosen_mv)

        # Evaluate resulting board honestly so the Live Eval Bar immediately reflects blunders/sacrifices
        b_after = board.copy(stack=False)
        b_after.push(chosen_mv)
        hist_after = list(history_boards[-7:]) if history_boards else []
        hist_after.append(board.copy(stack=False))
        hist_after.append(b_after)
        after_res = self.search_position(
            board=b_after,
            history_boards=hist_after,
            num_nodes=1,
            multipv=1,
            reuse_tree=False,
        )
        eval_wdl, white_win_pct, cp_white = _wdl_stm_to_white(after_res["wdl"], b_after.turn)

        multipv_clean = [
            {
                "rank": int(line["rank"]),
                "move_uci": str(line["move_uci"]),
                "move_san": str(line["move_san"]),
                "pv_uci": list(line["pv_uci"]),
                "pv_san": list(line["pv_san"]),
                "visits": int(line["visits"]),
                "wdl": list(line["wdl"]),
                "win_pct": round(float(line["win_pct"]) * 100.0, 1),
                "cp": int(line["cp"]),
            }
            for line in res["multipv"]
        ]

        return {
            "move_uci": chosen_mv.uci(),
            "san": chosen_san,
            "eval_wdl": eval_wdl,
            "white_win_pct": white_win_pct,
            "cp_white": cp_white,
            "plies_left": float(after_res["plies_left"]),
            "multipv": multipv_clean,
            "nodes": int(res["nodes"]),
            "nps": int(res["nps"]),
            "elapsed_ms": max(1, int(round((time.perf_counter() - t0) * 1000.0))),
        }


class MockTrilliumEngine:
    """Fast deterministic heuristic engine matching `TrilliumMCTSEngine` API for VM/CI tests & no-torch previews."""

    is_mock: bool = True

    def __init__(self, cache_size: int = 16_384) -> None:
        self.device_label = "cpu (mock)"
        self.precision_label = "heuristic:fp32"
        self.model_step = 130_000
        self.loaded_weights_path = "mock-heuristic"
        self.cache = BoundedTranspositionCache(max_entries=cache_size)
        self._root_fen: Optional[str] = None

    def new_game(self) -> None:
        self._root_fen = None
        self.cache.clear()

    def advance_tree(self, parent_board: chess.Board, played_move: chess.Move) -> None:
        next_board = parent_board.copy(stack=False)
        next_board.push(played_move)
        self._root_fen = next_board.fen()

    @staticmethod
    def _static_eval_cp_stm(board: chess.Board) -> int:
        if board.is_checkmate():
            return -9999
        if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
            return 0
        stm = board.turn
        score = 0
        for sq, piece in board.piece_map().items():
            val = _HEURISTIC_VALS[piece.piece_type]
            rel_sq = sq if piece.color == chess.WHITE else (sq ^ 56)
            pst = 0
            if piece.piece_type == chess.PAWN:
                pst = _PST_PAWN[rel_sq]
            elif piece.piece_type == chess.KNIGHT:
                pst = _PST_KNIGHT[rel_sq]
            elif piece.piece_type == chess.BISHOP:
                pst = _PST_BISHOP[rel_sq]
            sign = 1 if piece.color == stm else -1
            score += sign * (val + pst)
        if board.is_check():
            score -= 25
        return max(-9000, min(9000, score))

    @classmethod
    def _cp_to_wdl_stm(cls, cp_stm: int) -> Tuple[float, float, float]:
        if cp_stm >= 9000:
            return (0.995, 0.004, 0.001)
        if cp_stm <= -9000:
            return (0.001, 0.004, 0.995)
        win_prob = 1.0 / (1.0 + math.exp(-float(cp_stm) / 145.0))
        draw_prob = max(0.04, 0.42 * math.exp(-abs(float(cp_stm)) / 240.0))
        w = max(0.0, min(1.0, win_prob - 0.5 * draw_prob))
        l = max(0.0, min(1.0, (1.0 - win_prob) - 0.5 * draw_prob))
        tot = max(1e-9, w + draw_prob + l)
        return (w / tot, draw_prob / tot, l / tot)

    def _score_move_1ply(self, board: chess.Board, mv: chess.Move, depth: int = 1) -> int:
        b = board.copy(stack=False)
        b.push(mv)
        if b.is_checkmate():
            return 9500
        if b.is_stalemate() or b.is_insufficient_material():
            return 0
        if depth <= 1:
            opp_cp = self._static_eval_cp_stm(b)
            # Penalize leaving target piece hanging to cheapest opponent capture
            hanging_penalty = 0
            moved_piece = b.piece_at(mv.to_square)
            if moved_piece is not None and moved_piece.piece_type != chess.KING:
                atks = b.attackers(b.turn, mv.to_square)
                defs = b.attackers(not b.turn, mv.to_square)
                if atks:
                    min_atk = min(_HEURISTIC_VALS[b.piece_type_at(a) or chess.PAWN] for a in atks)
                    own_v = _HEURISTIC_VALS[moved_piece.piece_type]
                    if not defs:
                        hanging_penalty = int(0.85 * own_v)
                    elif min_atk < own_v:
                        hanging_penalty = int(0.75 * (own_v - min_atk))
            return -opp_cp - hanging_penalty

        # Light 2-ply tactical check on top opponent captures/checks
        best_reply = -9999
        opp_moves = list(b.legal_moves)
        opp_moves.sort(key=lambda om: (b.is_capture(om), b.gives_check(om)), reverse=True)
        for om in opp_moves[:12]:
            val = self._score_move_1ply(b, om, depth=1)
            if val > best_reply:
                best_reply = val
        if best_reply == -9999:
            return -self._static_eval_cp_stm(b)
        return -best_reply

    def search_position(
        self,
        board: chess.Board,
        history_boards: Optional[Sequence[chess.Board]] = None,
        num_nodes: int = 800,
        multipv: int = 3,
        movetime_sec: Optional[float] = None,
        reuse_tree: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            is_mate = board.is_checkmate()
            wdl = [0.0, 0.0, 1.0] if is_mate else [0.0, 1.0, 0.0]
            win_pct = wdl[0] + 0.5 * wdl[1]
            return {
                "best_move": None,
                "best_move_uci": "0000",
                "best_move_san": "--",
                "multipv": [],
                "visits": {},
                "wdl": wdl,
                "win_pct": win_pct,
                "cp": -9999 if is_mate else 0,
                "plies_left": 0.0,
                "nodes": 0,
                "nps": 0,
                "elapsed_sec": 0.0,
            }

        depth = 2 if num_nodes >= 16 else 1
        scored: List[Tuple[chess.Move, int]] = []
        for mv in legal_moves:
            scored.append((mv, self._score_move_1ply(board, mv, depth=depth)))
        scored.sort(key=lambda x: x[1], reverse=True)

        cp_scores = np.array([s for _, s in scored], dtype=np.float64) / 75.0
        cp_shift = cp_scores - np.max(cp_scores)
        exp_p = np.exp(cp_shift)
        priors = exp_p / max(float(np.sum(exp_p)), 1e-12)

        total_visits = max(1, int(num_nodes))
        visits_map: Dict[str, int] = {}
        multipv_lines: List[Dict[str, Any]] = []
        k = max(1, min(int(multipv), len(scored)))

        for rank_idx, (mv, sc_cp) in enumerate(scored):
            v_est = max(1, int(round(priors[rank_idx] * total_visits))) if total_visits > 1 else (1 if rank_idx == 0 else 0)
            visits_map[mv.uci()] = v_est
            if rank_idx < k:
                wdl_t = self._cp_to_wdl_stm(sc_cp)
                win_p = wdl_t[0] + 0.5 * wdl_t[1]
                # Build 2-ply synthetic PV greedily
                pv_b = board.copy(stack=False)
                pv_moves = [mv]
                pv_uci = [mv.uci()]
                pv_san = [pv_b.san(mv)]
                pv_b.push(mv)
                for _step in range(3):
                    opp_legals = list(pv_b.legal_moves)
                    if not opp_legals:
                        break
                    best_follow = max(opp_legals, key=lambda m2: self._score_move_1ply(pv_b, m2, depth=1))
                    pv_san.append(pv_b.san(best_follow))
                    pv_uci.append(best_follow.uci())
                    pv_moves.append(best_follow)
                    pv_b.push(best_follow)
                multipv_lines.append({
                    "rank": rank_idx + 1,
                    "move": mv,
                    "move_uci": mv.uci(),
                    "move_san": board.san(mv),
                    "pv_moves": pv_moves,
                    "pv_uci": pv_uci,
                    "pv_san": pv_san,
                    "visits": max(1, v_est),
                    "prior": round(float(priors[rank_idx]), 4),
                    "wdl": [round(x, 4) for x in wdl_t],
                    "win_pct": round(win_p, 4),
                    "cp": int(sc_cp),
                    "plies_left": round(max(4.0, 72.0 - float(board.fullmove_number) * 1.4), 1),
                })

        top_line = multipv_lines[0]
        elapsed = max(1e-4, time.perf_counter() - t0)
        return {
            "best_move": top_line["move"],
            "best_move_uci": top_line["move_uci"],
            "best_move_san": top_line["move_san"],
            "multipv": multipv_lines,
            "visits": visits_map,
            "wdl": top_line["wdl"],
            "win_pct": top_line["win_pct"],
            "cp": top_line["cp"],
            "plies_left": top_line["plies_left"],
            "nodes": total_visits,
            "nps": int(round(total_visits / elapsed)),
            "elapsed_sec": round(elapsed, 4),
        }

    def choose_bot_move(
        self,
        board: chess.Board,
        history_boards: Optional[Sequence[chess.Board]] = None,
        elo_tier: int = 1600,
        max_nodes: Optional[int] = None,
        time_limit_s: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        profile = _interpolate_elo_profile(elo_tier, is_gpu=False)
        target_nodes = int(max_nodes) if max_nodes is not None else int(profile["nodes"])
        res = self.search_position(board, history_boards=history_boards, num_nodes=target_nodes, multipv=3)
        if res["best_move"] is None:
            raise ValueError("Position has no legal moves")

        scored = sorted(
            ((mv, self._score_move_1ply(board, mv, depth=2 if target_nodes >= 16 else 1)) for mv in board.legal_moves),
            key=lambda x: x[1],
            reverse=True,
        )
        top_cp = scored[0][1]
        weights = [(mv, math.exp((sc - top_cp) / 90.0)) for mv, sc in scored]
        chosen_mv = _sample_elo_candidate(weights, profile, rng=random.Random(seed))
        chosen_san = board.san(chosen_mv)

        b_after = board.copy(stack=False)
        b_after.push(chosen_mv)
        after_res = self.search_position(b_after, history_boards=history_boards, num_nodes=1, multipv=1)
        eval_wdl, white_win_pct, cp_white = _wdl_stm_to_white(after_res["wdl"], b_after.turn)

        multipv_clean = [
            {
                "rank": int(line["rank"]),
                "move_uci": str(line["move_uci"]),
                "move_san": str(line["move_san"]),
                "pv_uci": list(line["pv_uci"]),
                "pv_san": list(line["pv_san"]),
                "visits": int(line["visits"]),
                "wdl": list(line["wdl"]),
                "win_pct": round(float(line["win_pct"]) * 100.0, 1),
                "cp": int(line["cp"]),
            }
            for line in res["multipv"]
        ]

        return {
            "move_uci": chosen_mv.uci(),
            "san": chosen_san,
            "eval_wdl": eval_wdl,
            "white_win_pct": white_win_pct,
            "cp_white": cp_white,
            "plies_left": float(after_res["plies_left"]),
            "multipv": multipv_clean,
            "nodes": int(res["nodes"]),
            "nps": int(res["nps"]),
            "elapsed_ms": max(1, int(round((time.perf_counter() - t0) * 1000.0))),
        }


def search_position(
    board: chess.Board,
    history_boards: Optional[Sequence[chess.Board]] = None,
    num_nodes: int = 800,
    multipv: int = 3,
    engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """Convenience helper running batched PUCT MCTS on `(board, history_boards)`."""
    eng = engine if engine is not None else TrilliumMCTSEngine()
    return eng.search_position(board=board, history_boards=history_boards, num_nodes=num_nodes, multipv=multipv)


def run_uci_loop() -> None:
    """Full spec-compliant UCI loop for `cutechess-cli` and standard chess GUIs."""
    weights_path: Optional[str] = None
    batch_size = 32
    multipv = 1
    cpuct = 1.75
    compile_model = False
    use_fp16 = False
    engine: Optional[TrilliumMCTSEngine] = None

    board = chess.Board()
    history: List[chess.Board] = [board.copy(stack=False)]

    def ensure_engine() -> TrilliumMCTSEngine:
        nonlocal engine
        if engine is None:
            engine = TrilliumMCTSEngine(
                weights_path=weights_path,
                use_fp16_on_cuda=use_fp16,
                compile_model=compile_model,
                batch_size=batch_size,
                cpuct_init=cpuct,
            )
        return engine

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            print("id name Trillium-75M", flush=True)
            print("id author Trillium Team", flush=True)
            print("option name WeightsPath type string default auto", flush=True)
            print("option name BatchSize type spin default 32 min 1 max 256", flush=True)
            print("option name MultiPV type spin default 1 min 1 max 32", flush=True)
            print("option name CPuct type string default 1.75", flush=True)
            print("option name UseFP16 type check default false", flush=True)
            print("option name CompileModel type check default false", flush=True)
            print("option name UCI_ShowWDL type check default true", flush=True)
            print("uciok", flush=True)

        elif cmd == "setoption":
            if "name" in tokens:
                n_idx = tokens.index("name") + 1
                v_idx = tokens.index("value") if "value" in tokens else len(tokens)
                opt_name = " ".join(tokens[n_idx:v_idx]).lower()
                opt_val = " ".join(tokens[v_idx + 1 :]) if v_idx < len(tokens) else ""
                if opt_name == "weightspath" and opt_val and opt_val != "auto":
                    weights_path = opt_val
                    engine = None
                elif opt_name == "batchsize":
                    batch_size = max(1, int(opt_val))
                    if engine is not None:
                        engine.batch_size = batch_size
                elif opt_name == "multipv":
                    multipv = max(1, int(opt_val))
                elif opt_name == "cpuct":
                    cpuct = float(opt_val)
                    if engine is not None:
                        engine.cpuct_init = cpuct
                elif opt_name == "usefp16":
                    use_fp16 = opt_val.lower() in ("true", "1", "yes")
                    engine = None
                elif opt_name == "compilemodel":
                    compile_model = opt_val.lower() in ("true", "1", "yes")
                    engine = None

        elif cmd == "isready":
            ensure_engine()
            print("readyok", flush=True)

        elif cmd == "ucinewgame":
            board = chess.Board()
            history = [board.copy(stack=False)]
            if engine is not None:
                engine.new_game()

        elif cmd == "position":
            idx = 1
            if idx < len(tokens) and tokens[idx] == "startpos":
                new_board = chess.Board()
                idx += 1
            elif idx < len(tokens) and tokens[idx] == "fen":
                idx += 1
                fen_parts: List[str] = []
                while idx < len(tokens) and tokens[idx] != "moves":
                    fen_parts.append(tokens[idx])
                    idx += 1
                new_board = chess.Board(" ".join(fen_parts))
            else:
                continue

            new_hist = [new_board.copy(stack=False)]
            if idx < len(tokens) and tokens[idx] == "moves":
                idx += 1
                while idx < len(tokens):
                    mv = chess.Move.from_uci(tokens[idx])
                    if engine is not None and new_board.fen() == board.fen():
                        engine.advance_tree(new_board, mv)
                    new_board.push(mv)
                    new_hist.append(new_board.copy(stack=False))
                    idx += 1
            board = new_board
            history = new_hist[-8:]

        elif cmd == "go":
            eng = ensure_engine()
            nodes_limit = 800
            movetime_sec: Optional[float] = None
            wtime_ms: Optional[int] = None
            btime_ms: Optional[int] = None
            winc_ms = 0
            binc_ms = 0
            movestogo = 25

            i = 1
            while i < len(tokens):
                t = tokens[i]
                if t == "nodes" and i + 1 < len(tokens):
                    nodes_limit = max(1, int(tokens[i + 1]))
                    i += 2
                elif t == "movetime" and i + 1 < len(tokens):
                    movetime_sec = max(0.01, int(tokens[i + 1]) / 1000.0)
                    nodes_limit = 100_000
                    i += 2
                elif t == "wtime" and i + 1 < len(tokens):
                    wtime_ms = int(tokens[i + 1])
                    i += 2
                elif t == "btime" and i + 1 < len(tokens):
                    btime_ms = int(tokens[i + 1])
                    i += 2
                elif t == "winc" and i + 1 < len(tokens):
                    winc_ms = int(tokens[i + 1])
                    i += 2
                elif t == "binc" and i + 1 < len(tokens):
                    binc_ms = int(tokens[i + 1])
                    i += 2
                elif t == "movestogo" and i + 1 < len(tokens):
                    movestogo = max(1, int(tokens[i + 1]))
                    i += 2
                elif t == "depth" and i + 1 < len(tokens):
                    depth_req = max(1, int(tokens[i + 1]))
                    nodes_limit = max(1, min(20_000, int(32 * (1.6 ** min(depth_req, 12)))))
                    i += 2
                elif t == "infinite":
                    nodes_limit = 50_000
                    i += 1
                else:
                    i += 1

            if movetime_sec is None and (wtime_ms is not None or btime_ms is not None):
                rem_ms = wtime_ms if board.turn == chess.WHITE else btime_ms
                inc_ms = winc_ms if board.turn == chess.WHITE else binc_ms
                if rem_ms is not None:
                    budget_ms = max(20.0, (rem_ms / float(movestogo + 5)) + 0.6 * inc_ms - 15.0)
                    movetime_sec = min(max(0.02, budget_ms / 1000.0), max(0.05, rem_ms * 0.4 / 1000.0))
                    nodes_limit = 100_000

            res = eng.search_position(
                board=board,
                history_boards=history,
                num_nodes=nodes_limit,
                multipv=multipv,
                movetime_sec=movetime_sec,
            )
            elapsed_ms = max(1, int(round(res["elapsed_sec"] * 1000.0)))
            for line_info in res["multipv"]:
                w_pm = int(round(line_info["wdl"][0] * 1000))
                d_pm = int(round(line_info["wdl"][1] * 1000))
                l_pm = max(0, 1000 - w_pm - d_pm)
                pv_str = " ".join(line_info["pv_uci"])
                depth_est = max(1, len(line_info["pv_uci"]))
                print(
                    f"info depth {depth_est} seldepth {depth_est} multipv {line_info['rank']} "
                    f"score cp {line_info['cp']} wdl {w_pm} {d_pm} {l_pm} "
                    f"nodes {res['nodes']} nps {res['nps']} time {elapsed_ms} pv {pv_str}",
                    flush=True,
                )
            print(f"bestmove {res['best_move_uci']}", flush=True)

        elif cmd == "stop":
            pass

        elif cmd == "quit":
            break


if __name__ == "__main__":
    run_uci_loop()
