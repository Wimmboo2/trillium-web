"""Export Trillium-75M (`trillium_75m_final.pt`) to FP16 and Dynamic INT8 ONNX for Browser WebGPU / CPU.

Run on Google Colab (with `HF_TOKEN` write token set):
    python deploy/export_onnx.py --upload
"""
from __future__ import annotations

from pathlib import Path
import argparse
import os
import sys

import chess
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.model.move_map import encode_board_to_planes
from backend.model.trillium import TrilliumChessformer, TrilliumConfig


class TrilliumONNXWrapper(nn.Module):
    def __init__(self, core: TrilliumChessformer) -> None:
        super().__init__()
        self.core = core

    def forward(self, planes: torch.Tensor):
        pol, wdl, mlh = self.core(planes)
        return pol, wdl, mlh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Wimmboo2/trillium-75m")
    parser.add_argument("--weights", default="")
    parser.add_argument("--out-dir", default="/tmp/trillium_onnx")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    weights_path = args.weights
    if not weights_path or not os.path.exists(weights_path):
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(
            repo_id=args.repo_id,
            filename="trillium_75m_final.pt",
            token=token,
            local_dir=str(out_dir),
        )

    payload = torch.load(weights_path, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("config", {})
    cfg = TrilliumConfig(**cfg_dict) if isinstance(cfg_dict, dict) and cfg_dict else TrilliumConfig()
    model = TrilliumChessformer(cfg)
    state_dict = payload.get("model_state_dict", payload)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()

    wrapper = TrilliumONNXWrapper(model).eval()
    test_board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    planes_np, _ = encode_board_to_planes(test_board, [test_board], canonical=False)
    sample_x = torch.from_numpy(planes_np[None, :, :]).float()

    fp32_path = out_dir / "trillium_75m_fp32.onnx"
    torch.onnx.export(
        wrapper,
        (sample_x,),
        str(fp32_path),
        input_names=["planes"],
        output_names=["policy_logits", "wdl_logits", "mlh_pred"],
        dynamic_axes={
            "planes": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_logits": {0: "batch"},
            "mlh_pred": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"[ONNX] Exported FP32 model: {fp32_path} ({fp32_path.stat().st_size / 1e6:.1f} MB)")

    fp16_path = out_dir / "trillium_75m_fp16.onnx"
    try:
        from onnxconverter_common import float16
        import onnx

        onnx_fp32 = onnx.load(str(fp32_path))
        onnx_fp16 = float16.convert_float_to_float16(onnx_fp32, keep_io_types=True)
        onnx.save(onnx_fp16, str(fp16_path))
        print(f"[ONNX] Exported FP16 model: {fp16_path} ({fp16_path.stat().st_size / 1e6:.1f} MB)")
    except ImportError:
        print("[ONNX] Install onnxconverter-common to generate FP16 variant.")

    int8_path = out_dir / "trillium_75m_int8.onnx"
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        print(f"[ONNX] Exported INT8 model: {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)")
    except ImportError:
        print("[ONNX] Install onnxruntime to generate dynamic INT8 variant.")

    # Verify numerical parity vs PyTorch
    try:
        import onnxruntime as ort

        with torch.no_grad():
            pt_pol, pt_wdl, pt_mlh = wrapper(sample_x)
        check_path = int8_path if int8_path.exists() else fp32_path
        sess = ort.InferenceSession(str(check_path), providers=["CPUExecutionProvider"])
        ort_pol, ort_wdl, ort_mlh = sess.run(None, {"planes": sample_x.numpy()})
        max_wdl_diff = float(np.max(np.abs(pt_wdl.numpy() - ort_wdl)))
        print(f"[Verify] Checked {check_path.name}: max WDL logit diff = {max_wdl_diff:.5f}")
    except ImportError:
        pass

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        for p in (int8_path, fp16_path):
            if p.exists():
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=p.name,
                    repo_id=args.repo_id,
                    repo_type="model",
                )
                print(f"[Upload] Uploaded {p.name} to {args.repo_id}")


if __name__ == "__main__":
    main()
