"""Extract DoReFa-Net W1A4 weights from ckpt/resnet_w1a4/checkpoint.t7 into
SIMD-16 Weight RAM initialization files (.mem) and bit-exact golden test
vectors for the layers.0.conv0 mini SystemVerilog prototype.

Packing convention (DoReFa W1A4 SIMD-16):
- Every quantized layer in PreAct ResNet-20 has in_ch in {16, 32, 64}.
- Each 16-bit word in Weight RAM holds 16 binary weights along C_in:
    bit c = 1  => W = +1
    bit c = 0  => W = -1
- Address layout per layer (out_ch, in_ch, kh, kw):
    addr = base + ((oc * kh * kw + ky * kw + kx) * (in_ch // 16) + cg)
- Activation RAM word width = 64 bits (16 input channels x 4-bit unsigned):
    channel c occupies bits [4*c + 3 : 4*c], value in 0..15.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


SIMD = 16
ACT_BITS = 4
ACT_MAX = (1 << ACT_BITS) - 1  # 15
BN_EPS = 1e-5


def pack_layer_weights_simd16(weight: torch.Tensor) -> tuple[list[int], float, int]:
    """Pack (out_ch, in_ch, kh, kw) float weights into SIMD-16 1-bit words."""
    out_ch, in_ch, kh, kw = weight.shape
    assert in_ch % SIMD == 0, f"in_ch={in_ch} must be a multiple of SIMD={SIMD}"

    w_np = weight.detach().cpu().numpy()
    zero_count = int(np.sum(w_np == 0.0))
    scale_e = float(np.mean(np.abs(w_np)))

    # Bit 1 => +1 (w >= 0), Bit 0 => -1 (w < 0)
    bits = (w_np >= 0.0).astype(np.uint32)
    words: list[int] = []
    c_groups = in_ch // SIMD
    for oc in range(out_ch):
        for ky in range(kh):
            for kx in range(kw):
                for cg in range(c_groups):
                    word = 0
                    for lane in range(SIMD):
                        bit = int(bits[oc, cg * SIMD + lane, ky, kx])
                        word |= (bit << lane)
                    words.append(word)
    return words, scale_e, zero_count


def compute_bn_q4_thresholds(
    scale_e: float,
    bn_weight: torch.Tensor,
    bn_bias: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
) -> tuple[list[list[int]], list[int]]:
    """Fold DoReFa scale E + BatchNorm + ReLU + 4-bit uniform quant into
    15 integer thresholds per output channel.

    In cifar_resnet.py:
        y = (E / 15) * S_int
        z = gamma * (y - mean) / sqrt(var + eps) + beta = A * S_int + B
        q_int = round(clamp(z, 0, 1) * 15) in {0..15}

    If A < 0, we store neg_sign[oc] = 1 and compare against (-S_int) instead.
    """
    gamma = bn_weight.detach().cpu().numpy()
    beta = bn_bias.detach().cpu().numpy()
    mean = bn_mean.detach().cpu().numpy()
    var = bn_var.detach().cpu().numpy()

    thresholds_all: list[list[int]] = []
    neg_signs: list[int] = []

    for oc in range(len(gamma)):
        inv_std = 1.0 / math.sqrt(float(var[oc]) + BN_EPS)
        a_coeff = float(gamma[oc]) * inv_std * (scale_e / float(ACT_MAX))
        b_coeff = float(beta[oc]) - float(gamma[oc]) * float(mean[oc]) * inv_std

        if a_coeff < 0.0:
            neg_signs.append(1)
            eff_a = -a_coeff
        else:
            neg_signs.append(0)
            eff_a = a_coeff

        ch_thresh: list[int] = []
        for k in range(1, ACT_MAX + 1):
            target_z = (k - 0.5) / float(ACT_MAX)
            if eff_a == 0.0:
                t = -32768 if b_coeff >= target_z else 32767
            else:
                t_float = (target_z - b_coeff) / eff_a
                t = int(math.ceil(t_float))
                t = max(-32768, min(32767, t))
            ch_thresh.append(t)
        thresholds_all.append(ch_thresh)

    return thresholds_all, neg_signs


def eval_thresholds(s_int: int, thresh_15: list[int], neg_sign: int) -> int:
    val = -s_int if neg_sign else s_int
    q = 0
    for t in thresh_15:
        if val >= t:
            q += 1
    return q


def bitplane_dot_simd16(w_word: int, a_lanes: np.ndarray) -> int:
    """Exact hardware identity used in dorefa_pe.sv:
        S = 2 * sum_{j=0..3} (popcount(w & a_plane[j]) << j) - sum(a_lanes)
    """
    pop_weighted = 0
    sum_a = 0
    for j in range(ACT_BITS):
        plane = 0
        for lane in range(SIMD):
            if (int(a_lanes[lane]) >> j) & 1:
                plane |= (1 << lane)
        pop_w = (w_word & plane).bit_count()
        pop_a = plane.bit_count()
        pop_weighted += pop_w << j
        sum_a += pop_a << j
    return 2 * pop_weighted - sum_a


def to_hex_signed16(val: int) -> str:
    assert -32768 <= val <= 32767, f"Signed 16-bit overflow: {val}"
    return f"{val & 0xFFFF:04x}"


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Export DAWG W1A4 Weight RAM and golden test vectors")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=repo_root / "ckpt" / "resnet_w1a4" / "checkpoint.t7",
        help="Path to PyTorch checkpoint.t7",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=repo_root / "vivado" / "mem",
        help="Output directory for .mem files and metadata",
    )
    parser.add_argument("--tile_h", type=int, default=8, help="Mini-prototype test tile height")
    parser.add_argument("--tile_w", type=int, default=8, help="Mini-prototype test tile width")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic 4-bit test activations")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sd = torch.load(args.ckpt, map_location="cpu")

    # 1. Export ALL 20 quantized layers into one unified Weight RAM image
    all_words: list[int] = []
    layer_table: list[dict] = []
    total_zeros = 0

    quant_keys = [k for k in sd.keys() if k.startswith("layers.") and k.endswith(".weight") and ("conv" in k)]
    for key in quant_keys:
        w = sd[key]
        out_ch, in_ch, kh, kw = w.shape
        base_addr = len(all_words)
        words, scale_e, zeros = pack_layer_weights_simd16(w)
        total_zeros += zeros
        all_words.extend(words)
        layer_table.append(
            {
                "name": key.replace(".weight", ""),
                "shape": [out_ch, in_ch, kh, kw],
                "base_addr": base_addr,
                "num_words": len(words),
                "scale_e": scale_e,
                "stride": 2 if (key in ("layers.3.conv0.weight", "layers.3.skip_conv.weight",
                                        "layers.6.conv0.weight", "layers.6.skip_conv.weight")) else 1,
                "padding": 0 if kh == 1 else 1,
            }
        )

    all_mem_path = args.out_dir / "all_weights_ram.mem"
    with open(all_mem_path, "w", encoding="utf-8") as f:
        for w in all_words:
            f.write(f"{w:04x}\n")

    table_path = args.out_dir / "layer_table.json"
    with open(table_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(args.ckpt),
                "simd": SIMD,
                "act_bits": ACT_BITS,
                "total_words_16b": len(all_words),
                "total_bytes": len(all_words) * 2,
                "exact_zero_weights": total_zeros,
                "layers": layer_table,
            },
            f,
            indent=2,
        )

    print(f"[+] Exported all {len(layer_table)} quantized layers -> {all_mem_path}")
    print(f"    Total Weight RAM size: {len(all_words)} x 16-bit words = {len(all_words) * 2 / 1024:.2f} KB")

    # 2. Export layers.0.conv0 specifically for the 1-2 day mini prototype
    l0_key = "layers.0.conv0.weight"
    l0_w = sd[l0_key]  # (16, 16, 3, 3)
    l0_words, l0_scale_e, _ = pack_layer_weights_simd16(l0_w)

    l0_w_path = args.out_dir / "l0_conv0_weights.mem"
    with open(l0_w_path, "w", encoding="utf-8") as f:
        for w in l0_words:
            f.write(f"{w:04x}\n")

    # Fold E + layers.0.bn1 + ReLU + Q4 into 15 thresholds per channel
    thresholds, neg_signs = compute_bn_q4_thresholds(
        l0_scale_e,
        sd["layers.0.bn1.weight"],
        sd["layers.0.bn1.bias"],
        sd["layers.0.bn1.running_mean"],
        sd["layers.0.bn1.running_var"],
    )

    thresh_path = args.out_dir / "l0_conv0_thresh.mem"
    with open(thresh_path, "w", encoding="utf-8") as f:
        for oc in range(16):
            for t in thresholds[oc]:
                f.write(f"{to_hex_signed16(t)}\n")

    # Deterministic 4-bit input feature map tile (H, W, C_in=16)
    rng = np.random.default_rng(args.seed)
    H, W, C_IN, C_OUT = args.tile_h, args.tile_w, 16, 16
    acts_int = rng.integers(0, ACT_MAX + 1, size=(H, W, C_IN), dtype=np.int32)

    # Save activations as 64-bit hex words (16 channels x 4-bit, lane 0 in LSB)
    acts_path = args.out_dir / "l0_conv0_acts.mem"
    with open(acts_path, "w", encoding="utf-8") as f:
        for y in range(H):
            for x in range(W):
                word64 = 0
                for c in range(C_IN):
                    word64 |= (int(acts_int[y, x, c]) & 0xF) << (4 * c)
                f.write(f"{word64:016x}\n")

    # Compute golden integer convolution (3x3, pad=1, stride=1) using BOTH:
    # (a) PyTorch F.conv2d on exact {-1, +1} weights
    # (b) Bit-plane AND+Popcount identity (matching dorefa_pe.sv cycle-for-cycle)
    w_pm1 = torch.where(l0_w >= 0.0, torch.ones_like(l0_w), -torch.ones_like(l0_w))
    x_torch = torch.from_numpy(acts_int.transpose(2, 0, 1)).unsqueeze(0).float()  # (1, 16, H, W)
    ref_int_torch = torch.nn.functional.conv2d(x_torch, w_pm1, padding=1, stride=1).squeeze(0).round().long().numpy()

    # Also compute PyTorch float reference for conv0 -> bn1 -> ReLU -> act_q(4-bit)
    with torch.no_grad():
        x_q = x_torch / float(ACT_MAX)
        y_conv = torch.nn.functional.conv2d(x_q, w_pm1 * l0_scale_e, padding=1, stride=1)
        bn1 = torch.nn.BatchNorm2d(16)
        bn1.weight.copy_(sd["layers.0.bn1.weight"])
        bn1.bias.copy_(sd["layers.0.bn1.bias"])
        bn1.running_mean.copy_(sd["layers.0.bn1.running_mean"])
        bn1.running_var.copy_(sd["layers.0.bn1.running_var"])
        bn1.eval()
        y_bn = torch.relu(bn1(y_conv))
        ref_q4_torch = torch.round(torch.clamp(y_bn, 0.0, 1.0) * float(ACT_MAX)).squeeze(0).long().numpy()

    golden_int_list: list[int] = []
    golden_q4_list: list[int] = []
    q4_mismatches = 0

    for y in range(H):
        for x in range(W):
            for oc in range(C_OUT):
                acc = 0
                for ky in range(3):
                    for kx in range(3):
                        iy = y + ky - 1
                        ix = x + kx - 1
                        if 0 <= iy < H and 0 <= ix < W:
                            w_word = l0_words[oc * 9 + ky * 3 + kx]
                            acc += bitplane_dot_simd16(w_word, acts_int[iy, ix])
                assert acc == int(ref_int_torch[oc, y, x]), (
                    f"Bit-plane mismatch at (y={y}, x={x}, oc={oc}): hw={acc} vs torch={ref_int_torch[oc, y, x]}"
                )
                q4_hw = eval_thresholds(acc, thresholds[oc], neg_signs[oc])
                if q4_hw != int(ref_q4_torch[oc, y, x]):
                    q4_mismatches += 1
                golden_int_list.append(acc)
                golden_q4_list.append(q4_hw)

    golden_int_path = args.out_dir / "l0_conv0_golden_int.mem"
    with open(golden_int_path, "w", encoding="utf-8") as f:
        for val in golden_int_list:
            f.write(f"{to_hex_signed16(val)}\n")

    golden_q4_path = args.out_dir / "l0_conv0_golden_q4.mem"
    with open(golden_q4_path, "w", encoding="utf-8") as f:
        for val in golden_q4_list:
            f.write(f"{val:x}\n")

    print(f"[+] Exported layers.0.conv0 mini-prototype vectors (tile {H}x{W}x16 -> 16ch):")
    print(f"    Weights    : {l0_w_path} ({len(l0_words)} words)")
    print(f"    Activations: {acts_path} ({H * W} words x 64-bit)")
    print(f"    Golden INT : {golden_int_path} ({len(golden_int_list)} exact integer sums, 0 mismatches vs PyTorch)")
    print(f"    Golden Q4  : {golden_q4_path} ({len(golden_q4_list)} 4-bit outputs, {q4_mismatches} boundary ties vs FP32)")
    print(f"    BN neg_sign: {neg_signs}")


if __name__ == "__main__":
    main()
