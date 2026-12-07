"""DAWG: Python Reference Model, Vector Generator & Simulation Checker for vivado/sv/pe.sv.

Verifies the standalone FINN-style single DoReFa W1A4 PE (pe.sv) against BOTH:
  1. Exact 0-DSP bit-plane hardware math: 2*sum(pop(w & a_plane_j) << j) - sum(a)
  2. Real PyTorch floating-point DoReFa Conv2d + BatchNorm2d + ReLU + Q4
     loaded from your trained checkpoint (ckpt/resnet_w1a4/checkpoint.t7).

Usage (from repo root c:\\pluz\\Coding\\DAWG):
  # 1) Generate test vectors & verify Python bit-plane model == PyTorch:
  python vivado/scripts/verify_pe.py --gen

  # 2) Simulate vivado/sv/pe.sv + vivado/sv/tb_pe.sv in Vivado XSim or Icarus Verilog:
  #    Icarus : iverilog -g2012 -f vivado/sv/pe.f -o pe_sim.vvp && vvp pe_sim.vvp
  #    Vivado : xvlog --sv -f vivado/sv/pe.f && xelab tb_pe -s pe_sim && xsim pe_sim -R

  # 3) Check SystemVerilog simulation output (vivado/mem/pe_sim_out.txt) vs PyTorch:
  python vivado/scripts/verify_pe.py --check

  # Or do all 3 steps automatically if iverilog or Vivado xvlog is installed:
  python vivado/scripts/verify_pe.py --run
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SIMD = 16
ACT_BITS = 4
ACT_MAX = (1 << ACT_BITS) - 1  # 15
BN_EPS = 1e-5


def pack_act_vec(a_lanes: np.ndarray) -> int:
    """Pack 16 x 4-bit unsigned activations [0..15] into a 64-bit integer."""
    assert len(a_lanes) == SIMD
    val = 0
    for c in range(SIMD):
        lane = int(a_lanes[c])
        assert 0 <= lane <= 15, f"Activation out of 4-bit range: {lane}"
        val |= (lane & 0xF) << (c * ACT_BITS)
    return val


def pack_w_vec(w_bits: np.ndarray) -> int:
    """Pack 16 x 1-bit weights (1 => +1, 0 => -1) into a 16-bit integer."""
    assert len(w_bits) == SIMD
    val = 0
    for c in range(SIMD):
        val |= (int(w_bits[c]) & 1) << c
    return val


def bitplane_dot_simd16(w_word: int, a_lanes: np.ndarray) -> int:
    """Exact 0-DSP bit-plane dot product matching vivado/sv/pe.sv."""
    pop_weighted = 0
    sum_a = 0
    for j in range(ACT_BITS):
        plane = 0
        for c in range(SIMD):
            if (int(a_lanes[c]) >> j) & 1:
                plane |= 1 << c
        pop_m = (w_word & plane).bit_count()
        pop_a = plane.bit_count()
        pop_weighted += pop_m << j
        sum_a += pop_a << j
    return 2 * pop_weighted - sum_a


def compute_bn_q4_thresholds(
    scale_e: float,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
) -> tuple[list[list[int]], list[int]]:
    """Fold DoReFa scale E + BatchNorm + ReLU + 4-bit quantization into 15 int thresholds."""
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
                t = int(math.ceil((target_z - b_coeff) / eff_a))
                t = max(-32768, min(32767, t))
            ch_thresh.append(t)
        thresholds_all.append(ch_thresh)
    return thresholds_all, neg_signs


def eval_thresholds(acc: int, thresh_15: list[int], neg_sign: int) -> int:
    val = -acc if neg_sign else acc
    return sum(1 for t in thresh_15 if val >= t)


def to_hex16_signed(val: int) -> str:
    assert -32768 <= val <= 32767, f"Signed 16-bit overflow: {val}"
    return f"{val & 0xFFFF:04x}"


def format_tap_hex(
    oc: int, neg_sign: int, acc_last: int, acc_clear: int, w_word: int, act_word: int
) -> str:
    """Pack a single tap beat into 96-bit (24-hex-char) word matching tb_pe.sv:
      [95:92] = oc
      [91:88] = {0, bn_neg_sign, acc_last, acc_clear}
      [87:80] = 0x00
      [79:64] = w_vec[15:0]
      [63:0]  = act_vec[63:0]
    """
    flags = ((neg_sign & 1) << 2) | ((acc_last & 1) << 1) | (acc_clear & 1)
    return f"{oc & 0xF:01x}{flags:01x}00{w_word & 0xFFFF:04x}{act_word & 0xFFFFFFFFFFFFFFFF:016x}"


def format_golden_hex(oc: int, q4: int, acc: int) -> str:
    """Pack expected output into 24-bit (6-hex-char) word matching tb_pe.sv."""
    return f"{oc & 0xF:01x}{q4 & 0xF:01x}{acc & 0xFFFF:04x}"


def load_l0_conv0_params(ckpt_path: Path):
    """Load real trained layers.0.conv0 + layers.0.bn1 weights from checkpoint.t7."""
    sd = torch.load(ckpt_path, map_location="cpu")
    w = sd["layers.0.conv0.weight"].detach().cpu().float()  # (16, 16, 3, 3)
    gamma = sd["layers.0.bn1.weight"].detach().cpu().float()
    beta = sd["layers.0.bn1.bias"].detach().cpu().float()
    mean = sd["layers.0.bn1.running_mean"].detach().cpu().float()
    var = sd["layers.0.bn1.running_var"].detach().cpu().float()
    return w, gamma, beta, mean, var


def generate_vectors(ckpt_path: Path, out_dir: Path, tile_size: int, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    w_float, gamma, beta, mean, var = load_l0_conv0_params(ckpt_path)
    out_ch, in_ch, kh, kw = w_float.shape
    assert (out_ch, in_ch, kh, kw) == (16, 16, 3, 3)

    w_np = w_float.numpy()
    scale_e = float(np.mean(np.abs(w_np)))
    w_bits = (w_np >= 0.0).astype(np.int32)  # 1 => +1, 0 => -1
    w_sign_float = torch.where(w_float >= 0.0, torch.ones_like(w_float), -torch.ones_like(w_float))

    thresh_all, neg_signs = compute_bn_q4_thresholds(
        scale_e, gamma.numpy(), beta.numpy(), mean.numpy(), var.numpy()
    )

    taps_hex: list[str] = []
    golden_hex: list[str] = []
    golden_meta: list[dict] = []

    # -------------------------------------------------------------------------
    # Suite A: 6 Single-Tap Corner & Boundary Cases (SF=1, clear=1, last=1)
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    corner_cases = [
        ("max_pos_240",   0, 0xFFFF, np.full(16, 15, dtype=np.int32)),
        ("max_neg_-240",  0, 0x0000, np.full(16, 15, dtype=np.int32)),
        ("zero_acts",     1, 0xA5A5, np.zeros(16, dtype=np.int32)),
        ("alt_weights",   2, 0xAAAA, np.arange(16, dtype=np.int32)),
        ("single_lane",   3, 0x0001, np.array([15] + [0] * 15, dtype=np.int32)),
        ("rand_1tap",     4, 0x5C3A, rng.integers(0, 16, size=16, dtype=np.int32)),
    ]

    for name, oc, w_word, a_lanes in corner_cases:
        act_word = pack_act_vec(a_lanes)
        # Verify bit-plane identity against naive dot product
        w_signed = np.array([1 if ((w_word >> c) & 1) else -1 for c in range(SIMD)], dtype=np.int32)
        dot_naive = int(np.dot(w_signed, a_lanes))
        dot_bp = bitplane_dot_simd16(w_word, a_lanes)
        assert dot_bp == dot_naive, f"Bit-plane mismatch on {name}: {dot_bp} vs {dot_naive}"

        q4 = eval_thresholds(dot_bp, thresh_all[oc], neg_signs[oc])
        taps_hex.append(format_tap_hex(oc, neg_signs[oc], 1, 1, w_word, act_word))
        golden_hex.append(format_golden_hex(oc, q4, dot_bp))
        golden_meta.append(
            {"suite": "corner", "name": name, "oc": oc, "acc": dot_bp, "q4": q4}
        )

    # -------------------------------------------------------------------------
    # Suite B: Real layers.0.conv0 (3x3, pad=1, 16->16) vs PyTorch Reference
    # -------------------------------------------------------------------------
    H = W = tile_size
    act_int = rng.integers(0, 16, size=(1, in_ch, H, W), dtype=np.int32)

    # Exact PyTorch DoReFa W1A4 forward pass: Conv2d -> BN1 -> ReLU -> Q4
    act_float = torch.from_numpy(act_int.astype(np.float32)) / float(ACT_MAX)
    w_quant_torch = w_sign_float * scale_e
    with torch.no_grad():
        conv_exact_int = F.conv2d(
            torch.from_numpy(act_int.astype(np.float32)), w_sign_float, padding=1
        )
        conv_out = F.conv2d(act_float, w_quant_torch, padding=1)
        bn_out = F.batch_norm(conv_out, mean, var, gamma, beta, training=False, eps=BN_EPS)
        relu_out = F.relu(bn_out)
        q4_torch = torch.round(torch.clamp(relu_out, 0.0, 1.0) * float(ACT_MAX)).to(torch.int32)

    py_vs_torch_int_err = 0
    py_vs_torch_q4_err = 0

    for y in range(H):
        for x in range(W):
            for oc in range(out_ch):
                acc_bp = 0
                for tap in range(9):
                    ky, kx = divmod(tap, 3)
                    iy, ix = y + ky - 1, x + kx - 1
                    if 0 <= iy < H and 0 <= ix < W:
                        a_lanes = act_int[0, :, iy, ix]
                    else:
                        a_lanes = np.zeros(in_ch, dtype=np.int32)

                    w_word = pack_w_vec(w_bits[oc, :, ky, kx])
                    act_word = pack_act_vec(a_lanes)
                    acc_bp += bitplane_dot_simd16(w_word, a_lanes)

                    acc_clear = 1 if tap == 0 else 0
                    acc_last = 1 if tap == 8 else 0
                    taps_hex.append(
                        format_tap_hex(oc, neg_signs[oc], acc_last, acc_clear, w_word, act_word)
                    )

                q4_bp = eval_thresholds(acc_bp, thresh_all[oc], neg_signs[oc])
                exp_int_torch = int(round(float(conv_exact_int[0, oc, y, x].item())))
                exp_q4_torch = int(q4_torch[0, oc, y, x].item())

                if acc_bp != exp_int_torch:
                    py_vs_torch_int_err += 1
                if q4_bp != exp_q4_torch:
                    py_vs_torch_q4_err += 1

                golden_hex.append(format_golden_hex(oc, q4_bp, acc_bp))
                golden_meta.append(
                    {
                        "suite": "l0_conv0",
                        "name": f"y{y}_x{x}_oc{oc}",
                        "oc": oc,
                        "acc": acc_bp,
                        "q4": q4_bp,
                        "torch_acc": exp_int_torch,
                        "torch_q4": exp_q4_torch,
                    }
                )

    # Write .mem files consumed by tb_pe.sv
    (out_dir / "pe_test_meta.mem").write_text(
        f"{len(taps_hex):08x}\n{len(golden_hex):08x}\n", encoding="utf-8"
    )
    (out_dir / "pe_test_taps.mem").write_text("\n".join(taps_hex) + "\n", encoding="utf-8")
    (out_dir / "pe_test_golden.mem").write_text("\n".join(golden_hex) + "\n", encoding="utf-8")

    thresh_lines = [
        to_hex16_signed(thresh_all[oc][k]) for oc in range(out_ch) for k in range(15)
    ]
    (out_dir / "pe_test_thresh.mem").write_text("\n".join(thresh_lines) + "\n", encoding="utf-8")

    (out_dir / "pe_test_golden.json").write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt_path),
                "tile_size": tile_size,
                "num_taps": len(taps_hex),
                "num_outs": len(golden_hex),
                "outputs": golden_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    real_cnt = H * W * out_ch
    print("================================================================")
    print("DAWG Single PE Test Vector Generation Complete")
    print(f"  Checkpoint        : {ckpt_path.name} (layers.0.conv0 + bn1)")
    print(f"  Corner cases      : {len(corner_cases)} outputs (6 taps)")
    print(f"  Real conv0 pixels : {H}x{W}x{out_ch} = {real_cnt} outputs ({real_cnt * 9} taps)")
    print(f"  Total stimulus    : {len(taps_hex)} taps -> {len(golden_hex)} expected outputs")
    print(f"  PyTorch vs 0-DSP  : INT16 errs={py_vs_torch_int_err}, Q4 errs={py_vs_torch_q4_err}")
    if py_vs_torch_int_err == 0 and py_vs_torch_q4_err == 0:
        print("  MODEL CHECK       : PASS (100% bit-exact with PyTorch!)")
    else:
        print("  MODEL CHECK       : MISMATCH DETECTED!")
        sys.exit(1)
    print(f"  Files written     : {out_dir / 'pe_test_*.mem'}")
    print("================================================================")


def check_sim_output(out_dir: Path) -> bool:
    golden_path = out_dir / "pe_test_golden.json"
    sim_path = out_dir / "pe_sim_out.txt"

    if not golden_path.exists():
        print(f"ERROR: {golden_path} not found. Run with --gen first.")
        return False
    if not sim_path.exists():
        print(f"ERROR: {sim_path} not found. Run tb_pe.sv simulation first.")
        return False

    meta = json.loads(golden_path.read_text(encoding="utf-8"))
    expected = meta["outputs"]
    num_outs = len(expected)

    passes: dict[str, dict[int, tuple[int, int, int]]] = {}
    for line in sim_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        tag, idx_s, oc_s, acc_s, q4_s = parts
        passes.setdefault(tag, {})[int(idx_s)] = (int(oc_s), int(acc_s), int(q4_s))

    print("================================================================")
    print("DAWG Single PE Simulation Verification (SV vs Python & PyTorch)")
    print("================================================================")
    all_ok = True
    for tag in ("normal", "stall"):
        if tag not in passes:
            print(f"  [FAIL] Pass '{tag}' missing from {sim_path.name}")
            all_ok = False
            continue

        got_map = passes[tag]
        acc_errs = 0
        q4_errs = 0
        missing = 0
        for idx, exp in enumerate(expected):
            if idx not in got_map:
                missing += 1
                continue
            oc_got, acc_got, q4_got = got_map[idx]
            if acc_got != exp["acc"]:
                if acc_errs < 5:
                    print(
                        f"  [{tag} ACC MISMATCH] idx={idx} ({exp['name']}): "
                        f"SV={acc_got} vs Py={exp['acc']}"
                    )
                acc_errs += 1
            if q4_got != exp["q4"]:
                if q4_errs < 5:
                    print(
                        f"  [{tag} Q4  MISMATCH] idx={idx} ({exp['name']}): "
                        f"SV={q4_got} vs Py={exp['q4']} (acc={acc_got})"
                    )
                q4_errs += 1

        ok = (missing == 0 and acc_errs == 0 and q4_errs == 0)
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"  Pass '{tag:<6}' : {len(got_map)}/{num_outs} checked | "
            f"ACC errs={acc_errs} | Q4 errs={q4_errs} | {status}"
        )

    # Print sample rows for easy visual inspection
    if "normal" in passes and passes["normal"]:
        print("\n  Sample verified outputs (SV vs Python/PyTorch):")
        print(f"  {'Case':<16} {'OC':>3} {'SV_ACC':>8} {'PY_ACC':>8} {'SV_Q4':>6} {'PY_Q4':>6} {'Match'}")
        sample_indices = list(range(min(6, num_outs))) + list(range(6, min(11, num_outs)))
        for idx in sample_indices:
            exp = expected[idx]
            _, acc_got, q4_got = passes["normal"][idx]
            m = "OK" if (acc_got == exp["acc"] and q4_got == exp["q4"]) else "DIFF"
            print(
                f"  {exp['name']:<16} {exp['oc']:>3} {acc_got:>8} {exp['acc']:>8} "
                f"{q4_got:>6} {exp['q4']:>6}  {m}"
            )

    print("----------------------------------------------------------------")
    print(
        "  FINAL VERDICT : PASS (pe.sv is 100% bit-exact with PyTorch!)"
        if all_ok
        else "  FINAL VERDICT : FAIL"
    )
    print("================================================================")
    return all_ok


def find_simulator() -> tuple[str, dict[str, str]] | None:
    """Detect Icarus Verilog or Vivado XSim on PATH or standard Windows install dirs."""
    iv = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if iv and vvp:
        return ("iverilog", {"iverilog": iv, "vvp": vvp})

    xvlog = shutil.which("xvlog")
    xelab = shutil.which("xelab")
    xsim = shutil.which("xsim")
    if xvlog and xelab and xsim:
        return ("xsim", {"xvlog": xvlog, "xelab": xelab, "xsim": xsim})

    # Check common Windows install locations
    for candidate in [
        Path("C:/iverilog/bin"),
        Path("C:/msys64/ucrt64/bin"),
        Path("C:/msys64/mingw64/bin"),
    ]:
        if (candidate / "iverilog.exe").exists() and (candidate / "vvp.exe").exists():
            return (
                "iverilog",
                {
                    "iverilog": str(candidate / "iverilog.exe"),
                    "vvp": str(candidate / "vvp.exe"),
                },
            )

    for root in [
        Path("C:/Xilinx/Vivado"),
        Path("C:/AMD/Vivado"),
        Path("D:/Xilinx/Vivado"),
        Path("D:/AMD/Vivado"),
    ]:
        if root.exists():
            for ver_dir in sorted(root.iterdir(), reverse=True):
                bin_dir = ver_dir / "bin"
                if (bin_dir / "xvlog.bat").exists():
                    return (
                        "xsim",
                        {
                            "xvlog": str(bin_dir / "xvlog.bat"),
                            "xelab": str(bin_dir / "xelab.bat"),
                            "xsim": str(bin_dir / "xsim.bat"),
                        },
                    )

    # Vivado 2025.x+ installs under C:\AMDDesignTools\<ver>\Vivado\bin
    for root in [Path("C:/AMDDesignTools"), Path("D:/AMDDesignTools")]:
        if root.exists():
            for ver_dir in sorted(root.iterdir(), reverse=True):
                bin_dir = ver_dir / "Vivado" / "bin"
                if (bin_dir / "xvlog.bat").exists():
                    return (
                        "xsim",
                        {
                            "xvlog": str(bin_dir / "xvlog.bat"),
                            "xelab": str(bin_dir / "xelab.bat"),
                            "xsim": str(bin_dir / "xsim.bat"),
                        },
                    )
    return None


def run_simulation(repo_root: Path) -> bool:
    sim = find_simulator()
    if sim is None:
        print("No SV simulator found automatically on PATH.")
        print("Run one of these from the repo root, then run --check:")
        print("  Icarus : iverilog -g2012 -f vivado/sv/pe.f -o pe_sim.vvp && vvp pe_sim.vvp")
        print("  Vivado : xvlog --sv -f vivado/sv/pe.f && xelab tb_pe -s pe_sim && xsim pe_sim -R")
        return False

    kind, bins = sim
    print(f"Detected simulator: {kind} ({bins})")
    if kind == "iverilog":
        subprocess.run(
            [bins["iverilog"], "-g2012", "-f", "vivado/sv/pe.f", "-o", "pe_sim.vvp"],
            cwd=repo_root,
            check=True,
        )
        subprocess.run([bins["vvp"], "pe_sim.vvp"], cwd=repo_root, check=True)
    else:
        subprocess.run([bins["xvlog"], "--sv", "-f", "vivado/sv/pe.f"], cwd=repo_root, check=True)
        subprocess.run([bins["xelab"], "tb_pe", "-s", "pe_sim"], cwd=repo_root, check=True)
        subprocess.run([bins["xsim"], "pe_sim", "-R"], cwd=repo_root, check=True)
    return True


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Verify standalone FINN-style DoReFa PE (pe.sv)")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=repo_root / "ckpt" / "resnet_w1a4" / "checkpoint.t7",
        help="Path to trained PyTorch checkpoint.t7",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=repo_root / "vivado" / "mem",
        help="Directory for .mem vectors and simulation logs",
    )
    parser.add_argument("--tile", type=int, default=4, help="Test tile H=W for layers.0.conv0 (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for test activations")
    parser.add_argument("--gen", action="store_true", help="Generate .mem test vectors & verify vs PyTorch")
    parser.add_argument("--check", action="store_true", help="Check vivado/mem/pe_sim_out.txt vs PyTorch")
    parser.add_argument("--run", action="store_true", help="Generate, auto-run SV simulator, and check")
    args = parser.parse_args()

    if not (args.gen or args.check or args.run):
        args.gen = True

    if args.gen or args.run:
        generate_vectors(args.ckpt, args.out_dir, args.tile, args.seed)

    if args.run:
        if not run_simulation(repo_root):
            sys.exit(2)

    if args.check or args.run:
        ok = check_sim_output(args.out_dir)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
