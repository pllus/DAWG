"""KV260 Stage 1 Mini-Project: PS <-> PL AXI-DMA Loopback Test (PYNQ).
"""

import time
from pathlib import Path
import numpy as np
from pynq import Overlay, allocate


def main() -> None:
    here = Path(__file__).resolve().parent
    bit_path = here / "dma_loopback.bit"
    hwh_path = here / "dma_loopback.hwh"

    assert bit_path.exists(), f"Missing bitstream: {bit_path}"
    assert hwh_path.exists(), f"Missing hardware handoff: {hwh_path}"

    print(f"Loading overlay: {bit_path.name} ...")
    ol = Overlay(str(bit_path))
    dma = ol.axi_dma_0

    n = 16
    in_buf = allocate(shape=(n,), dtype=np.uint32)
    out_buf = allocate(shape=(n,), dtype=np.uint32)

    in_buf[:] = np.arange(n, dtype=np.uint32)
    out_buf[:] = 0  # Ensure output starts at all zeros

    t0 = time.perf_counter()
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.transfer(in_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()
    dt_us = (time.perf_counter() - t0) * 1e6

    match = bool(np.array_equal(in_buf, out_buf))
    print(f"Sent    : {list(in_buf)}")
    print(f"Received: {list(out_buf)}")
    print(f"Elapsed : {dt_us:.1f} us")
    print(f"MATCH?  : {match}")

    in_buf.freebuffer()
    out_buf.freebuffer()

    if not match:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
