import numpy as np
from pynq import Overlay, allocate

# Load bitstream 
# both bitstream and hwh files must be in the same dir 
ol = Overlay("dma_loopback.bit")
dma = ol.axi_dma_0

# Allocate physically contiguous DDR4 buffers for DMA
in_buf  = allocate(shape=(16,), dtype=np.uint32)
out_buf = allocate(shape=(16,), dtype=np.uint32)
in_buf[:] = np.arange(16, dtype=np.uint32)

# Start receive FIRST, then send (PS DDR4 -> FPGA FIFO -> PS DDR4)
dma.recvchannel.transfer(out_buf)
dma.sendchannel.transfer(in_buf)
dma.sendchannel.wait()
dma.recvchannel.wait()

print("Sent    :", list(in_buf))
print("Received:", list(out_buf))
print("MATCH?  :", np.array_equal(in_buf, out_buf))

#free contiguous DMA buffers
in_buf.freebuffer()
out_buf.freebuffer()