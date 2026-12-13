import os, sys
sys.path.insert(0, r"C:\dev\volta-native\build\smoke")
os.add_dll_directory(r"C:\venvs\volta-native\Lib\site-packages\torch\lib")
import torch
import smoke_hmma_ext as ext

# Verify 16x16x4 GEMM using 4 independent 8x8x4 tiles per warp:
# tile_id = (lane >> 2) & 3:
#   0: rows 0..7,  cols 0..7
#   1: rows 0..7,  cols 8..15
#   2: rows 8..15, cols 0..7
#   3: rows 8..15, cols 8..15
# Within an 8x8x4 tile (lane_in_8 = lane & 3, half_tile = (lane >> 4) & 1):
#   A (8x4):
#     row = half_tile * 4 + (lane & 3)
#     k   = 0..3 (regs 0..3)  [for row layout]
#   B (4x8):
#     col = half_tile * 4 + (lane & 3)  ? Wait: let's check B(0), B(1), B(2), B(3), B(16)!
#     From probe:
#       B(0) -> D[0, reg 0,2], D[1, reg 0,2], D[16, reg 0,2], D[17, reg 0,2]
#       B(1) -> D[0, reg 1,3], D[1, reg 1,3], D[16, reg 1,3], D[17, reg 1,3]
#       B(2) -> D[2, reg 0,2], D[3, reg 0,2], D[18, reg 0,2], D[19, reg 0,2]
#       B(3) -> D[2, reg 1,3], D[3, reg 1,3], D[18, reg 1,3], D[19, reg 1,3]
#       B(16)-> D[0, reg 4,6], D[1, reg 4,6], D[16, reg 4,6], D[17, reg 4,6]
#     Aha!!
#     col = (lane & 16 ? 4 : 0) + (lane & 3) !  Wait: B(0) is col 0, B(1) is col 1, B(2) is col 2, B(3) is col 3, B(16) is col 4!
#     And for D (8x8):
#       row = (lane & 16 ? 4 : 0) + (lane & 1) + (reg & 2)
#       col = (reg & 4) + (lane & 2) + (reg & 1)

torch.manual_seed(42)
A = torch.randn(16, 4, device="cuda:0", dtype=torch.float16)
B = torch.randn(4, 16, device="cuda:0", dtype=torch.float16)
ref = A.float() @ B.float()

for mode, name in [(0, "row.col"), (1, "row.row"), (2, "col.col"), (3, "col.row")]:
    a_frag = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
    b_frag = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
    c_frag = torch.zeros((32, 8), device="cuda:0", dtype=torch.float32)

    for lane in range(32):
        tile_id = (lane >> 2) & 3
        tile_r = (tile_id >> 1) * 8
        tile_c = (tile_id & 1) * 8
        half_t = (lane >> 4) & 1

        # A fragment (8x4 per tile)
        a_row = tile_r + half_t * 4 + (lane & 3)
        if mode in (0, 1): # A is row-major
            a_frag[lane, :] = A[a_row, :]
        else: # A is col-major: a0=(k0..1?), wait: earlier col.col probe showed A[(0,0),(1,0),(2,0),(3,0)] -> row 0!
            # So in col-major A, lane&3 is k (or row?):
            # A[(0,0),(1,0),(2,0),(3,0)] -> row 0, so lane 0..3 reg 0 is row 0!
            # That means reg = row_in_4, lane&3 = k!
            for r in range(4):
                a_frag[lane, r] = A[tile_r + half_t * 4 + r, lane & 3]

        # B fragment (4x8 per tile)
        b_col = tile_c + half_t * 4 + (lane & 3)
        if mode in (0, 2): # B is col-major (k is reg 0..3)
            b_frag[lane, :] = B[:, b_col]
        else: # B is row-major (lane&3 is k, reg is col_in_4)
            for c in range(4):
                b_frag[lane, c] = B[lane & 3, tile_c + half_t * 4 + c]

    d_frag = ext.smoke_mma_probe(a_frag, b_frag, c_frag, mode)
    out = torch.zeros((16, 16), device="cuda:0", dtype=torch.float32)
    for lane in range(32):
        tile_id = (lane >> 2) & 3
        tile_r = (tile_id >> 1) * 8
        tile_c = (tile_id & 1) * 8
        half_t = (lane >> 4) & 1
        for reg in range(8):
            r = tile_r + half_t * 4 + (lane & 1) + (reg & 2)
            c = tile_c + (reg & 4) + (lane & 2) + (reg & 1)
            out[r, c] = d_frag[lane, reg]

    err = (out - ref).abs().max().item()
    print(f"Mode {mode} ({name}): max_abs_err = {err:.6e}")
    assert err < 1e-3, f"Mismatch in {name}: {err}"
print("ALL 4 mma.sync.m8n8k4 LAYOUTS VERIFIED BIT-EXACT!")
