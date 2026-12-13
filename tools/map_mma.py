import os, sys
sys.path.insert(0, r"C:\dev\volta-native\build\smoke")
os.add_dll_directory(r"C:\venvs\volta-native\Lib\site-packages\torch\lib")
import torch
import smoke_hmma_ext as ext

# Verify exact PTX ISA mma.sync.aligned.m8n8k4 mapping for Volta:
# In Volta mma.sync.aligned.m8n8k4, a warp computes FOUR 8x8x4 tiles arranged as 16x16x4?
# Or is it TWO 16x8x4 / 8x16x4? Notice A(0,0) affects 8 entries:
# lanes [0, 2] x regs [0, 1, 4, 5]!
# Let's print the full equivalence classes of A, B, and D!

def probe_mapping(mode, name):
    print(f"=== {name} ===")
    b_all1 = torch.ones((32, 4), device="cuda:0", dtype=torch.float16)
    a_all1 = torch.ones((32, 4), device="cuda:0", dtype=torch.float16)
    c_zero = torch.zeros((32, 8), device="cuda:0", dtype=torch.float32)

    # Which D entries are affected by A(la, ra)?
    # Since B is all 1s, D[ld, rd] = sum_k A[row(ld,rd), k].
    # By setting A[la, ra] = 1, we see all D entries in row = row(la, ra)!
    # Notice two (la, ra) that affect the same D entries are either the same row (different k) or duplicate!
    # To distinguish k, we can set B[lb, rb] = 1 and A = all 1s -> D entries in col = col(lb, rb).
    # And to find exact (row, k) for A(la, ra) and (k, col) for B(lb, rb), we test A(la, ra)=1, B(lb, rb)=1!
    d_rows = {}
    for la in range(32):
        for ra in range(4):
            a = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
            a[la, ra] = 1.0
            d = ext.smoke_mma_probe(a, b_all1, c_zero, mode).cpu()
            # Since B is all 1s, each (row, k) contributes 1 to all 16 columns in that row?
            # Wait: B has 4 elements per thread = 128 elements for 16x4 (64 elements), so each B(k, col) is duplicated twice!
            # So D entries in that row will be 2.0 (or 1.0).
            nz = tuple(map(tuple, (d != 0).nonzero(as_tuple=False).tolist()))
            d_rows.setdefault(nz, []).append((la, ra))

    print(f"Distinct row sets in D: {len(d_rows)}")
    for idx, (nz, las) in enumerate(sorted(d_rows.items())[:4]):
        print(f"  RowGroup {idx}: A_coords={las} -> D_coords_sample={nz[:4]} (len={len(nz)})")

    d_cols = {}
    for lb in range(32):
        for rb in range(4):
            b = torch.zeros((32, 4), device="cuda:0", dtype=torch.float16)
            b[lb, rb] = 1.0
            d = ext.smoke_mma_probe(a_all1, b, c_zero, mode).cpu()
            nz = tuple(map(tuple, (d != 0).nonzero(as_tuple=False).tolist()))
            d_cols.setdefault(nz, []).append((lb, rb))

    print(f"Distinct col sets in D: {len(d_cols)}")
    for idx, (nz, lbs) in enumerate(sorted(d_cols.items())[:4]):
        print(f"  ColGroup {idx}: B_coords={lbs} -> D_coords_sample={nz[:4]} (len={len(nz)})")

probe_mapping(0, "row.col")
probe_mapping(1, "row.row")
probe_mapping(2, "col.col")
probe_mapping(3, "col.row")
