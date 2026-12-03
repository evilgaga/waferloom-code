"""IR -> SpaDA for (a) the 3D local-layer GEMM with cross-layer reduce-scatter and (b) the
block-cyclic TRSM (dataflow schedule), both 8x8.  SpaDA coordinates: i = column (x), j = row (y)."""

def gen_3d(N=8, B=16):
    """c = 2x2 interleaved layers on an N x N grid: layer (lc, lr) = (x mod 2, y mod 2); tile B x B,
    k-slab B.  C tile kept as four quarter arrays Q00 Q01 Q10 Q11 (B/2 x B each... here rows split
    twice: halves H0 = rows [0:B/2), H1 = rows [B/2:B), each half split again into quarters)."""
    H = B // 2; Q = B // 4
    s = f'''/** 3D local layers (c = 2x2, interleaved) + cross-layer reduce-scatter, generated from the IR point **/
kernel @gemm3d<N, B, BB>(stream<f32, BB>[N, N] readonly inA, stream<f32, BB>[N, N] readonly inB,
                         stream<f32, {Q*B}>[N, N] writeonly outC) {{
    place i16 i, i16 j in [0:N, 0:N] {{
        f32[B, B] A
        f32[B, B] Bm
        f32[{Q}, B] Q00
        f32[{Q}, B] Q01
        f32[{Q}, B] Q10
        f32[{Q}, B] Q11
        f32[{Q}, B] T0
        f32[{Q}, B] T1
    }}
    phase {{
        compute i16 i, i16 j in [0:N, 0:N] {{
            await receive(A, inA[i, j])
            await receive(Bm, inB[i, j])
            for i16 r, i16 c in [0:{Q}, 0:B] {{
                Q00[r, c] = 0.0
                Q01[r, c] = 0.0
                Q10[r, c] = 0.0
                Q11[r, c] = 0.0
            }}
            for i16 r, i16 t, i16 c in [0:{Q}, 0:B, 0:B] {{
                Q00[r, c] = Q00[r, c] + A[r, t] * Bm[t, c]
                Q01[r, c] = Q01[r, c] + A[r + {Q}, t] * Bm[t, c]
                Q10[r, c] = Q10[r, c] + A[r + {2*Q}, t] * Bm[t, c]
                Q11[r, c] = Q11[r, c] + A[r + {3*Q}, t] * Bm[t, c]
            }}
        }}
    }}
    // row phase: partner is x^1 (interleaved layers): even x keeps the top half (Q00,Q01) and sends
    // the bottom half east; odd x keeps the bottom half and sends the top half west
    phase {{
        dataflow i16 i, i16 j in [0:N, 0:N] {{
            stream<f32, {Q*B}> east0 = relative_stream(1, 0) {{ hops = [(1, 0)], channel = 0 }}
            stream<f32, {Q*B}> east1 = relative_stream(1, 0) {{ hops = [(1, 0)], channel = 1 }}
            stream<f32, {Q*B}> west0 = relative_stream(-1, 0) {{ hops = [(-1, 0)], channel = 2 }}
            stream<f32, {Q*B}> west1 = relative_stream(-1, 0) {{ hops = [(-1, 0)], channel = 3 }}
        }}
        compute i16 i, i16 j in [0:N:2, 0:N] {{
            completion r0 = receive(T0, west0)
            completion r1 = receive(T1, west1)
            completion s0 = send(Q10, east0)
            completion s1 = send(Q11, east1)
            await r0
            await r1
            await s0
            await s1
            for i16 r, i16 c in [0:{Q}, 0:B] {{
                Q00[r, c] = Q00[r, c] + T0[r, c]
                Q01[r, c] = Q01[r, c] + T1[r, c]
            }}
        }}
        compute i16 i, i16 j in [1:N:2, 0:N] {{
            completion r0 = receive(T0, east0)
            completion r1 = receive(T1, east1)
            completion s0 = send(Q00, west0)
            completion s1 = send(Q01, west1)
            await r0
            await r1
            await s0
            await s1
            for i16 r, i16 c in [0:{Q}, 0:B] {{
                Q10[r, c] = Q10[r, c] + T0[r, c]
                Q11[r, c] = Q11[r, c] + T1[r, c]
            }}
        }}
    }}
    // column phase: partner y^1; even y keeps the first quarter of its half, odd y the second
    phase {{
        dataflow i16 i, i16 j in [0:N, 0:N] {{
            stream<f32, {Q*B}> south = relative_stream(0, 1) {{ hops = [(0, 1)], channel = 4 }}
            stream<f32, {Q*B}> north = relative_stream(0, -1) {{ hops = [(0, -1)], channel = 5 }}
        }}
        compute i16 i, i16 j in [0:N:2, 0:N:2] {{
            completion r0 = receive(T0, north)
            completion s0 = send(Q01, south)
            await r0
            await s0
            for i16 r, i16 c in [0:{Q}, 0:B] {{ Q00[r, c] = Q00[r, c] + T0[r, c] }}
            await send(Q00, outC[i, j])
        }}
        compute i16 i, i16 j in [0:N:2, 1:N:2] {{
            completion r0 = receive(T0, south)
            completion s0 = send(Q00, north)
            await r0
            await s0
            for i16 r, i16 c in [0:{Q}, 0:B] {{ Q01[r, c] = Q01[r, c] + T0[r, c] }}
            await send(Q01, outC[i, j])
        }}
        compute i16 i, i16 j in [1:N:2, 0:N:2] {{
            completion r0 = receive(T0, north)
            completion s0 = send(Q11, south)
            await r0
            await s0
            for i16 r, i16 c in [0:{Q}, 0:B] {{ Q10[r, c] = Q10[r, c] + T0[r, c] }}
            await send(Q10, outC[i, j])
        }}
        compute i16 i, i16 j in [1:N:2, 1:N:2] {{
            completion r0 = receive(T0, south)
            completion s0 = send(Q10, north)
            await r0
            await s0
            for i16 r, i16 c in [0:{Q}, 0:B] {{ Q11[r, c] = Q11[r, c] + T0[r, c] }}
            await send(Q11, outC[i, j])
        }}
    }}
}}
'''
    return s


def gen_trsm(N=8, B=8):
    """block-cyclic TRSM, nb = N: PE (x, y) holds L[y, x] (y >= x) and B[y, x]; stage i (unrolled)."""
    def solve_lines(Lname, Bname, Xname):
        out = []
        for r in range(B):
            out.append(f"for i16 c in [0:B] {{ {Xname}[{r}, c] = {Bname}[{r}, c] }}")
            for jj in range(r):
                out.append(f"for i16 c in [0:B] {{ {Xname}[{r}, c] = {Xname}[{r}, c] - {Lname}[{r}, {jj}] * {Xname}[{jj}, c] }}")
            out.append(f"for i16 c in [0:B] {{ {Xname}[{r}, c] = {Xname}[{r}, c] / {Lname}[{r}, {r}] }}")
        return "\n                ".join(out)
    upd = "for i16 r, i16 t, i16 c in [0:B, 0:B, 0:B] { Bm[r, c] = Bm[r, c] - {L}[r, t] * Xr[t, c] }"
    phases = []
    for i in range(N):
        p = i % 2
        east = f"stream<f32, BB> dE = relative_stream([1:{N-i}], 0) {{ hops = auto, channel = 0 }}" if i < N - 1 else ""
        west = f"stream<f32, BB> dW = relative_stream([-1:{-i-1}], 0) {{ hops = auto, channel = 1 }}" if i > 0 else ""
        sends = "\n                ".join(x for x in (("await send(L, dE)" if i < N - 1 else ""), ("await send(L, dW)" if i > 0 else "")) if x)
        rowblocks = [f"            compute i16 i, i16 j in [{i}, {i}] {{\n                {sends}\n                {solve_lines('L', 'Bm', 'X')}\n            }}"]
        if i < N - 1:
            rowblocks.append(f"            compute i16 i, i16 j in [{i+1}:{N}, {i}] {{\n                await receive(Ld, dE)\n                {solve_lines('Ld', 'Bm', 'X')}\n            }}")
        if i > 0:
            rowblocks.append(f"            compute i16 i, i16 j in [0:{i}, {i}] {{\n                await receive(Ld, dW)\n                {solve_lines('Ld', 'Bm', 'X')}\n            }}")
        phases.append("    // stage %d: L_ii multicast along row %d, then the row solves X_i* = L_ii^-1 B_i*\n    phase {\n        dataflow i16 i, i16 j in [0:N, %d] {\n            %s\n            %s\n        }\n%s\n    }" % (i, i, i, east, west, "\n".join(rowblocks)))
        if i < N - 1:
            # trailing update: X_i* multicast down each column (rows > i); L_{j,i} multicast along row j from column i
            xs = f"stream<f32, BB> xS = relative_stream(0, [1:{N-i}]) {{ hops = auto, channel = 2 }}"
            lE = f"stream<f32, BB> lE = relative_stream([1:{N-i}], 0) {{ hops = auto, channel = 0 }}" if i < N - 1 else ""
            lW = f"stream<f32, BB> lW = relative_stream([-1:{-i-1}], 0) {{ hops = auto, channel = 1 }}" if i > 0 else ""
            blocks = [f"            compute i16 i, i16 j in [0:N, {i}] {{\n                await send(X, xS)\n            }}"]
            col_i_sends = "\n                ".join(x for x in (("await send(L, lE)" if i < N - 1 else ""), ("await send(L, lW)" if i > 0 else "")) if x)
            blocks.append(f"            compute i16 i, i16 j in [{i}, {i+1}:{N}] {{\n                {col_i_sends}\n                await receive(Xr, xS)\n                {upd.replace('{L}', 'L')}\n            }}")
            blocks.append(f"            compute i16 i, i16 j in [{i+1}:{N}, {i+1}:{N}] {{\n                await receive(Lr, lE)\n                await receive(Xr, xS)\n                {upd.replace('{L}', 'Lr')}\n            }}")
            if i > 0:
                blocks.append(f"            compute i16 i, i16 j in [0:{i}, {i+1}:{N}] {{\n                await receive(Lr, lW)\n                await receive(Xr, xS)\n                {upd.replace('{L}', 'Lr')}\n            }}")
            phases.append("    phase {\n        dataflow i16 i, i16 j in [0:N, %d:%d] {\n            %s\n            %s\n            %s\n        }\n%s\n    }" % (i, N, xs, lE, lW, "\n".join(blocks)))
    return f'''/** block-cyclic TRSM L X = B (nb = N, one block per PE), generated from the dataflow schedule **/
kernel @trsm<N, B, BB>(stream<f32, 2*BB>[N, N] readonly inLB,
                       stream<f32, BB>[N, N] writeonly outX) {{
    place i16 i, i16 j in [0:N, 0:N] {{
        f32[2*B, B] LB
        f32[B, B] L
        f32[B, B] Bm
        f32[B, B] X
        f32[B, B] Ld
        f32[B, B] Lr
        f32[B, B] Xr
    }}
    phase {{
        compute i16 i, i16 j in [0:N, 0:N] {{
            await receive(LB, inLB[i, j])
            for i16 r, i16 c in [0:B, 0:B] {{
                L[r, c] = LB[r, c]
                Bm[r, c] = LB[r + B, c]
            }}
        }}
    }}
{chr(10).join(phases)}
    phase {{
        compute i16 i, i16 j in [0:N, 0:N] {{
            await send(X, outX[i, j])
        }}
    }}
}}
'''


import re
def split_blocks(src, N):
    """turn every `compute i16 i, i16 j in [X, Y] { body }` into one block per PE (regions coincide trivially)"""
    def rng(t):
        t = t.strip()
        if ":" in t:
            a, b = t.split(":")[:2]; a = int(a) if a else 0; b = int(b) if b != "N" else N
            return list(range(a, b))
        return [int(t) if t != "N" else N]
    out, pos = [], 0
    for m in re.finditer(r"( *)compute i16 i, i16 j in \[([^\]]*)\] \{\n(.*?)\n\1\}", src, re.S):
        out.append(src[pos:m.start()]); pos = m.end()
        ind, ranges, body = m.group(1), m.group(2), m.group(3)
        xr, yr = ranges.split(",", 1)
        for x in rng(xr):
            for y in rng(yr):
                out.append(f"{ind}compute i16 i, i16 j in [{x}, {y}] {{\n{body}\n{ind}}}\n")
    out.append(src[pos:])
    return "".join(out)


if __name__ == "__main__":
    open("gemm3d_8x8.sptl", "w").write(gen_3d())
    open("trsm_8x8.sptl", "w").write(split_blocks(gen_trsm(), 8))
    print("written")
