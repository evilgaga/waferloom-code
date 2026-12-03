import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, "..", ".."))
"""IR point (circulation GEMM) -> SpaDA kernel (.sptl).  SpaDA constraints honoured: within a
phase every PE belongs to exactly one compute block, so PEs are grouped by their
(row send, row recv, col send, col recv) stream classes; each class must be a strided rectangle."""
import sys
sys.path.insert(0, _ROOT); sys.path.insert(0, _ROOT + "/compiler")
import schedule_v4 as S4
from ir_point import IRPoint


def ring_moves(place):
    """physical index -> (dx to ring-next, dx from ring-prev)"""
    n = len(place)
    inv = {place[r]: r for r in range(n)}
    mv = {}
    for x in range(n):
        r = inv[x]
        mv[x] = (place[(r + 1) % n] - x, x - place[(r - 1) % n])
    return mv


def strided_range(xs):
    xs = sorted(xs)
    if len(xs) == 1: return f"{xs[0]}"
    step = xs[1] - xs[0]
    assert all(xs[k + 1] - xs[k] == step for k in range(len(xs) - 1)), xs
    return f"{xs[0]}:{xs[-1] + 1}:{step}" if step != 1 else f"{xs[0]}:{xs[-1] + 1}"


def emit(pt: IRPoint) -> str:
    N = pt.h; assert pt.h == pt.w
    place = S4.interleave(N) if pt.params.get("placement", "interleave") == "interleave" else S4.identity(N)
    mv = ring_moves(place)
    # stream classes: by signed offset of the move; name by offset
    offsets = sorted({d for x in mv for d in (mv[x][0], mv[x][1])})
    def sname(axis, d): return f"{axis}{'P' if d > 0 else 'M'}{abs(d)}"
    def hops(axis, d):
        unit = (1 if d > 0 else -1, 0) if axis == "row" else (0, 1 if d > 0 else -1)
        return "[" + ", ".join(f"({unit[0]}, {unit[1]})" for _ in range(abs(d))) + "]"
    chan = {}
    for axis in ("row", "col"):
        for d in offsets:
            chan[(axis, d)] = len(chan)
    def dataflow():
        lines = ["            dataflow i16 i, i16 j in [0:N, 0:N] {"]
        for axis in ("row", "col"):
            for d in offsets:
                rs = f"relative_stream({d}, 0)" if axis == "row" else f"relative_stream(0, {d})"
                lines.append(f"                stream<f32, BB> {sname(axis, d)} = {rs} {{ hops = {hops(axis, d)}, channel = {chan[(axis, d)]} }}")
        lines.append("            }")
        return "\n".join(lines)
    # PE classes
    classes = {}
    for x in range(N):
        classes.setdefault(mv[x], []).append(x)
    def compute_blocks(src, dst, gemm_buf, send, recv):
        out = []
        for (sx, rx), xs in classes.items():
            for (sy, ry), ys in classes.items():
                body = []
                # non-blocking idiom (SpaDA's own stencil lowering): post the receives, post the sends,
                # compute, then await all -- a symmetric blocking `await send` on every PE deadlocks
                # once the in-flight volume exceeds the fabric buffering (seen on the SDK run)
                if recv:
                    body.append(f"completion rA = receive({dst}A, {sname('row', rx)})")
                    body.append(f"completion rB = receive({dst}B, {sname('col', ry)})")
                if send:
                    body.append(f"completion sA = send({src}A, {sname('row', sx)})")
                    body.append(f"completion sB = send({src}B, {sname('col', sy)})")
                if gemm_buf is not None:
                    body.append(f"for i16 r, i16 t, i16 c in [0:B, 0:B, 0:B] {{\n                    C[r, c] = C[r, c] + {gemm_buf}A[r, t] * {gemm_buf}B[t, c]\n                }}")
                if recv:
                    body += ["await rA", "await rB"]
                if send:
                    body += ["await sA", "await sB"]
                out.append(f"            compute i16 i, i16 j in [{strided_range(xs)}, {strided_range(ys)}] {{\n                " + "\n                ".join(body) + "\n            }")
        return "\n".join(out)
    steps = N
    phases = []
    for s in range(steps):
        cur, nxt = ("buf0", "buf1") if s % 2 == 0 else ("buf1", "buf0")
        if s + 1 < steps:
            phases.append("    phase {\n" + dataflow() + "\n" + compute_blocks(cur, nxt, cur, True, True) + "\n    }")
        else:
            phases.append("    phase {\n" + compute_blocks(cur, nxt, cur, False, False) + "\n" + "    }")
    hdr = f'''/**
 * Generated from IR point: {pt.family} {pt.h}x{pt.w} placement={pt.params.get("placement")} tile B x B.
 * Stationary-C compute-shift GEMM: ring placement {place} on both axes.
 **/
kernel @meshgemm<N, B, BB>(stream<f32, BB>[N, N] readonly inA,
                           stream<f32, BB>[N, N] readonly inB,
                           stream<f32, BB>[N, N] writeonly outC) {{
    place i16 i, i16 j in [0:N, 0:N] {{
        f32[B, B] buf0A
        f32[B, B] buf1A
        f32[B, B] buf0B
        f32[B, B] buf1B
        f32[B, B] C
    }}
    phase {{
        compute i16 i, i16 j in [0:N, 0:N] {{
            await receive(buf0A, inA[i, j])
            await receive(buf0B, inB[i, j])
            for i16 r, i16 c in [0:B, 0:B] {{
                C[r, c] = 0.0
            }}
        }}
    }}
'''
    tail = '''    phase {
        compute i16 i, i16 j in [0:N, 0:N] {
            await send(C, outC[i, j])
        }
    }
}
'''
    return hdr + "\n".join(phases) + "\n" + tail


if __name__ == "__main__":
    pt = IRPoint("circulation", 8, 8, {"m": 64, "k": 64, "n": 64, "placement": "interleave"})
    open("meshgemm_8x8.sptl", "w").write(emit(pt))
    print("written meshgemm_8x8.sptl")
