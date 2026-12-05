# python mirror of pe.csl (generated from the same AST): run_pe(px, py, store, desc, fabric)
import numpy as np
H, W, NB, NBC, BB, RH, RW = 8, 8, 16, 16, 64, 2, 2
SLOT_BASE, NSLOTS = 512, 10
SBUF_ROW, SBUF_COL, MAX_Q, QBASE = 1152, 1280, 6, 2
SCRATCH = SLOT_BASE + 8 * BB      # drains land here; several may be in flight at once (nothing reads it)
PREFETCH = True
BARRIER = False
HOOK = None          # check_role sets it: HOOK(kind, *args) -- "read"/"write" (off, words) of this PE's store by its program,
                     # "send_src" (regions, out bit) when a send starts reading, so the driver can detect DMA races
KERNELS = ["chol", "trsmrt", "gemm", "syrk"]
def imax(a, b): return a if a > b else b
def imin(a, b): return a if a < b else b
def own_off(nm, i, j, px, py):
    if nm == 0: return (0 + (((i) // H) * 2 + ((j) // W)) * BB)
    if nm == 1: return (256 + (((i) // H) * 2 + ((j) // W)) * BB)
    raise KeyError(nm)

def run_pe(px, py, store, desc, fabric, kernels):
    """generator of fabric events, the same state machine as pe.csl advance_fn():
         ("post_recv", l, s, color, off)   a receive posted (data lands at the wait)
         ("send", l, s, color, data)
         ("wait", l, s)                    WAIT-all of sub-step (l, s): the driver delivers the posted receives
         ("done",)"""
    dp = 0; L = desc[dp]; dp += 1
    def tile_dispatch(kid, a2, a3, a4):
        K = kernels[KERNELS[kid]]; offs = [a2, a3, a4][:len(K.args())]
        if HOOK:
            for o in offs: HOOK("read", o, BB)
            HOOK("write", offs[0], BB)
        arrays = {arr: store[o:o + BB].reshape(K.shapes[q]) for q, (arr, o) in enumerate(zip(K.args(), offs))}
        import tilegen; tilegen.interpret(K, arrays)
        for arr, o in zip(K.args(), offs): store[o:o + BB] = arrays[arr].ravel()
    st = dict(dp=dp, l=0, rec_base=0, nkeep=0, nsub=0, sub=0, nrecv=0, nsend=0, ops_rec_base=0, ops_nkeep=0)
    def slot_off(nm, i, j):
        for r in range(st["ops_nkeep"]):
            p = st["ops_rec_base"] + 4 * r
            if desc[p] == nm and desc[p + 1] == i and desc[p + 2] == j: return SLOT_BASE + desc[p + 3] * BB   # (the read itself is reported by tile_dispatch)
        raise AssertionError(f"PE {(py, px)} level {st['l']}: no slot for block ({nm}, {i}, {j})")
    def begin_level():
        dp = st["dp"]; st["nkeep"] = desc[dp]; dp += 1; st["rec_base"] = dp; dp += 4 * st["nkeep"]
        st["nsub"] = desc[dp]; dp += 1; st["sub"] = 0; st["dp"] = dp
    def read_sub_header():
        dp = st["dp"]; st["pre"], st["wmask"], st["nrecv"], st["nsend"] = desc[dp:dp + 4]; st["dp"] = dp + 4
    def post_recvs():
        dp = st["dp"]; ev = []
        for k in range(st["nrecv"]):
            color, unit, nblk, q = desc[dp:dp + 4]; dp += 4
            ev.append(("post_recv", st["l"], st["sub"], color, SLOT_BASE + unit * BB, nblk * BB, 1 << (q - QBASE)))
        st["dp"] = dp; return ev
    def post_sends():
        dp = st["dp"]; ev = []
        for k in range(st["nsend"]):
            color, nblk, ut = desc[dp:dp + 3]; dp += 3; parts = []; regions = []
            buf = SBUF_ROW if color < W else SBUF_COL
            for t in range(nblk):
                kind, nm, i, j, u = desc[dp:dp + 5]; dp += 5
                off = own_off(nm, i, j, px, py) if kind == 0 else SLOT_BASE + u * BB
                if HOOK: HOOK("read", off, BB)
                if nblk > 1 and HOOK: HOOK("write", buf + t * BB, BB)          # @fmovs assembly into the send buffer
                parts.append(store[off:off + BB].copy()); regions.append((off, BB) if nblk == 1 else (buf + t * BB, BB))
            out_bit = 1 << MAX_Q if color < W else 1 << (MAX_Q + 1)
            if HOOK: HOOK("send_src", regions, out_bit)
            ev.append(("send", st["l"], st["sub"], color, np.concatenate(parts)))
        st["dp"] = dp; return ev
    def ops_of_level(LEV):
        o0_1 = 0
        k = 0
        t = LEV - (0)
        if t >= 0 and t % 3 == 0:
            k = t // 3
            if 0 <= k and k < NB:
                if ((k) % H == py and (k) % W == px):
                    if ((k) % H == py and (k) % W == px):
                        o0_1 = (0 + (((k) // H) * 2 + ((k) // W)) * BB)
                    else:
                        o0_1 = slot_off(0, k, k)
                    tile_dispatch(0, (256 + (((k) // H) * 2 + ((k) // W)) * BB), o0_1, 0)
        o1_1 = 0
        o1_2 = 0
        k = 0
        t = LEV - (1)
        if t >= 0 and t % 3 == 0:
            k = t // 3
            if 0 <= k and k < NB:
                for i in range((k + 1) + ((py + H * (NB + 2) - (0) - (k + 1)) % H), NB, H):
                    if ((i) % H == py and (k) % W == px):
                        if ((k) % H == py and (k) % W == px):
                            o1_1 = (256 + (((k) // H) * 2 + ((k) // W)) * BB)
                        else:
                            o1_1 = slot_off(1, k, k)
                        if ((i) % H == py and (k) % W == px):
                            o1_2 = (0 + (((i) // H) * 2 + ((k) // W)) * BB)
                        else:
                            o1_2 = slot_off(0, i, k)
                        tile_dispatch(1, (256 + (((i) // H) * 2 + ((k) // W)) * BB), o1_1, o1_2)
        o2_1 = 0
        o2_2 = 0
        k = 0
        t = LEV - (2)
        if t >= 0 and t % 3 == 0:
            k = t // 3
            if 0 <= k and k < NB:
                for i in range((k + 1) + ((py + H * (NB + 2) - (0) - (k + 1)) % H), NB, H):
                    for j in range((k + 1) + ((px + W * (NB + 2) - (0) - (k + 1)) % W), i, W):
                        if ((i) % H == py and (j) % W == px):
                            if ((i) % H == py and (k) % W == px):
                                o2_1 = (256 + (((i) // H) * 2 + ((k) // W)) * BB)
                            else:
                                o2_1 = slot_off(1, i, k)
                            if ((j) % H == py and (k) % W == px):
                                o2_2 = (256 + (((j) // H) * 2 + ((k) // W)) * BB)
                            else:
                                o2_2 = slot_off(1, j, k)
                            tile_dispatch(2, (0 + (((i) // H) * 2 + ((j) // W)) * BB), o2_1, o2_2)
        o3_1 = 0
        o3_2 = 0
        k = 0
        t = LEV - (2)
        if t >= 0 and t % 3 == 0:
            k = t // 3
            if 0 <= k and k < NB:
                for i in range((k + 1) + ((py + H * (NB + 2) - (0) - (k + 1)) % H), NB, H):
                    if ((i) % H == py and (i) % W == px):
                        if ((i) % H == py and (k) % W == px):
                            o3_1 = (256 + (((i) // H) * 2 + ((k) // W)) * BB)
                        else:
                            o3_1 = slot_off(1, i, k)
                        if ((i) % H == py and (k) % W == px):
                            o3_2 = (256 + (((i) // H) * 2 + ((k) // W)) * BB)
                        else:
                            o3_2 = slot_off(1, i, k)
                        tile_dispatch(3, (0 + (((i) // H) * 2 + ((i) // W)) * BB), o3_1, o3_2)
    begin_level(); prefetched = False; hdr_read = False
    while True:
        if st["sub"] == st["nsub"]:
            st["ops_rec_base"], st["ops_nkeep"] = st["rec_base"], st["nkeep"]
            lvl = st["l"]
            if lvl + 1 == L: ops_of_level(lvl); break
            begin_level(); st["l"] += 1                       # header of level l + 1 (events are tagged with it)
            if PREFETCH and st["nsub"] > 0:
                read_sub_header(); hdr_read = True
                if st["pre"]: yield ("prewait", st["l"], st["sub"], st["pre"])
                for e in post_recvs(): yield e
                prefetched = True
            ops_of_level(lvl)
        if st["sub"] < st["nsub"]:
            if not hdr_read: read_sub_header()
            if not prefetched:
                if st["pre"]: yield ("prewait", st["l"], st["sub"], st["pre"])     # drains whose queues this sub-step rebinds
                for e in post_recvs(): yield e
            prefetched = False; hdr_read = False
            for e in post_sends(): yield e
            yield ("wait", st["l"], st["sub"], st["wmask"] if not BARRIER else -1); st["sub"] += 1
    yield ("done",)
