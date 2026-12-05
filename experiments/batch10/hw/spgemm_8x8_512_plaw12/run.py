"""generic host for interpreter outputs: fills every PE's store from initial_store.json, runs,
reads the stores back, compares the blocks named in expected_store.json."""
import json, argparse, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
h, w, MAXSTORE = 8, 8, 11634
init = json.load(open("initial_store.json")); expect = json.load(open("expected_store.json"))
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
S_sym = runner.get_id("store"); T_sym = runner.get_id("tsc")
runner.load(); runner.run()
DT = np.float32; MT_ = MemcpyDataType.MEMCPY_32BIT
def to_host(a): return a.ravel().view(np.uint16).astype(np.uint32) if DT == np.float16 else a.ravel()
buf = np.zeros((h, w, MAXSTORE), DT)
for key, vals in init.items():
    y, x = map(int, key.split(",")); v = np.array(vals, DT); buf[y, x, :len(v)] = v
runner.memcpy_h2d(S_sym, to_host(buf), 0, 0, w, h, MAXSTORE, streaming=False, data_type=MT_, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
out_raw = np.zeros(h * w * MAXSTORE, np.uint32 if DT == np.float16 else np.float32)
runner.memcpy_d2h(out_raw, S_sym, 0, 0, w, h, MAXSTORE, streaming=False, data_type=MT_, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
out = out_raw.astype(np.uint16).view(np.float16).astype(np.float32) if DT == np.float16 else out_raw
T = np.zeros(h * w * 3, np.uint32)
runner.memcpy_d2h(T, T_sym, 0, 0, w, h, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
out = out.reshape(h, w, MAXSTORE); T = T.reshape(h, w, 3)
np.save("store_device.npy", out)
err = 0.0
for key, blocks in expect.items():
    y, x = map(int, key.split(","))
    for name, (off, vals) in blocks.items():
        got = out[y, x, off:off + len(vals)]
        want = np.array([np.nan if v is None else v for v in vals], np.float32); m = ~np.isnan(want)   # None = don't-care
        err = max(err, float(np.abs(got[m] - want[m]).max()))
cycles = T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
print("max abs error over expected blocks:", err)
print("cycles: max", int(cycles.max()), "min", int(cycles.min()), "| model:", json.load(open("model.json")).get("predicted_cycles"))
