"""host for the role program: store (f32) + desc (i16) per PE, run, compare expected blocks"""
import json, argparse, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
h, w, STORE, DESC = 8, 8, 1664, 525
init = json.load(open("initial_store.json")); desc = json.load(open("desc_store.json")); expect = json.load(open("expected_store.json"))
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
S_sym = runner.get_id("store"); D_sym = runner.get_id("desc"); T_sym = runner.get_id("tsc")
runner.load(); runner.run()
buf = np.zeros((h, w, STORE), np.float32)
for key, vals in init.items():
    y, x = map(int, key.split(",")); v = np.array(vals, np.float32); buf[y, x, :len(v)] = v
runner.memcpy_h2d(S_sym, buf.ravel(), 0, 0, w, h, STORE, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
dbuf = np.zeros((h, w, DESC), np.int16)
for key, vals in desc.items():
    y, x = map(int, key.split(",")); v = np.array(vals, np.int16); dbuf[y, x, :len(v)] = v
runner.memcpy_h2d(D_sym, dbuf.ravel().view(np.uint16).astype(np.uint32), 0, 0, w, h, DESC, streaming=False, data_type=MemcpyDataType.MEMCPY_16BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
out = np.zeros(h * w * STORE, np.float32)
runner.memcpy_d2h(out, S_sym, 0, 0, w, h, STORE, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
T = np.zeros(h * w * 5, np.uint32)
runner.memcpy_d2h(T, T_sym, 0, 0, w, h, 5, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
out = out.reshape(h, w, STORE); T = T.reshape(h, w, 5)
np.save("store_device.npy", out)
err = 0.0
for key, blocks in expect.items():
    y, x = map(int, key.split(","))
    for name, (off, vals) in blocks.items():
        got = out[y, x, off:off + len(vals)]; want = np.array(vals, np.float32)
        err = max(err, float(np.abs(got - want).max()))
cycles = T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
print("max abs error over expected blocks:", err)
print("cycles: max", int(cycles.max()), "min", int(cycles.min()), "| model:", json.load(open("model.json")).get("predicted_cycles"))
if T.shape[2] >= 5 and T[:, :, 3].max() > 0:
    ops, proto = T[:, :, 3].astype(np.int64), T[:, :, 4].astype(np.int64); idle = cycles.astype(np.int64) - ops - proto
    print("profile per PE (cycles): ops max", int(ops.max()), "mean", int(ops.mean()), "| protocol (desc parse / post / dispatch) max", int(proto.max()), "mean", int(proto.mean()), "| idle (waiting) max", int(idle.max()), "mean", int(idle.mean()))
