import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
import fabric as F, schedule_v4 as S4
print("full 3D-family programs: colors and sub-phases from the allocator (24 colors, 4 positions, 2 reserved)")
print(f"   {'config':38s} {'colors':>6s} {'positions':>9s} {'sub-phases (inlayer, rows, cols)':>34s}")
for (h, w, c_r, c_c) in ((32, 32, 2, 2), (32, 32, 4, 4), (32, 32, 4, 8), (64, 64, 4, 4), (64, 64, 8, 8), (128, 128, 4, 8)):
    for inl in ("local", "circ"):
        for layout in ("interleaved", "blocked"):
            r = F.program_3d(h, w, c_r, c_c, inl, layout)
            tag = f"{h}x{w} c={c_r*c_c:2d} ({c_r}x{c_c}) {inl:5s} {layout:11s}"
            if r["ok"]:
                print(f"   {tag:38s} {r['colors']:6d} {r['positions']:9d} {str(r['sub_phases']):>34s}")
            else:
                print(f"   {tag:38s} {r['why']}")
