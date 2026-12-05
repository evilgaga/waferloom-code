# role program chol cyclic nb=16 b=8 8x8

one pe.csl for all PEs (params px, py); desc = per-level descriptor (570 i16 words max); store 1408 f32 words.
`bash build.sh` builds and runs; `python compiler/check_role.py DIR` executes pe_role.py (the python print of the same program) against expected_store.json.
