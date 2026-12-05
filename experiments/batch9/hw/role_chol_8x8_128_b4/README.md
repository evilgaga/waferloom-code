# role program chol cyclic nb=32 b=4 8x8

one pe.csl for all PEs (params px, py); desc = per-level descriptor (1450 i16 words max); store 960 f32 words.
`bash build.sh` builds and runs; `python compiler/check_role.py DIR` executes pe_role.py (the python print of the same program) against expected_store.json.
