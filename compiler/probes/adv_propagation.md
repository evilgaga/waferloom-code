# Probe request: does one SWITCH_ADV advance EVERY router on its path?
Setup (reuse your validated 1x3 switch probe code): a 1x4 line PE0..PE3 on ONE color.
  PE0: rx RAMP -> tx EAST (sender, no positions)
  PE1: pos0 = rx WEST -> tx {EAST, RAMP};  pos1 = rx WEST -> tx {EAST}      (deliver locally only in pos0)
  PE2: pos0 = rx WEST -> tx {EAST, RAMP};  pos1 = rx WEST -> tx {EAST}
  PE3: rx WEST -> tx RAMP (sink, no positions)
Sequence: PE0 sends 8 data words, then ONE SWITCH_ADV, then 8 data words.
Readout: for PE1 and PE2, how many data words were delivered locally (16 = never advanced,
8 = advanced by the single ADV), and PE3 must receive 16.
Interpretation:
  PE1 = 8 and PE2 = 8  -> an ADV advances every router it passes (our allocator's assumption; TRSM then
                          needs O(stages) positions per PE and ~5-6 colors at 8x8, more at 16x16)
  PE1 = 8 and PE2 = 16 -> the ADV is consumed by the first switching router (selective advance; SpaDA's
                          3-color TRSM becomes plausible and our allocator should be changed to match)
A second variant worth one run: PE1 with pos1 = rx WEST -> tx {EAST, RAMP} (routing-neutral) to confirm
the ADV still reaches PE2.
