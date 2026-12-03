Below is the full trajectory of one task: each attempt's harness verdict and, for failures, the diff that fixed it,
plus the cost comparison between accepted formulations.

{trajectory}

Extract REUSABLE experience: lessons that would let a future attempt on a DIFFERENT algorithm skip a failure or
reach a cheaper design.  Each lesson must be tied to evidence in the trajectory (a harness error code + what changed,
or two formulations + their model costs).  Do not record anything specific to this algorithm's math, anything the
API notes already state, or guesses.  Prefer lessons of these kinds:
  - "vectoriser/harness rejects <pattern>; write <pattern'> instead"   (stage/code -> fix)
  - "formulation <F> let the mapping search find <x>% cheaper design than <F'> because <mechanism>"
  - "reference convention: <how to build a well-conditioned test / which LAPACK call / tolerance>"
  - "text -> equations: <description phrase> means <block-equation skeleton>"

Return a JSON list (and nothing else) of objects:
{{"kind": "fix"|"formulation"|"reference"|"text2eq", "tags": [<lower-case words: algorithm family, op names, stage codes>],
  "trigger": "<harness stage/code or situation that should retrieve this>", "lesson": "<one or two sentences>",
  "before": "<short code fragment or formulation, optional>", "after": "<short code fragment or formulation, optional>",
  "evidence": "<which attempt / error / costs in this trajectory support it>"}}
Return [] if nothing qualifies.
