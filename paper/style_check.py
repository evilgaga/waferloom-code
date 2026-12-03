"""Mechanical part of paper/STYLE.md: run on a .tex before delivering a section.
   python paper/style_check.py paper/sec4_frontends.tex
Reports dashes, colons inside prose, subordinate-clause words, negations, multi-digit numbers, and symbols ($..$)
whose first use has no parenthesis or defining sentence nearby (heuristic: no '(' within the same sentence).
The structural rules (overview, parts, summary; define the object first; reviewer's angle) are checked by reading."""
import re, sys
TERMS = ["home", "closure", "extractor", "lowering", "carrier", "package", "e-class", "member", "lean", "calib2", "SEG",
         "block DAG with homes", "level", "segment", "ring", "role carrier", "unrolled carrier", "placement family",
         "tile kernel", "cut point", "partial", "frame", "ghost ring", "halo", "phase", "e-graph", "identity"]
defined = set()           # terms whose defining use (\term{...}) appeared in an earlier file or earlier in this file
for f in sys.argv[1:]:
    t = open(f).read(); t = re.sub(r'%.*', '', t)
    prose = re.sub(r'\\begin\{(table|figure\*?)\}.*?\\end\{\1\}', '', t, flags=re.S)
    prose = re.sub(r'\\(ref|label|cite)\{[^}]*\}', '', prose)
    checks = {"dash": r' -- |---', "colon in prose": r'[a-z\)]: [a-z]', "subordinate": r'\b(which|while|although|whereas|since|because)\b',
              "negation": r'\b(not|no|never|cannot)\b', "number": r'\b\d{2,}\b', "selling words": r'\b(theoretical|measured|real)\b'}
    print(f"== {f}: {len(re.findall(r'[A-Za-z]+', prose))} words")
    for k, rx in checks.items():
        hits = [m.group(0) for m in re.finditer(rx, prose)]
        print(f"  {k:16s} {len(hits):3d}  {hits[:8]}")
    seen = set()
    for sent in re.split(r'(?<=[.!?])\s+', prose):
        for sym in re.findall(r'\$([^$]+)\$', sent):
            key = re.sub(r'[{}\\_^ ]', '', sym)[:6]
            if key in seen: continue
            seen.add(key)
            if '(' not in sent: print(f"  symbol first use without a parenthesis: ${sym}$  <- {sent.strip()[:90]}")
    # coined terms: the first use in the paper must be the defining use, \term{...}
    for term in TERMS:
        if term in defined: continue
        m = re.search(r'\b' + re.escape(term) + r'\b', prose)
        if not m: continue
        sent_start = prose.rfind('.', 0, m.start()) + 1; sent = prose[sent_start:prose.find('.', m.end()) + 1]
        if re.search(r'\\term\{[^}]*' + re.escape(term), sent): defined.add(term)
        else: print(f"  term first used without \\term{{}}: '{term}'  <- {sent.strip()[:100]}")
    defined |= {t for t in TERMS if re.search(r'\\term\{[^}]*' + re.escape(t) + r'[^}]*\}', prose)}
