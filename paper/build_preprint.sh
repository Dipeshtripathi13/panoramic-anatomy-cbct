#!/bin/bash
# Preprint builds (git-ignored outputs). Run from the repository root:  bash paper/build_preprint.sh
#   outputs/techarxiv/  preprint and supplement PDFs
#   outputs/arxiv/      arxiv_source.tar.gz: main.tex (+ \pdfoutput=1), main.bbl, figures/, anc/supplement.pdf
# Builds from the journal source in paper/latex without changing it. The preprint copy differs only in:
#   - first-page footer: "Preprint, not peer reviewed" instead of elsarticle's "Preprint submitted to <journal>"
#   - a note on the licences of the figures that show dataset images (they keep their source licences)
#   - no separate highlights page (a journal requirement)
# The supplement is built unchanged. PREPRINT_LICENCE (default "CC BY-NC-SA 4.0") names the licence chosen on the server;
# OUT_NAME (default techarxiv) is the output folder, e.g.  PREPRINT_LICENCE="CC BY-NC 4.0" OUT_NAME=medrxiv bash paper/build_preprint.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/outputs/${OUT_NAME:-techarxiv}"
export PREPRINT_LICENCE="${PREPRINT_LICENCE:-CC BY-NC-SA 4.0}"
BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT
cp -R "$ROOT/paper/latex/." "$BUILD/"
python3 - "$BUILD/main.tex" <<'EOF'
import os, sys
p = sys.argv[1]
s = open(p).read()
footer = r"""\makeatletter
\def\ps@pprintTitle{\let\@oddhead\@empty\let\@evenhead\@empty
  \def\@oddfoot{\footnotesize\itshape Preprint, not peer reviewed. Code: \url{https://github.com/Dipeshtripathi13/panoramic-anatomy-cbct}\hfill\today}%
  \let\@evenfoot\@oddfoot}
\makeatother
"""
old = "\\journal{Computers in Biology and Medicine}\n"
assert s.count(old) == 1
s = s.replace(old, footer)
note = r"""\section*{Licence of figures showing dataset images}
This preprint is distributed under """ + os.environ["PREPRINT_LICENCE"] + r""". Figures that show images derived from the datasets remain under the
licences of their sources: renders of ToothFairy3 volumes (CC BY-SA 4.0), DENTEX panoramics (CC BY 4.0) and CONTACT
crops (CC BY-NC 4.0).

"""
import re
s, n = re.subn(r"\\begin\{highlights\}.*?\\end\{highlights\}\n", "", s, flags=re.S)   # journal-only page
assert n == 1
anchor = "\\section*{Acknowledgements}"
assert s.count(anchor) == 1
s = s.replace(anchor, note + anchor)
open(p, "w").write(s)
EOF
(cd "$BUILD" && tectonic --keep-intermediates main.tex && tectonic supplement.tex) 2>&1 | grep -iE 'error|undefined' || true
mkdir -p "$OUT"
cp "$BUILD/main.pdf" "$OUT/Tripathi_Dhakal_panoramic_anatomy_CBCT_preprint.pdf"
cp "$BUILD/supplement.pdf" "$OUT/Tripathi_Dhakal_panoramic_anatomy_CBCT_supplement.pdf"
echo "→ $OUT"

[ "${OUT_NAME:-techarxiv}" = techarxiv ] || exit 0   # the arXiv package carries the default licence text
ARX="$ROOT/outputs/arxiv"
rm -rf "$ARX" && mkdir -p "$ARX/src/figures" "$ARX/src/anc"
{ echo '\pdfoutput=1'; cat "$BUILD/main.tex"; } > "$ARX/src/main.tex"   # arXiv: pdfLaTeX (not for XeTeX builds)
cp "$BUILD/main.bbl" "$ARX/src/"
cp "$BUILD"/figures/* "$ARX/src/figures/"
cp "$BUILD/supplement.pdf" "$ARX/src/anc/supplement.pdf"
(cd "$ARX/src" && COPYFILE_DISABLE=1 tar -czf ../arxiv_source.tar.gz main.tex main.bbl figures anc)
echo "→ $ARX/arxiv_source.tar.gz"
