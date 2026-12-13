#!/usr/bin/env bash
# Smoke run for a fresh machine (inside bench/cloud/Dockerfile, or a checkout with the package
# installed): what CPU this is, then the zero-network CI smoke and the dense rows on whatever
# corpora are in $DATA. Everything lands in $OUT.
#   env: CORES (default 4), DATA (default bench/cache), OUT (default bench-out)
set -euo pipefail
cd "$(dirname "$0")/../.."
CORES=${CORES:-4}
DATA=${DATA:-bench/cache}
OUT=${OUT:-bench-out}
mkdir -p "$OUT"

{
    echo "date: $(date -u +%FT%TZ)"
    echo "arch: $(uname -m)  kernel: $(uname -r)  nproc: $(nproc)"
    cat /build-info.txt 2>/dev/null || echo "source=checkout"
    python -c "import ultrafine_vec, numpy, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'ultrafine_vec', getattr(ultrafine_vec, '__version__', '?'))"
    lscpu 2>/dev/null | grep -E "^(Model name|Socket|Core|Thread|CPU\(s\)|L2|L3|NUMA)" || sysctl -n machdep.cpu.brand_string
    # The flags the engine's runtime dispatch looks at (x86: AVX2 / AVX-512 / VNNI; arm: dotprod).
    flags=$(grep -m1 -E "^(flags|Features)" /proc/cpuinfo 2>/dev/null | cut -d: -f2 || true)
    echo -n "simd:"
    for f in avx2 fma avx512f avx512bw avx512_vnni avx_vnni asimddp sve sve2; do
        [[ " $flags " == *" $f "* ]] && echo -n " $f"
    done
    echo
} | tee "$OUT/machine.txt"

echo "== CI smoke (zero network)"
python bench/ci_smoke_bench.py --cores "$CORES" --out "$OUT/ci_smoke.json" --summary "$OUT/ci_smoke.md"

echo "== dense rows on $DATA"
python bench/cloud/dense_smoke.py --cores "$CORES" "$DATA" "$OUT" | tee "$OUT/dense.txt"
echo "done: $OUT"
