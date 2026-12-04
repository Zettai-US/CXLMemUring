#!/usr/bin/env bash
# NASA NPB 3.4.2 from the NVIDIA guide, compiled for the local x86 CPU.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${NAS_LLC_BUILD:-"$ROOT/build/nas-llc"}
mkdir -p "$WORK"
ARCHIVE="$WORK/NPB3.4.2.tar.gz"
if [[ ! -f "$ARCHIVE" ]]; then
    curl -fL --retry 2 https://www.nas.nasa.gov/assets/npb/NPB3.4.2.tar.gz -o "$ARCHIVE"
fi
printf '%s  %s\n' fbbe35b594606a29d6f6fdc64112bc988bcee65c69be4a1b012f84deed679aec "$ARCHIVE" | sha256sum -c -
[[ -d "$WORK/NPB3.4.2" ]] || tar -xzf "$ARCHIVE" -C "$WORK"
SRC="$WORK/NPB3.4.2/NPB3.4-OMP"
gcc -O2 -g -Wall -Wextra -Werror -c "$ROOT/scripts/nas_llc_hook.c" -o "$WORK/nas_llc_hook.o"
gcc -O2 -g -Wall -Wextra -Werror -DNPB_LLC_STANDALONE "$ROOT/scripts/nas_llc_hook.c" -o "$WORK/l3_idle"
cat > "$SRC/config/make.def" <<EOF
FC = gfortran
FLINK = \$(FC)
F_LIB = $WORK/nas_llc_hook.o
F_INC =
FFLAGS = -O3 -g -march=native -fopenmp
FLINKFLAGS = \$(FFLAGS) -Wl,--wrap=timer_start_,--wrap=timer_stop_
CC = gcc
CLINK = \$(CC)
C_LIB = -lm $WORK/nas_llc_hook.o
C_INC =
CFLAGS = -O3 -g -march=native -fopenmp -mcmodel=medium
CLINKFLAGS = \$(CFLAGS) -Wl,--wrap=timer_start,--wrap=timer_stop
UCC = gcc
BINDIR = ../bin
RAND = randi8
WTIME = wtime.c
EOF
# Each benchmark changes shared common objects: serialize these builds.
for benchmark in ${NAS_LLC_BENCHMARKS:-bt cg ep ft is lu mg sp ua}; do
    make -C "$SRC" clean > "$WORK/clean.txt" 2>&1
    for class in ${NAS_LLC_CLASSES:-S D}; do
        make -C "$SRC" "$benchmark" CLASS="$class" > "$WORK/build_${benchmark}_${class}.txt" 2>&1 || {
            tail -60 "$WORK/build_${benchmark}_${class}.txt" >&2; exit 1;
        }
        echo "Built $benchmark.$class"
    done
done
echo "Binaries: $SRC/bin"
