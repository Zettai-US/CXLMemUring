#!/usr/bin/env bash
# Build the NASA release used by NVIDIA's NPB guide, with GCC/OpenMP.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${NAS_BUILD_DIR:-"${ROOT}/build/nas-evidence"}
mkdir -p "${WORK}"
ARCHIVE="${WORK}/NPB3.4.2.tar.gz"
if [[ ! -f "${ARCHIVE}" ]]; then
    curl --fail --location --max-time 60 \
        https://www.nas.nasa.gov/assets/npb/NPB3.4.2.tar.gz -o "${ARCHIVE}"
fi
printf '%s  %s\n' fbbe35b594606a29d6f6fdc64112bc988bcee65c69be4a1b012f84deed679aec "${ARCHIVE}" | sha256sum -c -
if [[ ! -d "${WORK}/NPB3.4.2" ]]; then
    tar -xzf "${ARCHIVE}" -C "${WORK}"
fi
SRC="${WORK}/NPB3.4.2/NPB3.4-OMP"
cat > "${SRC}/config/make.def" <<'EOF'
FC = gfortran
FLINK = $(FC)
F_LIB =
F_INC =
FFLAGS = -O3 -g -fopenmp -fno-omit-frame-pointer
FLINKFLAGS = $(FFLAGS)
CC = gcc
CLINK = $(CC)
C_LIB = -lm
C_INC =
CFLAGS = -O3 -g -fopenmp -fno-omit-frame-pointer
CLINKFLAGS = $(CFLAGS)
UCC = gcc
BINDIR = ../bin
RAND = randi8
WTIME = wtime.c
EOF
# Only increase printed timer precision. Algorithms and timer boundaries stay intact.
python3 - "${SRC}" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
for filename, before, after in [
    ('common/print_results.f90', "' Time in seconds = ',12x, f12.2", "' Time in seconds = ',6x, f18.9"),
    ('common/c_print_results.c', 'Time in seconds =             %12.2f', 'Time in seconds =       %18.9f'),
]:
    path = root / filename
    text = path.read_text()
    if before not in text and after not in text:
        raise SystemExit(f'Unexpected timer format in {path}')
    path.write_text(text.replace(before, after))
PY
# Serial benchmark builds avoid races in shared common objects and setparams.
for benchmark in ${NAS_BENCHMARKS:-ep mg cg is ft bt sp lu ua}; do
    for class in ${NAS_CLASSES:-W}; do
        make -C "${SRC}" "${benchmark}" CLASS="${class}" \
            > "${WORK}/build_${benchmark}_${class}.txt" 2>&1 || {
            cat "${WORK}/build_${benchmark}_${class}.txt" >&2
            exit 1
        }
        mkdir -p "${WORK}/parameters"
        cp "${SRC}/${benchmark^^}/npbparams.h" "${WORK}/parameters/${benchmark}.${class}.h"
    done
done
printf 'Binaries: %s/bin\n' "${SRC}"
