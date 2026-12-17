#!/bin/sh
# Unpack the zero list next to the scripts that read it, and compile the C helpers.
set -e
cd "$(dirname "$0")"
gunzip -c data/z412k.json.gz > zeta/z412k.json
cp data/z12100.json zeta/z12100.json
gcc -O3 -o zeta/rszeros zeta/rszeros.c -lm
gcc -O3 -fopenmp -o zeta/logphi zeta/logphi.c -lm
gcc -O3 -o zeta/beam zeta/beam.c -lm
gcc -O3 -fopenmp -o eigenvalue/gsum eigenvalue/gsum.c -lmpfr -lgmp -lm
echo "Setup done."
