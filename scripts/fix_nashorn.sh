#!/bin/bash
# SPICE (Table 2 / 3) needs Java. With Java 8 nothing extra is needed.
# With Java 15+ the Nashorn JS engine was removed from the JDK; this downloads nashorn-core and its ASM
# dependencies into pycocoevalcap's SPICE lib dir (eval_utils.compute_spice puts lib/* on the classpath).
# Usage (from the repo root): bash scripts/fix_nashorn.sh
set -euo pipefail

SPICE_LIB=$(uv run python -c "import os, pycocoevalcap.spice.spice as s; print(os.path.join(os.path.dirname(s.__file__), 'lib'))")
echo "Installing Nashorn JARs into: $SPICE_LIB"

wget -q "https://repo1.maven.org/maven2/org/openjdk/nashorn/nashorn-core/15.4/nashorn-core-15.4.jar" -O "$SPICE_LIB/nashorn-core-15.4.jar"
wget -q "https://repo1.maven.org/maven2/org/ow2/asm/asm/9.4/asm-9.4.jar" -O "$SPICE_LIB/asm-9.4.jar"
wget -q "https://repo1.maven.org/maven2/org/ow2/asm/asm-util/9.4/asm-util-9.4.jar" -O "$SPICE_LIB/asm-util-9.4.jar"
echo "Done."
