#!/bin/bash
# Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
# SPDX-License-Identifier: Apache-2.0
#
# gen_internal_metallib.sh <output.metallib>
#
# Precompiles MoltenVK's internal MSL shader sources into a single metallib that the
# dylib link embeds via -sectcreate __TEXT __mvk_metallib.
# At runtime, MVKCommandResourceFactory::initMTLLibrary loads the section with
# newLibraryWithData: instead of paying an MSL front-end compile at vkCreateDevice
# (and MVKDevice::getRTSchedulerMTLFunction fetches spvRTScheduler from the same
# library). When the section is absent — static-library targets, upstream builds —
# the runtime falls back to the original source compiles.
#
# The MSL sources of record remain the raw-string literals in the files below; this
# script extracts them between their `= @R"...(` line and the closing `)...";` line,
# so there is exactly one copy of each shader's text in the tree.
set -euo pipefail

OUT="${1:?usage: gen_internal_metallib.sh <output.metallib>}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${SRCROOT:-}" ] && [ -d "${SRCROOT}/MoltenVK/Commands" ]; then
    MVK_DIR="$SRCROOT"
else
    MVK_DIR="$SCRIPT_DIR/../MoltenVK"
fi
SDK="${SDK_NAME:-macosx}"
WORK="$(mktemp -d /tmp/mvk_metallib.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

# extract <source-file> <variable-name> <out.metal>
# Copies the lines strictly between the variable's `@R"...(` line and the next
# line consisting solely of the raw-string terminator `)";` or `)MSL";`.
extract() {
    awk -v var="$2" '
        emitting { if ($0 ~ /^\)(MSL)?";$/) { exit } print; next }
        $0 ~ ("^static NSString\\*.* " var " = @R\"(MSL)?\\($") { emitting = 1 }
    ' "$1" > "$3"
    [[ -s "$3" ]] || { echo "error: failed to extract $2 from $1" >&2; exit 1; }
}

extract_if_present() {
    if grep -qE "^static NSString\*.* $2 = @R\"(MSL)?\($" "$1"; then
        extract "$1" "$2" "$3"
    fi
}

# _MVKStaticCmdShaderSource is three concatenated pieces: a raw string ending at a
# lone `)"`, the MVKDXTnCodec.def body stringified through MVK_DECOMPRESS_CODE
# (equivalent MSL with newlines preserved when pasted verbatim), and a second raw
# string from a lone `R"(` to the closing `)";`.
extract_static_cmd() {
    local hdr="$MVK_DIR/MoltenVK/Commands/MVKCommandPipelineStateFactoryShaderSource.h"
    local def="$MVK_DIR/MoltenVK/Utility/MVKDXTnCodec.def"
    local out="$1"
    awk '
        emitting { if ($0 == ")\"") { exit } print; next }
        /^static NSString\*.* _MVKStaticCmdShaderSource = @R"\($/ { emitting = 1 }
    ' "$hdr" > "$out"
    awk '
        emitting { lines[++n] = $0 }
        /^MVK_DECOMPRESS_CODE\($/ { emitting = 1 }
        END { for (i = 1; i < n; i++) print lines[i]; if (n && lines[n] != ")") print lines[n] }
    ' "$def" >> "$out"
    awk '
        emitting { if ($0 == ")\";") { exit } print; next }
        $0 == "R\"(" { emitting = 1 }
    ' "$hdr" >> "$out"
    [[ -s "$out" ]] || { echo "error: failed to extract _MVKStaticCmdShaderSource" >&2; exit 1; }
}

extract_static_cmd                                   "$WORK/static_cmd.metal"
extract_if_present "$MVK_DIR/MoltenVK/Commands/MVKCommandResourceFactory.mm" \
        "_MVKAccelStructConvertShaderSource" "$WORK/accel_convert.metal"
extract_if_present "$MVK_DIR/MoltenVK/Commands/MVKCommandResourceFactory.mm" \
        "_MVKTraceRaysConvertShaderSource"   "$WORK/tracerays_convert.metal"
extract_if_present "$MVK_DIR/MoltenVK/GPUObjects/MVKPipeline.mm" \
        "_MVKRTSchedulerShaderSource"        "$WORK/rt_scheduler.metal"

AIRS=()
for f in static_cmd accel_convert tracerays_convert rt_scheduler; do
    [ -f "$WORK/$f.metal" ] || continue
    (cd "$WORK" && xcrun -sdk "$SDK" metal -O2 -g0 -ffile-prefix-map="$WORK"=. -c "$f.metal" -o "$f.air")
    AIRS+=("$WORK/$f.air")
done

mkdir -p "$(dirname "$OUT")"
xcrun -sdk "$SDK" metallib "${AIRS[@]}" -o "$OUT"
echo "Generated $(basename "$OUT") ($(stat -f%z "$OUT") bytes) from ${#AIRS[@]} internal shader sources."
