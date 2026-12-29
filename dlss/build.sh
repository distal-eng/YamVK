#!/bin/sh
# Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
# SPDX-License-Identifier: Apache-2.0
# Build independent x86_64 Windows PE Dual-API NGX-Vulkan -> MetalFX provider (Apache-2.0).
# Outputs both _nvngx.dll and nvngx.dll (identical Dual-API PE binary) into [outdir].
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT=${1:-"$HERE/build"}
mkdir -p "$OUT"

MINGW=""
for c in x86_64-w64-mingw32-gcc \
         /opt/homebrew/bin/x86_64-w64-mingw32-gcc \
         /opt/homebrew/opt/mingw-w64/bin/x86_64-w64-mingw32-gcc \
         /usr/local/bin/x86_64-w64-mingw32-gcc \
         /usr/local/opt/mingw-w64/bin/x86_64-w64-mingw32-gcc; do
  if [ -x "$c" ]; then
    MINGW="$c"
    break
  fi
  found=$(command -v "$c" 2>/dev/null || true)
  if [ -n "$found" ] && [ -x "$found" ]; then
    MINGW="$found"
    break
  fi
done
[ -n "$MINGW" ] || { echo "dlss/build.sh: x86_64-w64-mingw32-gcc not found" >&2; exit 1; }

"$MINGW" -std=c17 -O2 -g0 -Wall -Wextra -Werror -shared -static-libgcc \
  -ffile-prefix-map="$REPO"=. -fmacro-prefix-map="$REPO"=. \
  -fno-exceptions -Wl,--kill-at -Wl,--no-insert-timestamp \
  -o "$OUT/_nvngx.dll" "$HERE/nvngx_mvk.c" "$HERE/nvngx_mvk.def"

cp -f "$OUT/_nvngx.dll" "$OUT/nvngx.dll"

# Verify exact 81-export set parity (and 0 forwarders) against nvngx_mvk.def.
EXP_LIST="$OUT/.nvngx_exports.actual"
EXP_RAW="$OUT/.nvngx_exports.raw"
DEF_LIST="$OUT/.nvngx_exports.expected"
trap 'rm -f "$EXP_LIST" "$EXP_RAW" "$DEF_LIST"' EXIT

python3 -c 'import struct,sys; d=open(sys.argv[1],"rb").read(); assert d[:2]==b"MZ"; pe=struct.unpack_from("<I",d,0x3C)[0]; assert d[pe:pe+4]==b"PE\0\0"; ns=struct.unpack_from("<H",d,pe+6)[0]; opt=pe+24; mg=struct.unpack_from("<H",d,opt)[0]; assert mg in (0x10B,0x20B); dd=opt+(112 if mg==0x20B else 96); er,es=struct.unpack_from("<II",d,dd); assert er and es, "missing export directory"; so=opt+struct.unpack_from("<H",d,pe+20)[0]; ss=[struct.unpack_from("<IIII",d,so+40*i+8) for i in range(ns)]; ss=[(s[1],s[0],s[2],s[3]) for s in ss]; rva=lambda r: next(rp+(r-va) for va,vs,rs,rp in ss if va<=r<va+max(vs,rs)); e=rva(er); nf,nn=struct.unpack_from("<II",d,e+20); f0,n0,o0=(rva(struct.unpack_from("<I",d,e+k)[0]) for k in (28,32,36)); names=[d[rva(struct.unpack_from("<I",d,n0+4*i)[0]):d.index(b"\0",rva(struct.unpack_from("<I",d,n0+4*i)[0]))].decode("ascii") for i in range(nn)]; fwds=[i for i in range(nn) if (o:=struct.unpack_from("<H",d,o0+2*i)[0])<nf and er<=struct.unpack_from("<I",d,f0+4*o)[0]<er+es]; assert not fwds, f"unexpected forwarders: {fwds}"; print("\n".join(names))' "$OUT/_nvngx.dll" > "$EXP_RAW"
LC_ALL=C sort "$EXP_RAW" > "$EXP_LIST"
awk '/^[[:space:]]+NVSDK_NGX_/ { gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print }' "$HERE/nvngx_mvk.def" \
  | LC_ALL=C sort > "$DEF_LIST"

EXP_COUNT=$(wc -l < "$EXP_LIST" | tr -d ' ')
DEF_COUNT=$(wc -l < "$DEF_LIST" | tr -d ' ')
if [ "$DEF_COUNT" != "81" ] || [ "$EXP_COUNT" != "$DEF_COUNT" ] || ! cmp -s "$EXP_LIST" "$DEF_LIST"; then
  echo "dlss/build.sh: export mismatch ($EXP_COUNT exported vs $DEF_COUNT in .def, expected 81)" >&2
  diff -u "$DEF_LIST" "$EXP_LIST" >&2 || true
  exit 1
fi

echo "Built Dual-API NGX PE provider ($EXP_COUNT exports): $OUT/_nvngx.dll & $OUT/nvngx.dll"
