# usage: rr.sh scale spp outdir "frames A" "frames B"
cd "$(dirname "$0")/.."; for g in "$4" "$5"; do python3 src/scene.py $1 $2 2 $3 $g 2>&1 | grep -E "^scene|^frame|rror|line" | grep -v CUEW & done; wait
