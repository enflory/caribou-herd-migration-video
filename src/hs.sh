cd "$(dirname "$0")/.."
for v in "$@"; do set -- $v; python3 src/t_hero.py $1 2 $2 $3 2>&1 | grep -E "^build|^render |rror|line" | grep -v CUEW & done; wait
