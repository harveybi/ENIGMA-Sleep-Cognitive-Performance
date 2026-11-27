#!/bin/bash
# Scan the tracked files for content that must not be published: absolute paths of the
# authors' systems, user and host names, participant identifiers, participant-level tables.
# Exit status 0 means nothing was found.
cd "$(git rev-parse --show-toplevel)" || exit 2
status=0
check() {            # check <label> <extended regex> [<pathspec>...]
    local label=$1 pattern=$2; shift 2
    local hits
    hits=$(git grep -nIE "$pattern" -- "${@:-.}" ':!tools/check_public_safety.sh' | cut -c1-160)
    if [ -n "$hits" ]; then
        echo "== $label"; echo "$hits" | head -20; status=1
    fi
}
check "absolute paths"            '(/data/project|/data/group|/home/[A-Za-z0-9_.]+/|/p/project|/p/scratch)'
check "user or host names"        '(\bh\.bi\b[^@]|hnguyen|\bbi1\b|inm7\.de|head[0-9]\.htc|cinm-7)'
check "participant identifiers"   'sub-[0-9]{3,}'
check "identifier-only job arguments" '^arguments *= *(sub-)?[0-9]{3,} *$' 'hpc'
# tables with a subject column and at least one data row
for f in $(git ls-files '*.csv' '*.tsv' '*.xlsx' '*.pkl' '*.parquet'); do
    case "$f" in
        *.csv|*.tsv)
            if head -1 "$f" | grep -qiE 'subject|sub_id|participant' && [ "$(wc -l < "$f")" -gt 1 ]; then
                echo "== participant-level table: $f"; status=1
            fi ;;
        *) echo "== binary data file tracked: $f"; status=1 ;;
    esac
done
[ $status -eq 0 ] && echo "No findings."
exit $status
