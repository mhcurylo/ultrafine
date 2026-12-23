#!/bin/sh
# Names for the Claude sessions that share this repository.
#   agent-name.sh start    SessionStart hook, JSON on stdin: prints the session's name, or asks for one
#   agent-name.sh claim <session id> <name> <pronouns> <haiku line> <haiku line> <haiku line>
#
# One file per name in <git common dir>/agents/, so every worktree sees the same names. A name is
# locked while the Claude process of its session runs, and while a lock file or a worktree's
# handover.md names it; otherwise the next claim replaces the file.
# The rolls are taken from a hash of the session id: asking again gives the same letters.
set -u
export LC_ALL=C
self=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
common=$(git -C "$(dirname "$self")" rev-parse --path-format=absolute --git-common-dir) || exit 1
agents=$common/agents
mutex=$agents/.mutex

die() { echo "agent-name: $*" >&2; exit 1; }
field() { sed -n "s/^$2: //p" "$1" | head -1; }

# roll <n>: the n-th 16-bit number of the session's hash
roll() { echo $((0x$(printf %s "$id" | git hash-object --stdin | cut -c$(($1 * 4 + 1))-$(($1 * 4 + 4))))); }
letter() { printf ABCDEFGHIJKLMNOPQRSTUVWXYZ | cut -c$(($(roll "$1") % 26 + 1)); }
kind() { case $(($(roll 0) % 3)) in 0) echo masculine ;; 1) echo feminine ;; *) echo gender-neutral ;; esac; }

# "<pid> <start time>" of the nearest Claude process above this one; the time tells a reused pid apart
process() {
    p=$$
    while [ "${p:-0}" -gt 1 ]; do
        case $(ps -o comm= -p "$p") in
            claude | */claude) echo "$p $(ps -o lstart= -p "$p" | xargs)"; return ;;
        esac
        p=$(ps -o ppid= -p "$p" | tr -d ' ')
    done
    echo none
}

running() {
    proc=$(field "$1" process)
    [ "$proc" != none ] && [ -n "$proc" ] && [ "$(ps -o lstart= -p "${proc%% *}" | xargs)" = "${proc#* }" ]
}

# the name is still in use as the owner of a lock, or in the first lines of a handover
referenced() {
    for f in "$common"/*.lock; do
        [ -f "$f" ] && grep -iqE "^owner: *$1([^[:alpha:]]|\$)" "$f" && return 0
    done
    git -C "$common" worktree list --porcelain | sed -n 's/^worktree //p' | while IFS= read -r w; do
        [ -f "$w/handover.md" ] && head -3 "$w/handover.md" | grep -iqw "$1" && echo yes
    done | grep -q yes
}

locked() { running "$1" || referenced "$(field "$1" name)"; }

lock() {
    mkdir -p "$agents" || exit 1
    find "$agents" -maxdepth 1 -name .mutex -mmin +1 -exec rmdir {} \; 2>/dev/null
    n=0
    until mkdir "$mutex" 2>/dev/null; do
        n=$((n + 1))
        [ "$n" -gt 50 ] && die "another agent is claiming a name; try again"
        sleep 0.1
    done
    trap 'rmdir "$mutex" 2>/dev/null' EXIT
    trap 'exit 1' INT TERM
}

mine() { grep -lx "session: $id" "$agents"/* 2>/dev/null | head -1; }

# set_process <file>: the session runs in this process now
set_process() {
    sed "s/^process: .*/process: $(process)/" "$1" > "$agents/.tmp" && mv "$agents/.tmp" "$1"
}

rules() {
    cat <<END
Use it like this:
- locks: \`owner: $1 ($2), <worktree>\`; the same at the top of your handover.md
- commits: \`Co-Authored-By: $1 Claude <model> <noreply@anthropic.com>\`, with the model name you would write anyway
- not in code, docs, CHANGELOG.md or DECISIONS.md
Call other agents by the name and pronouns recorded in $agents.
END
}

start() {
    input=$(cat)
    id=$(printf %s "$input" | jq -r '.session_id // empty')
    src=$(printf %s "$input" | jq -r '.source // empty')
    [ -n "$id" ] || die "no session_id on stdin"
    lock
    me=$(process)
    # /clear starts a new session in the same process: the name of the old one is free
    if [ "$src" = clear ] && [ "$me" != none ]; then
        old=$(grep -lx "process: $me" "$agents"/* 2>/dev/null | head -1)
        [ -n "$old" ] && [ "$(field "$old" session)" != "$id" ] && set_none "$old"
    fi
    f=$(mine)
    if [ -n "$f" ]; then
        set_process "$f"
        echo "Your name in this repository is $(field "$f" name) ($(field "$f" pronouns))."
        rules "$(field "$f" name)" "$(field "$f" pronouns)"
        return
    fi
    taken=""
    for f in "$agents"/*; do
        [ -f "$f" ] && locked "$f" && taken="${taken:+$taken, }$(field "$f" name)"
    done
    echo "Choose a name for this session before you start on the task."
    [ "$src" = startup ] || echo "A name you used earlier in this conversation is not yours any more."
    cat <<END
- Name: a real given name, $(kind), starting with $(letter 1). One word of 2 to 12 letters. Locked by other agents: ${taken:-none}.
- Pronouns: any you like, neopronouns included, as a pair such as she/her or xe/xem. They do not have to match the name.
- Haiku: 5, 7 and 5 syllables about your own personality, not about the project. The lines start with $(letter 2), $(letter 3) and $(letter 4).
Claim them; if the name is locked, choose another with the same letter:
  "$self" claim $id <name> <pronouns> "<line 1>" "<line 2>" "<line 3>"
Open your first message with the name, pronouns and haiku, then do the task. Leave this out if the output is for a program.
END
    rules "<name>" "<pronouns>"
}

set_none() { sed "s/^process: .*/process: none/" "$1" > "$agents/.tmp" && mv "$agents/.tmp" "$1"; }

# starts_with <letter> <text>: compares the first letter, ignoring case and leading punctuation
starts_with() {
    [ "$(printf %s "$2" | sed 's/^[^[:alpha:]]*//' | cut -c1 | tr '[:lower:]' '[:upper:]')" = "$1" ]
}

claim() {
    [ $# -eq 6 ] || die "usage: claim <session id> <name> <pronouns> <line 1> <line 2> <line 3>"
    id=$1
    printf %s "$2" | grep -qE '^[A-Za-z]{2,12}$' || die "the name must be one word of 2 to 12 letters A to Z"
    printf %s "$3" | grep -qE '^[a-z]+(/[a-z]+)+$' || die "write the pronouns as a pair, such as they/them"
    key=$(printf %s "$2" | tr '[:upper:]' '[:lower:]')
    name=$(printf %s "$key" | cut -c1 | tr '[:lower:]' '[:upper:]')$(printf %s "$key" | cut -c2-)
    starts_with "$(letter 1)" "$name" || die "the name must start with $(letter 1)"
    starts_with "$(letter 2)" "$4" || die "line 1 of the haiku must start with $(letter 2)"
    starts_with "$(letter 3)" "$5" || die "line 2 of the haiku must start with $(letter 3)"
    starts_with "$(letter 4)" "$6" || die "line 3 of the haiku must start with $(letter 4)"
    lock
    had=$(mine)
    [ -n "$had" ] && die "this session is already $(field "$had" name)"
    [ -f "$agents/$key" ] && locked "$agents/$key" && die "$name is locked by another agent; choose another name"
    [ ! -f "$agents/$key" ] && referenced "$name" && die "$name is in a lock file or a handover; choose another name"
    printf 'name: %s\npronouns: %s\nsession: %s\nprocess: %s\nsince: %s\nhaiku:\n  %s\n  %s\n  %s\n' \
        "$name" "$3" "$id" "$(process)" "$(date '+%F %T')" "$4" "$5" "$6" > "$agents/.tmp" \
        && mv "$agents/.tmp" "$agents/$key" && echo "You are $name ($3)."
}

case ${1:-} in
    start) start ;;
    claim) shift; claim "$@" ;;
    *) die "usage: agent-name.sh start | claim ..." ;;
esac
