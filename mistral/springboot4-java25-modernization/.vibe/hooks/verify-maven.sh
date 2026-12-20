#!/usr/bin/env bash
# Vibe hook: runs Maven in sample-app/ and returns the errors to the agent.
#
# stdin   The hook payload from Vibe, as JSON.
# stdout  Nothing when the build passes, or a JSON response with the filtered errors.
# exit    0 when the check ran, whatever its result. Any other code means the hook itself failed.
#
# VERIFY_GOAL  Maven goal to run: test-compile (default) or test.
# PROJECT_DIR  Maven project to check. Default: the sample-app folder next to .vibe.
#
# Works on macOS, Linux, and Windows with Git Bash.
set -euo pipefail

goal="${VERIFY_GOAL:-test-compile}"
hook_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
project_dir="$(cd "${PROJECT_DIR:-$hook_dir/../../sample-app}" && pwd -P)"
max_lines=40

for tool in jq mvn; do
  command -v "$tool" >/dev/null || { echo "verify-maven: $tool is not on the PATH" >&2; exit 1; }
done

# On Windows, jq ends its lines with CRLF, and Vibe sends paths such as C:\Users\me.
read_field() { jq -r "$1 // empty" <<<"$payload" | tr -d '\r'; }
unix_path() { if command -v cygpath >/dev/null; then cygpath -u "$1"; else printf '%s\n' "$1"; fi; }

payload="$(cat)"
event="$(read_field .hook_event_name)"

# After a tool call, only check successful edits of a .java file or a pom.xml in the project.
if [[ "$event" == "post_tool" ]]; then
  [[ "$(read_field .tool_status)" == "success" ]] || exit 0
  file="$(read_field .tool_input.file_path)"
  [[ -n "$file" ]] || exit 0
  file="$(unix_path "$file")"
  [[ "$file" == *.java || "$(basename "$file")" == "pom.xml" ]] || exit 0
  [[ "$file" == /* ]] || file="$(unix_path "$(read_field .cwd)")/$file"
  file="$(cd "$(dirname "$file")" && pwd -P)/$(basename "$file")"
  [[ "$file" == "$project_dir"/* ]] || exit 0
fi

# Vibe can run several edits at once, and two Maven builds must not share target/.
lock="$project_dir/target/.verify-maven.lock"
mkdir -p "$project_dir/target"
until mkdir "$lock" 2>/dev/null; do
  owner="$(cat "$lock/pid" 2>/dev/null || true)"
  if [[ -n "$owner" ]] && ! kill -0 "$owner" 2>/dev/null; then
    rm -rf "$lock" # Left behind by a hook that was killed.
  else
    sleep 1
  fi
done
trap 'rm -rf "$lock"' EXIT
echo "$$" >"$lock/pid"

# The compiler plugin doesn't recompile when only the POM changed, which would hide the errors that
# a new version causes. Remove the compiled classes to check the whole project every time.
rm -rf "$project_dir/target/classes" "$project_dir/target/test-classes"

if output="$(cd "$project_dir" && mvn -q -B "$goal" 2>&1)"; then
  exit 0
fi

# Shorten the paths. On Windows, Maven writes them as /C:/…, C:/…, or C:\….
output="${output//$'\r'/}"
paths=("$project_dir/")
if command -v cygpath >/dev/null; then
  native="$(cygpath -m "$project_dir")"
  paths=("/$native/" "$native/" "$(cygpath -w "$project_dir")\\" "${paths[@]}")
fi
for path in "${paths[@]}"; do
  output="${output//"$path"/}"
done

# Keep Maven's errors and Spring's startup diagnostics. Drop the generic help and the
# duplicates, and cap the length.
errors="$(
  grep -E '^\[(ERROR|FATAL)\]|^ *(Property|Value|Reason): |^A component required ' <<<"$output" |
    sed -E "s| *-> \[Help [0-9]+\]||; s| *-> *$||" |
    grep -vE '^\[ERROR\] *$|^\[ERROR\] \[Help|[Rr]e-run Maven|For more information about the errors|See dump files' |
    cut -c1-400 |
    awk '!seen[$0]++' |
    head -n "$max_lines"
)" || true
[[ -n "$errors" ]] || errors="$(tail -n 20 <<<"$output")"

message="mvn -q $goal failed in $(basename "$project_dir")/. Fix these errors before you continue:
$errors"

if [[ "$event" == "post_agent" ]]; then
  # Refuse the answer: the agent gets the errors as a new message and continues.
  response='{decision: "deny", reason: .}'
else
  # Append the errors to the result of the edit, which the agent reads next.
  response='{system_message: "Maven check failed", hook_specific_output: {additional_context: .}}'
fi
# Send the message on the standard input: Git Bash can rewrite arguments that look like paths.
printf '%s' "$message" | jq -Rs "$response"
