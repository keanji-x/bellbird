# Source after resolving the script directory. Keep host tool caches on the workspace disk.
ace_work="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/target/ace-flash"
export TMPDIR="$ace_work/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$ace_work/cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/py"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
