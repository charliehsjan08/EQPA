# Usage (from a package folder):  source ../env.sh gpt2      or  source ../env.sh gemma-2-2b
# Uses the Python environment that ./<base>/setup.sh created, wherever the repository is cloned.
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_base="$_root/${1:?give the base folder: gpt2 or gemma-2-2b}"
[ -x "$_base/.venv/bin/python" ] || { echo "No environment in $_base. Run 'bash setup.sh' there first."; return 1 2>/dev/null || exit 1; }
export VIRTUAL_ENV="$_base/.venv" PATH="$_base/.venv/bin:$PATH"
export PYTHONPATH="$_base/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
hash -r
