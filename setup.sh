#!/usr/bin/env bash
# Reproducible one-command setup. Source this script so venv activation persists:
#   source ./setup.sh

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf '%s\n' "This script must be sourced so it can activate .venv in your shell." >&2
  printf '%s\n' "Run: source ./setup.sh" >&2
  exit 1
fi

_eda_studio_setup() {
  local script_dir installer
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 1

  if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' "[setup] Installing uv with Astral's official installer..."
    installer="$(mktemp)" || return 1
    if command -v curl >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh -o "$installer" || { rm -f "$installer"; return 1; }
    elif command -v wget >/dev/null 2>&1; then
      wget -q https://astral.sh/uv/install.sh -O "$installer" || { rm -f "$installer"; return 1; }
    else
      rm -f "$installer"
      printf '%s\n' "Install curl or wget, then run source ./setup.sh." >&2
      return 1
    fi
    sh "$installer" || { rm -f "$installer"; return 1; }
    rm -f "$installer"
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi

  command -v uv >/dev/null 2>&1 || { printf '%s\n' "uv is not on PATH." >&2; return 1; }
  cd "$script_dir" || return 1

  printf '%s\n' "[setup] Installing and pinning CPython 3.12.1..."
  uv python install 3.12.1 || return 1
  uv python pin 3.12.1 || return 1

  if [[ -f uv.lock ]]; then
    uv sync --locked --all-extras || return 1
  else
    uv sync --all-extras || return 1
    printf '%s\n' "[setup] Generated uv.lock. Commit it to pin transitive dependencies." 
  fi

  [[ -f .venv/bin/activate ]] || { printf '%s\n' "Expected .venv/bin/activate was not created." >&2; return 1; }
  source .venv/bin/activate || return 1
  printf '[setup] Active interpreter: %s\n' "$(python --version)"
  if [[ -n "${EDA_STUDIO_CHROMIUM_EXECUTABLE:-}" ]]; then
    [[ "$EDA_STUDIO_CHROMIUM_EXECUTABLE" = /* && -f "$EDA_STUDIO_CHROMIUM_EXECUTABLE" && -x "$EDA_STUDIO_CHROMIUM_EXECUTABLE" ]] || {
      printf '%s\n' "EDA_STUDIO_CHROMIUM_EXECUTABLE must be an absolute executable path." >&2
      return 1
    }
    printf '[setup] Using local browser: %s\n' "$EDA_STUDIO_CHROMIUM_EXECUTABLE"
  else
    printf '%s\n' "[setup] Installing Chromium for the pinned Playwright version..."
    python -m playwright install chromium || return 1
  fi
  python -m pytest -q || return 1

  printf '\n%s\n' "[setup] Environment ready."
  printf '%s\n' "Generate diagnostics and launch the dashboard:"
  printf '%s\n' "  uv run eda-studio --serve --open-browser"
  printf '%s\n' "Run optional baseline CV separately:"
  printf '%s\n' "  uv run eda-studio-benchmark --target churn --task classification"
}

_eda_studio_setup
_setup_status=$?
unset -f _eda_studio_setup
if [[ $_setup_status -ne 0 ]]; then
  printf '%s\n' "[setup] Failed. Fix the error and run: source ./setup.sh" >&2
  return "$_setup_status"
fi
unset _setup_status
