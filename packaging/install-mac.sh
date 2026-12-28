#!/bin/bash
# Installs the newest Acapella Studio on a Mac, into Applications, and opens it. In Terminal:
#   curl -fsSL https://raw.githubusercontent.com/bruhautomation/acapella-studio/main/packaging/install-mac.sh | bash
# It downloads the same disk image as the Releases page and checks it against the release's SHA256SUMS.txt.
# (macOS asks for "Open Anyway" only for apps a web browser downloaded, so there is nothing to approve this way.)
set -euo pipefail

main() {
  local base="https://github.com/bruhautomation/acapella-studio/releases/latest/download"
  [ "$(uname -s)" = Darwin ] || { echo "This installs the Mac app; run it on a Mac."; exit 1; }
  [ "$(uname -m)" = arm64 ] || { echo "Acapella Studio needs a Mac with Apple silicon (M1 or later)."; exit 1; }
  work=$(mktemp -d)
  trap 'hdiutil detach "$work/disk" -quiet 2>/dev/null || true; rm -rf "$work"' EXIT
  curl -fsSL "$base/SHA256SUMS.txt" -o "$work/sums"
  local sum name
  read -r sum name < <(grep '\.dmg$' "$work/sums")
  echo "Downloading $name..."
  curl -fL --progress-bar "$base/$name" -o "$work/$name"
  echo "$sum  $work/$name" | shasum -a 256 -c - >/dev/null || { echo "The download is damaged. Please try again."; exit 1; }
  local apps=/Applications
  [ -w "$apps" ] || { apps="$HOME/Applications"; mkdir -p "$apps"; }
  if pgrep -x AcapellaStudio >/dev/null; then echo "Please close Acapella Studio, then run this again."; exit 1; fi
  echo "Installing into $apps..."
  hdiutil attach "$work/$name" -nobrowse -readonly -quiet -mountpoint "$work/disk"
  rm -rf "$apps/.Acapella Studio.new.app"
  ditto "$work/disk/Acapella Studio.app" "$apps/.Acapella Studio.new.app"
  rm -rf "$apps/Acapella Studio.app"
  mv "$apps/.Acapella Studio.new.app" "$apps/Acapella Studio.app"
  open "$apps/Acapella Studio.app"
  echo "Done. Acapella Studio is in your Applications folder."
}
main
