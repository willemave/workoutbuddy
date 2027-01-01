#!/bin/sh
# Writes WorkoutBuddy/Resources/License-Packages.txt from resolved Swift package checkouts.
# Run after a package update: build once in Xcode so the checkouts exist, then run this script.
set -eu
cd "$(dirname "$0")/.."
checkouts=$(ls -d "$HOME"/Library/Developer/Xcode/DerivedData/WorkoutBuddy-*/SourcePackages/checkouts 2>/dev/null | head -1)
[ -d "$checkouts" ] || { echo "No package checkouts found. Build the app once first." >&2; exit 1; }
out=WorkoutBuddy/Resources/License-Packages.txt
: > "$out"
add() {
  printf '%s\n\n' "$1" >> "$out"
  cat "$2" >> "$out"
  printf '\n\n———\n\n' >> "$out"
}
for package in EventSource mlx-swift mlx-swift-lm swift-asn1 swift-collections swift-crypto swift-huggingface swift-jinja swift-numerics swift-transformers yyjson; do
  license=$(ls "$checkouts/$package" | grep -iE '^licen[cs]e' | head -1)
  add "$package" "$checkouts/$package/$license"
done
add "MLX (in mlx-swift)" "$checkouts/mlx-swift/Source/Cmlx/mlx/LICENSE"
add "mlx-c (in mlx-swift)" "$checkouts/mlx-swift/Source/Cmlx/mlx-c/LICENSE"
add "metal-cpp (in mlx-swift)" "$checkouts/mlx-swift/Source/Cmlx/metal-cpp/LICENSE.txt"
add "fmt (in mlx-swift)" "$checkouts/mlx-swift/Source/Cmlx/fmt/LICENSE"
add "nlohmann/json (in mlx-swift)" "$checkouts/mlx-swift/Source/Cmlx/json/LICENSE.MIT"
echo "Wrote $out ($(wc -c < "$out") bytes)"
