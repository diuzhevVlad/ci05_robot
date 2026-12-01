#!/usr/bin/env bash
# Native companion to the PyZED wheel locked in pixi.lock (Ubuntu 24.04, x86_64).
set -euo pipefail

parent="$HOME/.local/share/ci05"
dest="$parent/zed-sdk-5.6.0"
if [[ -f "$dest/lib/libsl_zed.so" ]]; then
    echo "ZED SDK already installed at $dest"
    exit 0
fi

mkdir -p "$parent"
stage=$(mktemp -d "$parent/.zed-install-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
curl --fail --location --retry 3 --output "$stage/sdk.run" \
    https://download.stereolabs.com/zedsdk/5.6.0/cu12_trt10/ubuntu24
echo "5233c84c735beb9f478ff6f5e4f316afab54a12656ab26726845ecd5b6107518  $stage/sdk.run" | sha256sum --check
bash "$stage/sdk.run" --nox11 --noexec --target "$stage/sdk"
test -f "$stage/sdk/lib/libsl_zed.so"
install -Dm644 "$(dirname "$0")/../src/ci05_manipulator/config/SN33890767.conf" \
    "$stage/sdk/settings/SN33890767.conf"
mv -T "$stage/sdk" "$dest"
echo "Installed ZED SDK at $dest"
