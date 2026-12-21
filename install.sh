#!/bin/sh
# Ocak installer for Linux x86_64.
#
#   curl -fsSL https://raw.githubusercontent.com/Mechres/ocak/master/install.sh | sh
#
# Downloads the latest release (or OCAK_VERSION, e.g. v0.14.0), checks it against the release's SHA256SUMS.txt and
# installs `ocak` and `ocakd` into OCAK_INSTALL_DIR (default ~/.local/bin). Nothing outside that folder is changed.
set -eu

REPO="Mechres/ocak"
INSTALL_DIR="${OCAK_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${OCAK_VERSION:-}"

say() { printf '%s\n' "$*"; }
die() { printf 'ocak install: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
    Linux) ;;
    *) die "this script installs the Linux build; on Windows use install.ps1, elsewhere build from source (see README)" ;;
esac
case "$(uname -m)" in
    x86_64 | amd64) ;;
    *) die "prebuilt binaries are x86_64 only (this machine is $(uname -m)); build from source (see README)" ;;
esac

if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL --retry 3 -o "$2" "$1"; }
    latest_url() { curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -q -O "$2" "$1"; }
    latest_url() { wget -q -S --spider "https://github.com/$REPO/releases/latest" 2>&1 | sed -n 's/^ *[Ll]ocation: *//p' | tail -n 1; }
else
    die "needs curl or wget"
fi

if command -v sha256sum >/dev/null 2>&1; then
    sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
    sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
    die "needs sha256sum or shasum to verify the download"
fi

if [ -z "$VERSION" ]; then
    # github.com/<repo>/releases/latest redirects to .../releases/tag/<tag>: no API call, no rate limit.
    VERSION="$(latest_url | tr -d '\r' | sed -n 's#.*/releases/tag/##p')"
    [ -n "$VERSION" ] || die "could not find the latest release; set OCAK_VERSION=vX.Y.Z"
fi
case "$VERSION" in v*) ;; *) VERSION="v$VERSION" ;; esac

ASSET="ocak-$VERSION-x86_64-linux.tar.gz"
BASE="https://github.com/$REPO/releases/download/$VERSION"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT INT TERM

say "Downloading Ocak $VERSION..."
fetch "$BASE/$ASSET" "$TMP/$ASSET" || die "download failed: $BASE/$ASSET"
fetch "$BASE/SHA256SUMS.txt" "$TMP/SHA256SUMS.txt" || die "download failed: $BASE/SHA256SUMS.txt"

want="$(awk -v f="$ASSET" '$2 == f || $2 == "*" f { print $1 }' "$TMP/SHA256SUMS.txt")"
[ -n "$want" ] || die "$ASSET is not listed in SHA256SUMS.txt"
got="$(sha256 "$TMP/$ASSET")"
[ "$want" = "$got" ] || die "checksum mismatch for $ASSET (expected $want, got $got)"

mkdir -p "$TMP/x"
tar -xzf "$TMP/$ASSET" -C "$TMP/x"
mkdir -p "$INSTALL_DIR"
for bin in ocak ocakd; do
    [ -f "$TMP/x/$bin" ] || die "$bin is missing from $ASSET"
    # Install through a temporary name so a running ocakd keeps its old binary until it restarts.
    cp "$TMP/x/$bin" "$INSTALL_DIR/.$bin.new"
    chmod 755 "$INSTALL_DIR/.$bin.new"
    mv -f "$INSTALL_DIR/.$bin.new" "$INSTALL_DIR/$bin"
done
say "Installed ocak and ocakd $VERSION to $INSTALL_DIR"

case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        say ""
        say "$INSTALL_DIR is not on your PATH. Add it, for example:"
        say "  echo 'export PATH=\"$INSTALL_DIR:\$PATH\"' >> ~/.bashrc   (or ~/.zshrc; fish: fish_add_path $INSTALL_DIR)"
        ;;
esac

# Ocak's GPU backend needs the Vulkan loader and a Vulkan driver (Mesa RADV / ANV, or NVIDIA's).
if ! { command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1'; } \
    && ! ls /usr/lib/libvulkan.so.1 /usr/lib64/libvulkan.so.1 /usr/lib/x86_64-linux-gnu/libvulkan.so.1 >/dev/null 2>&1; then
    say ""
    say "Warning: the Vulkan loader (libvulkan.so.1) was not found, so only --backend cpu will work."
    say "  Debian/Ubuntu: sudo apt install libvulkan1 mesa-vulkan-drivers"
    say "  Fedora:        sudo dnf install vulkan-loader mesa-vulkan-drivers"
    say "  Arch:          sudo pacman -S vulkan-icd-loader vulkan-radeon   (or vulkan-intel / nvidia-utils)"
fi

say ""
say "Next steps:"
say "  ocak hw                              # check that your GPU is found"
say "  ocak pull unsloth/Qwen3-4B-GGUF      # download a model into ~/models"
say "  ocak chat Qwen3-4B                   # chat in the terminal"
say "  ocakd --max-ctx 32768                # start the server (web UI at http://127.0.0.1:8090/ui)"
if "$INSTALL_DIR/ocak" connect --help >/dev/null 2>&1; then
    say "  ocak connect claude                  # use it from Claude Code (also: opencode, pi)"
fi
