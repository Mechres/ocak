#!/usr/bin/env python3
"""Writes the licence notices of the crates compiled into ocak / ocakd for the host platform.

Usage: ci/third_party_licenses.py OUTPUT (run by the release workflow, from the repository root)
"""
import json
import pathlib
import subprocess
import sys

NAMES = ("license", "licence", "copying", "copyright", "notice", "unlicense")


def cargo(*args):
    return subprocess.run(["cargo", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


def main():
    host = next(l.split()[1] for l in subprocess.run(["rustc", "-vV"], check=True, stdout=subprocess.PIPE,
                encoding="utf-8").stdout.splitlines() if l.startswith("host:"))
    tree = cargo("tree", "--locked", "-p", "ocak-cli", "-e", "normal", "--target", host, "--prefix", "none", "-f", "{p}")
    used = {tuple(l.split()[:2]) for l in tree.splitlines() if l.strip()}
    meta = json.loads(cargo("metadata", "--locked", "--format-version", "1", "--filter-platform", host))
    crates = sorted((p for p in meta["packages"] if p["source"] and (p["name"], "v" + p["version"]) in used),
                    key=lambda p: (p["name"], p["version"]))
    if not crates:
        sys.exit("no third-party crates found")

    texts, missing = {}, []  # licence text -> crates that ship it
    lines = ["Ocak includes the following third-party Rust crates. Their source code is available from the",
             "linked repositories and from https://crates.io.", ""]
    for p in crates:
        label = f"{p['name']} {p['version']}"
        lines.append(f"- {label} ({p['license'] or 'see licence file'}) {p['repository'] or ''}".rstrip())
        root = pathlib.Path(p["manifest_path"]).parent
        files = {f for f in root.iterdir() if f.is_file() and f.name.lower().startswith(NAMES)}
        if p["license_file"]:
            files.add(root / p["license_file"])
        if not files:
            missing.append(f"{label}: {p['license']}, {', '.join(p['authors']) or 'authors not listed'}")
        for f in sorted(files):
            texts.setdefault(f.read_text(encoding="utf-8", errors="replace").strip(), []).append(label)
    if missing:
        lines += ["", "These crates ship no licence file; their declared licence and authors:", ""]
        lines += [f"- {m}" for m in missing]
    for text, owners in texts.items():
        lines += ["", "=" * 80, ", ".join(dict.fromkeys(owners)), "=" * 80, "", text]
    pathlib.Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(crates)} crates, {len(texts)} licence texts, {len(missing)} without a licence file")


if __name__ == "__main__":
    main()
