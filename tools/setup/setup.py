#!/usr/bin/env python3
"""Sets up this project after `git clone`, on a Mac with Apple silicon or on Linux. Safe to run again: it skips what is there.

    python3 tools/setup/setup.py                  # everything, with 7.9 GB of model weights
    python3 tools/setup/setup.py --no-weights     # enough for the tests and the page
    python3 tools/setup/setup.py --only-weights   # for Docker, which has the rest in its image

1. checks that uv and Node are there (it installs neither)
2. makes the Python environment pipeline/workflow/.venv from its lock file, pipeline/workflow/uv.lock
3. installs the web page's packages and builds the page
4. downloads the model weights and checks each file's SHA-256

The same command for a Mac, for Linux and inside the Docker image. Nothing is installed outside this folder, except in uv's and npm's
own caches. Then: python3 tools/setup/check.py
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
import shutil
import ssl
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parts  # noqa: E402

ONE_READ = 1 << 20
ONE_LINE_EVERY = 500_000_000  # bytes of a download
SPARE_ROOM = 2_000_000_000  # bytes to leave free on the disk


class Problem(Exception):
    """What is wrong and what to do about it."""


def say(text: str) -> None:
    print(text, flush=True)


# ---- the programs this needs
def node_version() -> tuple[int, int] | None:
    if not shutil.which("node"):
        return None
    told = subprocess.run(["node", "--version"], stdout=subprocess.PIPE, text=True).stdout
    found = re.match(r"v(\d+)\.(\d+)", told)
    return (int(found.group(1)), int(found.group(2))) if found else None


def check_programs(with_page: bool) -> None:
    wrong = []
    if not shutil.which("uv"):
        wrong.append("uv is not installed: " + parts.GET_UV)
    version, oldest = node_version(), "%d.%d" % parts.OLDEST_NODE
    if with_page and (version is None or not shutil.which("npm")):
        wrong.append("Node.js with npm is not installed (%s or later): %s" % (oldest, parts.GET_NODE))
    elif with_page and version < parts.OLDEST_NODE:
        wrong.append("Node.js %d.%d is too old, %s or later is needed: %s" % (*version, oldest, parts.GET_NODE))
    if wrong:
        raise Problem("\n".join(wrong))


def run(command: list[str]) -> None:
    say("$ " + " ".join(command))
    # an environment that is active in this terminal must not be the one that is changed
    environment = {name: value for name, value in os.environ.items() if name not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    if subprocess.run(command, cwd=parts.PROJECT, env=environment).returncode:
        raise Problem("this command failed: " + " ".join(command))


# ---- the environment and the page
def torch_build(asked: str) -> str:
    """"gpu" or "cpu": which of the two builds of PyTorch in the lock files to install."""
    if asked != "auto":
        return asked
    return "gpu" if sys.platform == "darwin" or shutil.which("nvidia-smi") else "cpu"


def make_environment(build: str) -> None:
    say("\nThe Python environment, %s/.venv (PyTorch for %s)" % (parts.ENVIRONMENT_FOLDER, build.upper()))
    run(["uv", "sync", "--frozen", "--project", parts.ENVIRONMENT_FOLDER, "--extra", build])


def build_page() -> None:
    say("\nThe web page")
    run(["npm", "ci", "--no-audit", "--no-fund"])
    run(["npm", "run", "build"])


# ---- the weights
def sha256_of(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as content:
        while block := content.read(ONE_READ):
            digest.update(block)
    return digest.hexdigest()


def trusted_certificates() -> ssl.SSLContext:
    """Python's own list, or the one of macOS: Python from python.org comes without any."""
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not context.cert_store_stats()["x509_ca"]:
        context.load_verify_locations("/etc/ssl/cert.pem")
    return context


def fetch(download: parts.Download) -> None:
    """Downloads one file beside its place, goes on where an earlier try stopped, and moves it there once its checksum is right."""
    unfinished = download.file.with_name(download.file.name + ".part")
    unfinished.parent.mkdir(parents=True, exist_ok=True)
    have = unfinished.stat().st_size if unfinished.is_file() else 0
    if have < download.size:
        request = urllib.request.Request(download.address, headers={"User-Agent": "kick3d-setup"})
        if have:
            request.add_header("Range", "bytes=%d-" % have)
        with urllib.request.urlopen(request, timeout=60, context=trusted_certificates()) as answer:
            goes_on = answer.status == 206
            have = have if goes_on else 0
            told = have
            with open(unfinished, "ab" if goes_on else "wb") as content:
                while block := answer.read(ONE_READ):
                    content.write(block)
                    have += len(block)
                    if have - told >= ONE_LINE_EVERY:
                        told = have
                        say("    %s of %s" % (parts.in_words(have), parts.in_words(download.size)))
    if have < download.size:
        raise Problem("%s stopped after %s of %s. Run this again to go on from there"
                      % (download.address, parts.in_words(have), parts.in_words(download.size)))
    if have != download.size or sha256_of(unfinished) != download.sha256:
        unfinished.unlink()
        raise Problem("%s is not the file that was expected (wrong checksum); it was removed" % download.address)
    unfinished.replace(download.file)


def fetch_weights() -> None:
    say("\nModel weights")
    missing = [download for weights in parts.WEIGHTS for download in weights.missing()]
    to_fetch = sum(download.size for download in missing)
    free = shutil.disk_usage(parts.PROJECT).free
    if missing and free < to_fetch + SPARE_ROOM:
        raise Problem("%s to download, but only %s free on this disk" % (parts.in_words(to_fetch), parts.in_words(free)))
    for weights in parts.WEIGHTS:
        still_missing = weights.missing()
        about = "%s (%s; license: %s)" % (weights.name, weights.purpose, weights.license)
        if not still_missing:
            say("  there already: " + about)
            continue
        say("  downloading %s: %s" % (parts.in_words(sum(download.size for download in still_missing)), about))
        for download in still_missing:
            say("  %s  %s" % (download.place, parts.in_words(download.size)))
            try:
                fetch(download)
            except (OSError, http.client.HTTPException) as error:
                raise Problem("%s could not be downloaded (%s). Run this again to go on" % (download.address, error))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-weights", action="store_true", help="leave out the model weights: enough for the tests and the page")
    parser.add_argument("--no-page", action="store_true", help="leave out the web page; Node is not needed then")
    parser.add_argument("--torch", choices=("auto", "gpu", "cpu"), default="auto",
                        help="which PyTorch on Linux; auto: gpu (CUDA, about 3 GB more to download) if nvidia-smi is there, else cpu")
    parser.add_argument("--only-weights", action="store_true", help="fetch the model weights and nothing else, for Docker; needs neither uv nor Node")
    arguments = parser.parse_args()
    if arguments.no_weights and arguments.only_weights:
        parser.error("--no-weights and --only-weights leave nothing to do")
    try:
        if not arguments.only_weights:
            check_programs(with_page=not arguments.no_page)
            make_environment(torch_build(arguments.torch))
            if not arguments.no_page:
                build_page()
        if arguments.no_weights:
            say("\nModel weights left out (--no-weights)")
        else:
            fetch_weights()
    except Problem as problem:
        say("\nPROBLEM: %s" % problem)
        return 1
    say("\nDone. What is there and what is missing: python3 tools/setup/check.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
