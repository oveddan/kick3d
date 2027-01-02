#!/usr/bin/env python3
"""Sets up this project after `git clone`, on a Mac with Apple silicon or on Linux. Safe to run again: it skips what is there.

    python3 tools/setup/setup.py                  # everything, with 7.9 GB of model weights
    python3 tools/setup/setup.py --no-weights     # enough for the tests and the page
    python3 tools/setup/setup.py --only-weights   # for Docker, which has the rest in its image
    python3 tools/setup/setup.py --only-weights --checksums      # also replaces files with the right size and wrong contents

1. checks that uv and Node are there (it installs neither)
2. makes the Python environment pipeline/workflow/.venv from its lock file, pipeline/workflow/uv.lock
3. installs the web page's packages and builds the page
4. downloads the model weights and checks each file's SHA-256

The same command for a Mac, for Linux and inside the Docker image. Nothing is installed outside this folder, except in uv's and npm's
own caches. Then: python3 tools/setup/check.py
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import http.client
import os
import re
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from http import HTTPStatus
from pathlib import Path

if sys.version_info < (3, 9):
    sys.exit("Python 3.9 or later is needed, this is %d.%d. With uv: uv run --no-project --python 3.12 tools/setup/setup.py" % sys.version_info[:2])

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
def trusted_certificates() -> ssl.SSLContext:
    """Python's own list, or the one of macOS: Python from python.org comes without any."""
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not context.cert_store_stats()["x509_ca"]:
        context.load_verify_locations("/etc/ssl/cert.pem")
    return context


def receive(download: parts.Download) -> None:
    """Downloads into `download.unfinished`, and goes on where an earlier try stopped if the server can."""
    have = download.bytes_so_far()
    if have == download.size:
        return
    request = urllib.request.Request(download.address, headers={"User-Agent": "kick3d-setup"})
    if have:
        request.add_header("Range", "bytes=%d-" % have)
    with urllib.request.urlopen(request, timeout=60, context=trusted_certificates()) as answer:
        goes_on = answer.status == 206
        have = told = have if goes_on else 0
        with open(download.unfinished, "ab" if goes_on else "wb") as content:
            for block in iter(lambda: answer.read(ONE_READ), b""):
                content.write(block)
                have += len(block)
                if have - told >= ONE_LINE_EVERY:
                    told = have
                    say("    %s of %s" % (parts.in_words(have), parts.in_words(download.size)))
    if have < download.size:
        raise Problem("%s stopped after %s of %s. Run this again to go on from there"
                      % (download.address, parts.in_words(have), parts.in_words(download.size)))


def fetch(download: parts.Download) -> None:
    """Downloads one file beside its place and moves it there once its checksum is right. What an earlier try left is used once:
    if the server refuses to go on from it, or the whole turns out wrong, the file is fetched from the start."""
    download.file.parent.mkdir(parents=True, exist_ok=True)
    if download.bytes_so_far():
        try:
            receive(download)
        except urllib.error.HTTPError as error:
            if error.code != HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE:
                raise
        if parts.sha256_of(download.unfinished) != download.sha256:
            say("    what was there of %s cannot be used; from the start" % download.file.name)
            download.unfinished.unlink()
    if not download.unfinished.is_file() or download.unfinished.stat().st_size != download.size:
        download.unfinished.unlink(missing_ok=True)
        receive(download)
    if parts.sha256_of(download.unfinished) != download.sha256:
        download.unfinished.unlink()
        raise Problem("%s is not the file that was expected (wrong checksum); it was removed" % download.address)
    download.unfinished.replace(download.file)


def fetch_weights(with_checksums: bool = False) -> None:
    say("\nModel weights" + (", every file read whole" if with_checksums else ""))
    missing = {weights.name: weights.missing(with_checksums) for weights in parts.WEIGHTS}
    to_fetch = sum(download.size - download.bytes_so_far() for downloads in missing.values() for download in downloads)
    free = shutil.disk_usage(parts.PROJECT).free
    if to_fetch and free < to_fetch + SPARE_ROOM:
        raise Problem("%s to download, but only %s free on this disk" % (parts.in_words(to_fetch), parts.in_words(free)))
    for weights in parts.WEIGHTS:
        about = "%s (%s; license: %s)" % (weights.name, weights.purpose, weights.license)
        if not missing[weights.name]:
            say("  there already: " + about)
            continue
        say("  downloading %s: %s" % (parts.in_words(sum(download.size for download in missing[weights.name])), about))
        for download in missing[weights.name]:
            say("  %s  %s" % (download.place, parts.in_words(download.size)))
            try:
                fetch(download)
            except (OSError, http.client.HTTPException) as error:
                raise Problem("%s could not be downloaded (%s). Run this again to go on" % (download.address, error))


@contextlib.contextmanager
def only_one_setup() -> Iterator[None]:
    """Two at once would write into the same files. The lock goes with the process, however it ends."""
    with open(parts.PROJECT / "tools/setup/.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem("another setup is running in this folder; wait until it has ended")
        yield


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-weights", action="store_true", help="leave out the model weights: enough for the tests and the page")
    parser.add_argument("--no-page", action="store_true", help="leave out the web page; Node is not needed then")
    parser.add_argument("--torch", choices=("auto", "gpu", "cpu"), default="auto",
                        help="which PyTorch on Linux; auto: gpu (CUDA, about 3 GB more to download) if nvidia-smi is there, else cpu")
    parser.add_argument("--only-weights", action="store_true", help="fetch the model weights and nothing else, for Docker; needs neither uv nor Node")
    parser.add_argument("--checksums", action="store_true", help="read the weights that are there whole, and fetch those again whose SHA-256 is wrong")
    arguments = parser.parse_args()
    if arguments.no_weights and (arguments.only_weights or arguments.checksums):
        parser.error("--no-weights cannot go with --only-weights or --checksums")
    try:
        with only_one_setup():
            if not arguments.only_weights:
                check_programs(with_page=not arguments.no_page)
                make_environment(torch_build(arguments.torch))
                if not arguments.no_page:
                    build_page()
            if arguments.no_weights:
                say("\nModel weights left out (--no-weights)")
            else:
                fetch_weights(arguments.checksums)
    except Problem as problem:
        say("\nPROBLEM: %s" % problem)
        return 1
    say("\nDone. What is there and what is missing: python3 tools/setup/check.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
