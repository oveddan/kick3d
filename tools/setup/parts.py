"""What a working copy of this project consists of: its Python environment, its downloaded files and its built page.

setup.py puts these in place, check.py says which are there. Standard library only, and Python 3.9 is enough.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import NamedTuple

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
OLDEST_NODE = (22, 18)  # the page's tests are TypeScript files that Node runs as they are

HELPER_VARIABLE, HELPER_DEFAULT = "KICK3D_KEYHELPER", "http://127.0.0.1:8799"
POSE_VARIABLE, POSE_DEFAULT = "KICK3D_VITPOSE", "http://127.0.0.1:8782"
MOST_CALLS_VARIABLE, MOST_CALLS_DEFAULT = "KICK3D_MOST_CALLS", 10_600  # as pipeline/workflows_run/run.py has them

GET_UV = "see https://docs.astral.sh/uv/getting-started/installation/"
GET_NODE = "get version 24 from https://nodejs.org/en/download"
SETUP = "python3 tools/setup/setup.py"


# The one Python environment: pyproject.toml and uv.lock in this folder say what is in its .venv
ENVIRONMENT_FOLDER = "pipeline/workflow"
ENVIRONMENT_PYTHON = "pipeline/workflow/.venv/bin/python"
# What a run and the tests import. The last is the Workflow engine, which needs most of the others.
MODULES = ("numpy", "scipy", "cv2", "av", "yaml", "requests", "supervision", "pytest", "torch", "torchvision", "transformers", "huggingface_hub",
           "safetensors", "inference", "inference_sdk", "roboflow_workflows.execution_engine.core")


class Download(NamedTuple):
    place: str  # from the project folder
    address: str
    size: int  # bytes
    sha256: str

    @property
    def file(self) -> Path:
        return PROJECT / self.place

    def is_there(self) -> bool:
        """By its size: reading gigabytes for the checksum takes too long for every check."""
        return self.file.is_file() and self.file.stat().st_size == self.size

    def is_right(self) -> bool:
        return self.is_there() and sha256_of(self.file) == self.sha256

    @property
    def unfinished(self) -> Path:
        """Where it is until all of it is there."""
        return self.file.with_name(self.file.name + ".part")

    def bytes_so_far(self) -> int:
        """Of an earlier try. 0 if that is more than the whole file, which cannot be gone on with."""
        size = self.unfinished.stat().st_size if self.unfinished.is_file() else 0
        return size if size <= self.size else 0


class Weights(NamedTuple):
    """Files that are used together: a model's weights, and its code or settings if those are not in a package."""
    name: str
    purpose: str
    license: str
    files: tuple[Download, ...]

    def missing(self, with_checksums: bool = False) -> list[Download]:
        """The files that are not there or have a wrong size; with_checksums reads them whole and finds wrong contents too."""
        return [download for download in self.files if not (download.is_right() if with_checksums else download.is_there())]


def from_pnlcalib(place: str, size: int, sha256: str) -> Download:
    """A source file of PnLCalib, at the commit that the camera step was made with."""
    return Download("pipeline/autocam/downloads/pnlcalib_code/" + place,
                    "https://raw.githubusercontent.com/mguti97/PnLCalib/42088864170f75ea02e76d20e9a9a1db59edb3e3/" + place, size, sha256)


def from_pnlcalib_release(name: str, size: int, sha256: str) -> Download:
    return Download("pipeline/autocam/downloads/pnlcalib_weights/" + name,
                    "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/" + name, size, sha256)


def from_vitpose(name: str, size: int, sha256: str) -> Download:
    """Put where the Hugging Face library looks for this revision, so that the pose service finds it without a network."""
    revision = "9f36d7aec1800d23e97f10c2e74393aee92aa53f"
    return Download("pipeline/vitpose/hf_cache/hub/models--usyd-community--vitpose-plus-huge/snapshots/%s/%s" % (revision, name),
                    "https://huggingface.co/usyd-community/vitpose-plus-huge/resolve/%s/%s" % (revision, name), size, sha256)


WEIGHTS = (
    Weights("pnlcalib", "finds the pitch markings, for the cameras", "code GPL, weights CC BY 4.0", (
        from_pnlcalib("LICENSE", 19051, "3bf4be6dbff9fc3afe4583d3ca4291096cfb2eb5a37907fb833b7e3489e56c68"),
        from_pnlcalib("config/hrnetv2_w48.yaml", 725, "1197a64ffaadc93b0d4be22b68f19bbefbeda645bcc32ee2a3a19b905d81900a"),
        from_pnlcalib("config/hrnetv2_w48_l.yaml", 725, "5fa19ede937ef5ff8dbf844a6a76643da15c5cc16fe5b71fa81ee69b3b88dbd8"),
        from_pnlcalib("model/cls_hrnet.py", 18820, "fb86fd7638ffed448f4438463cb6abb62ea6333eb77e6d214fea6a3936d97679"),
        from_pnlcalib("model/cls_hrnet_l.py", 18693, "bb3fcf85fb9a8941d66ada1a68a1ec3025dc32f1e7e9c70c83531d015c45314e"),
        from_pnlcalib("utils/utils_heatmap.py", 23756, "b2ae3b0790c47e721414b020428f96182f1056cf6e2a6460241d5fdfe00b265a"),
        from_pnlcalib_release("MV_kp", 264964645, "d6cc28f8c342b9aae46b9adbeec196cdf10f6bd8759771aa61c55c620c20bf20"),
        from_pnlcalib_release("MV_lines", 264857893, "462ac7b3692d368dac1341a5af90143c1b8ce9e97d257b3787039b8cbc5af274"),
    )),
    Weights("vitpose", "finds the joints", "see its page on Hugging Face", (
        from_vitpose("config.json", 2484, "4484df364ec92bd4f8d7e32ca779e1c2d41227cb3f6010b2eb6afd72086deba9"),
        from_vitpose("preprocessor_config.json", 363, "9b11cadc98c30b968a70cc1658ce1fbd74b721b0f21402a2ff8bc1dc9d1474a0"),
        from_vitpose("model.safetensors", 3597730876, "0ecb49f1ab0b18cc2f18446b8100442cec88bd99dd53779ad5a7f8c71aa08506"),
    )),
    Weights("vitpose-toes", "finds the toes", "its page states none", (
        Download("pipeline/vitpose_wholebody/weights/vitpose+_huge.pth",
                 "https://huggingface.co/nielsr/vitpose-original-checkpoints/resolve/ec454576043d077a25899936bbd76587c7ea77e8/vitpose%2B_huge.pth",
                 3723960207, "a714ae5f0b45f7a3f1a86624cf7382913454ee1d61a4ae5f06c40573d5b6a459"),
    )),
)


def sha256_of(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as content:
        for block in iter(lambda: content.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def in_words(size: float) -> str:
    """1234567 -> "1.2 MB"."""
    for unit, bytes_in_it in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if size >= bytes_in_it:
            return "%.1f %s" % (size / bytes_in_it, unit)
    return "%d bytes" % size
