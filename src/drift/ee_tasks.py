"""Batch tasks: submit once, wait with a progress bar, meter EECU from the task metadata, fetch from Drive."""

from __future__ import annotations

import os
import hashlib
import inspect
import json
import subprocess
import time
from pathlib import Path

import ee
from tqdm.auto import tqdm

PROJECT = os.environ.get("EE_PROJECT", "")  # your Earth Engine project
FOLDER = "topocorr_exports"  # Drive folder; read through the read-only rclone remote gdrive_ee


class Tasks:
    """Task registry in a JSON file; a task name is submitted only once."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.tasks = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self):
        self.path.write_text(json.dumps(self.tasks, indent=1))

    def spent(self, names=None) -> float:
        """EECU-h of the tasks (all, or those in ``names``), including failed earlier attempts."""
        return sum(t.get("eecu_h", 0) + sum(a.get("eecu_h", 0) for a in t.get("attempts", []))
                   for n, t in self.tasks.items() if names is None or n in names)  # fmt: skip

    def export_name(self, name) -> str:
        """Name of the current attempt's export (file prefix on Drive): ``name``, or ``name_r<k>`` after k failures."""
        return self.tasks.get(name, {}).get("export", name)

    def submit(self, name, make_task):
        """Submit once. A task recorded as FAILED is submitted again under ``<name>_r<k>`` (earlier attempts are kept
        in the record and counted in ``spent``). ``make_task(export_name)`` builds the export; the older form
        ``make_task()`` is accepted for tasks that are never resubmitted."""
        rec = self.tasks.get(name)
        if rec is not None and rec.get("state") != "FAILED":
            return
        takes_name = len(inspect.signature(make_task).parameters) > 0
        attempts = []
        if rec is not None:
            if not takes_name:
                raise RuntimeError(f"{name} failed; resubmission needs make_task(export_name)")
            attempts = rec.pop("attempts", []) + [rec]
        export = name if not attempts else f"{name}_r{len(attempts)}"
        t = make_task(export) if takes_name else make_task()
        t.start()
        self.tasks[name] = {"id": t.id, "submitted": time.strftime("%Y-%m-%d %H:%M:%S"), "export": export}
        if attempts:
            self.tasks[name]["attempts"] = attempts
            tqdm.write(f"{name}: earlier attempt failed, resubmitted as {export}")
        self.save()

    def wait(self, names, poll=20):
        names = [n for n in names if n in self.tasks]
        done = {n for n in names if "state" in self.tasks[n]}
        bar = tqdm(total=len(names), initial=len(done), desc="Earth Engine tasks")
        while len(done) < len(names):
            for n in names:
                if n in done:
                    continue
                st = ee.data.getTaskStatus(self.tasks[n]["id"])[0]
                if st["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
                    op = ee.data.getOperation(f"projects/{PROJECT}/operations/{self.tasks[n]['id']}")
                    meta = op.get("metadata", {})
                    self.tasks[n].update(state=st["state"], error=st.get("error_message", ""),
                                         eecu_h=float(meta.get("batchEecuUsageSeconds", 0) or 0) / 3600)  # fmt: skip
                    self.save()
                    done.add(n)
                    bar.update(1)
                    tqdm.write(f"{n}: {st['state']} {self.tasks[n]['eecu_h']:.4f} EECU-h {self.tasks[n]['error']}")
            if len(done) < len(names):
                bar.set_postfix_str(f"{len(names) - len(done)} running")
                time.sleep(poll)
        bar.close()


def _remote(drive_folder: str | None) -> tuple[str, list[str]]:
    """rclone path prefix and flags. The remote gdrive_ee (read-only) is rooted at FOLDER; other export folders sit in
    the Drive root and are reached by overriding the root folder for that command only (the remote stays read-only)."""
    if drive_folder in (None, FOLDER):
        return "gdrive_ee:", []
    return f"gdrive_ee:{drive_folder}/", ["--drive-root-folder-id", "root"]


def fetch(filename: str, folder: Path, drive_folder: str | None = None) -> Path:
    """Copy one exported file from Drive (rclone remote gdrive_ee) unless it is already here."""
    target = Path(folder) / filename
    base, flags = _remote(drive_folder)
    for _ in range(6):  # Drive can take a minute to list a new export
        if target.exists() and target.stat().st_size > 0:
            return target
        subprocess.run(["rclone", "copyto", *flags, f"{base}{filename}", str(target)], check=False)
        if not (target.exists() and target.stat().st_size > 0):
            time.sleep(20)
    raise FileNotFoundError(f"{filename} not on Drive yet; rerun the cell")


def drive_files(export: str, drive_folder: str | None = None) -> list[dict]:
    """Files of one export on Drive (``export.<ext>`` or the split parts ``export-<offsets>.<ext>``), with size and
    MD5."""
    base, flags = _remote(drive_folder)
    out = subprocess.run(["rclone", "lsjson", *flags, base, "--files-only", "--hash", "--hash-type", "md5"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    files = []
    for f in json.loads(out.stdout or "[]"):
        stem = f["Name"].rsplit(".", 1)[0]
        if stem == export or stem.startswith(f"{export}-"):
            files.append({"name": f["Name"], "size": f["Size"], "md5": (f.get("Hashes") or {}).get("md5", "")})
    return sorted(files, key=lambda f: f["name"])


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify(files: list[dict], folder: Path) -> list[str]:
    """Names of Drive files whose local copy in ``folder`` is missing or differs in size or MD5 (empty list: all equal)."""
    bad = []
    for f in files:
        p = Path(folder) / f["name"]
        if not p.exists() or p.stat().st_size != f["size"] or md5(p) != f["md5"]:
            bad.append(f["name"])
    return bad
