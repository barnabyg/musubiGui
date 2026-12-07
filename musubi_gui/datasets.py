"""Persistent dataset library. Original media stays authoritative and inside configured roots."""

import builtins
import hashlib
import json
import os
import sqlite3
import stat
import subprocess  # nosec B404
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from musubi_gui.settings import atomic_json, load_settings, within_root

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
VIDEOS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
AUDIO = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav"}
# Windows refuses to replace a file another process has open; scanners and readers let go quickly.
CAPTION_REPLACE_SECONDS = 2.0
# Each probe is a short subprocess; a few at once cut scan time without flooding a busy PC.
PROBE_WORKERS = 4
# A managed dataset's folder is named after it; this leaves room for media paths under Windows' 260-character limit.
FOLDER_NAME_LIMIT = 100
RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    *(f"COM{index}" for index in "¹²³"),
    *(f"LPT{index}" for index in "¹²³"),
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def plain_name(name: str, limit: int) -> bool:
    """Whether Windows keeps this exact name for a file or folder: no paths, reserved names or special characters."""
    return not (
        not name
        or len(name) > limit
        or name.startswith(".")
        or name.endswith((".", " "))
        or any(character in name for character in '\\/:\x00<>"|?*')
        or any(ord(character) < 32 for character in name)
        or name.split(".")[0].rstrip(" .").upper() in RESERVED_NAMES
    )


def folder_name(name: str) -> str:
    """The folder a managed dataset with this name lives in, which is the name itself."""
    name = name.strip()
    if not plain_name(name, FOLDER_NAME_LIMIT):
        raise ValueError(
            f"The dataset name is also its folder name, so use up to {FOLDER_NAME_LIMIT} characters without "
            '\\ / : * ? " < > |, a leading dot, a trailing dot or space, or a reserved Windows name such as CON.'
        )
    return name


def content_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CaptionConflict(ValueError):
    """The authoritative sidecar changed after the user loaded it."""


def read_caption(path: Path) -> dict[str, Any]:
    exists = path.exists()
    data = path.read_bytes() if exists else b""
    return {
        "text": data.decode("utf-8-sig"),
        "revision": hashlib.sha256((b"exists:" if exists else b"missing:") + data).hexdigest(),
        "exists": exists,
    }


def regular_path(path: Path, root: Path) -> Path:
    """Reject redirection even inside a root so one item's sidecar cannot target another file."""
    candidate = path.absolute()
    resolved = within_root(candidate, [root])
    error = "Linked or redirected dataset paths cannot be edited or served. Use regular local media/sidecars, or register the resolved physical folder. Linked targets are preserved."
    if candidate != resolved:
        raise ValueError(error)
    current = candidate
    while current.is_relative_to(root):
        try:
            info = current.lstat()
        except FileNotFoundError:
            info = None
        if info and (
            stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(error)
        if current == root:
            break
        current = current.parent
    return candidate


def media_file(path: Path, folder: Path) -> Path:
    path = regular_path(path, folder)
    if not path.is_file():
        raise KeyError("Source media is missing. Restore it and re-scan.")
    return path


class DatasetStore:
    def __init__(self, root: Path):
        self.root = root

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.root / "datasets.sqlite3", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version not in {0, 1}:
                raise ValueError(
                    "Unsupported dataset library version. Preserve datasets.sqlite3 and restore a compatible application."
                )
            if version == 0:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, name TEXT, path TEXT UNIQUE COLLATE NOCASE, managed INTEGER, scan TEXT)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, dataset TEXT, relative TEXT, stamp TEXT, metadata TEXT, valid INTEGER, error TEXT, excluded INTEGER DEFAULT 0, explicit_audio TEXT DEFAULT '', UNIQUE(dataset,relative))"
                    )
                    db.execute("PRAGMA user_version=1")
            with db:
                yield db
        finally:
            db.close()

    def _folder(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute() or value.startswith(("\\\\", "//")) or "://" in value or "\x00" in value:
            raise ValueError("Select an absolute local folder inside a configured dataset root.")
        settings = load_settings(self.root)
        return within_root(path, [Path(value) for value in settings.dataset_roots])

    def register(self, name: str, path: str, managed: bool = False) -> dict[str, Any]:
        if not name.strip() or len(name) > 200:
            raise ValueError("Give the dataset a name of 1–200 characters.")
        folder = self._folder(path)
        if not folder.is_dir():
            raise ValueError("Dataset folder does not exist or is unreadable.")
        with self._db() as db:
            old = db.execute("SELECT id FROM datasets WHERE path=?", (str(folder),)).fetchone()
            if old and managed:
                raise ValueError("Another dataset is already registered at this folder. Choose another dataset name.")
            if old:
                return self.get(str(old["id"]))
            dataset_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO datasets VALUES (?,?,?,?,?)",
                (
                    dataset_id,
                    name.strip(),
                    str(folder),
                    int(managed),
                    json.dumps({"state": "pending", "completed": 0, "total": 0}),
                ),
            )
        return self.get(dataset_id)

    def get(self, dataset_id: str) -> dict[str, Any]:
        with self._db() as db:
            row = db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            if row is None:
                raise KeyError("Dataset was not found.")
            rows = db.execute("SELECT valid,excluded,relative FROM items WHERE dataset=?", (dataset_id,)).fetchall()
        counts = {
            "total": len(rows),
            "valid": 0,
            "included": 0,
            "images": 0,
            "videos": 0,
            "captioned": 0,
            "excluded": 0,
        }
        missing = not Path(row["path"]).is_dir()
        try:
            folder = self._folder(row["path"])
        except (OSError, ValueError):
            folder = None
        for item in rows:
            counts["valid"] += int(item["valid"])
            counts["excluded"] += int(item["excluded"])
            if item["valid"] and not item["excluded"]:
                counts["included"] += 1
                counts["images" if Path(item["relative"]).suffix.lower() in IMAGES else "videos"] += 1
            try:
                if folder is None:
                    continue
                caption = within_root((folder / item["relative"]).with_suffix(".txt"), [folder])
                counts["captioned"] += int(caption.is_file() and bool(caption.read_text(encoding="utf-8").strip()))
            except (OSError, ValueError):
                pass
        return {
            "id": row["id"],
            "name": row["name"],
            "path": row["path"],
            "managed": bool(row["managed"]),
            "missing": missing,
            "counts": counts,
            "scan": json.loads(row["scan"]),
        }

    def list(self) -> list[dict[str, Any]]:
        with self._db() as db:
            identifiers = [str(row[0]) for row in db.execute("SELECT id FROM datasets ORDER BY name,id")]
        return [self.get(identifier) for identifier in identifiers]

    def rename(self, dataset_id: str, name: str) -> dict[str, Any]:
        """Rename a dataset. A managed dataset's folder is renamed with it; a registered folder is the user's own."""
        name = name.strip()
        if not name or len(name) > 200:
            raise ValueError("Give the dataset a name of 1–200 characters.")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT path,managed,scan FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            if row is None:
                raise KeyError("Dataset was not found.")
            old = Path(row["path"])
            new = old.with_name(folder_name(name)) if row["managed"] else old
            moved = new.name != old.name
            if moved:
                self._move_folder(db, dataset_id, old, new, json.loads(row["scan"])["state"])
            try:
                if moved:
                    self._move_paths(db, dataset_id, old, new)
                db.execute("UPDATE datasets SET name=? WHERE id=?", (name, dataset_id))
                db.commit()
            except BaseException:
                # The library still names the old folder, so put the folder back.
                if moved:
                    new.rename(old)
                raise
        return self.get(dataset_id)

    def _move_folder(self, db: sqlite3.Connection, dataset_id: str, old: Path, new: Path, scan: str) -> None:
        """Rename a managed dataset's folder on disk, or explain why it stays where it is."""
        if scan in {"pending", "scanning"}:
            raise ValueError("Wait for the dataset scan to finish before renaming it.")
        self._folder(str(new))
        if not old.is_dir():
            raise ValueError("The dataset folder is missing. Restore it before renaming the dataset.")
        # A change of letter case only is the same folder to Windows.
        same = new.name.casefold() == old.name.casefold()
        taken = db.execute("SELECT 1 FROM datasets WHERE path=? AND id<>?", (str(new), dataset_id)).fetchone()
        if taken or (new.exists() and not same):
            raise ValueError(
                f'A folder named "{new.name}" already exists in {new.parent}. Choose another dataset name.'
            )
        try:
            old.rename(new)
        except OSError as error:
            raise ValueError(
                "Windows could not rename the dataset folder. Close anything using its files, such as Explorer or a "
                "media player, and try again. The dataset keeps its old name."
            ) from error

    def _move_paths(self, db: sqlite3.Connection, dataset_id: str, old: Path, new: Path) -> None:
        """Point the library's stored paths at the renamed folder. Items and jobs refer to it by ID."""
        db.execute("UPDATE datasets SET path=? WHERE id=?", (str(new), dataset_id))
        rows = db.execute(
            "SELECT id,explicit_audio FROM items WHERE dataset=? AND explicit_audio<>''", (dataset_id,)
        ).fetchall()
        for item in rows:
            audio = Path(item["explicit_audio"])
            if audio.is_relative_to(old):
                db.execute(
                    "UPDATE items SET explicit_audio=? WHERE id=?", (str(new / audio.relative_to(old)), item["id"])
                )

    def remove(self, dataset_id: str) -> dict[str, str]:
        """Remove the library index only; media, sidecars and recovery evidence stay intact."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT scan FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            if row is None:
                raise KeyError("Dataset was not found.")
            if json.loads(row["scan"])["state"] in {"pending", "scanning"}:
                raise ValueError("Wait for the dataset scan to finish before deleting its library entry.")
            db.execute("DELETE FROM items WHERE dataset=?", (dataset_id,))
            db.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
        return {"id": dataset_id}

    def _progress(self, dataset_id: str, status: dict[str, Any]) -> None:
        with self._db() as db:
            db.execute("UPDATE datasets SET scan=? WHERE id=?", (json.dumps(status), dataset_id))

    def probe(
        self, path: Path, thumbnail: Path | None = None, timeline: bool = False, extension: str | None = None
    ) -> dict[str, Any]:
        args = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).with_name("media_probe.py")), str(path)]
        if thumbnail:
            thumbnail.parent.mkdir(parents=True, exist_ok=True)
            args.extend(["--thumbnail", str(thumbnail)])
        if timeline:
            args.append("--timeline")
        if extension:
            args.extend(["--extension", extension])
        # B603: app interpreter, fixed read-only media probe, and contained file paths.
        try:
            result = subprocess.run(
                args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45
            )  # nosec B603
        except subprocess.TimeoutExpired:
            return {
                "valid": False,
                "error": "Media inspection exceeded 45 seconds. Use a shorter clip or exclude this item; the original source is preserved.",
            }
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("MUSUBI_MEDIA=") and result.returncode == 0:
                return dict(json.loads(line.removeprefix("MUSUBI_MEDIA=")))
        return {
            "valid": False,
            "error": "The application media decoder failed. Repair the locked application environment and re-scan this item.",
        }

    @staticmethod
    def item_id(dataset_id: str, relative: str) -> str:
        return hashlib.sha256((dataset_id + "/" + relative).encode()).hexdigest()[:32]

    def thumbnail(self, item_id: str) -> Path:
        return self.root / "thumbnails" / f"{item_id}.jpg"

    def _save_item(
        self,
        db: sqlite3.Connection,
        dataset_id: str,
        item_id: str,
        relative: str,
        stamp: str,
        inspected: dict[str, Any],
    ) -> None:
        db.execute(
            "INSERT INTO items(id,dataset,relative,stamp,metadata,valid,error) VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET stamp=excluded.stamp,metadata=excluded.metadata,valid=excluded.valid,error=excluded.error",
            (
                item_id,
                dataset_id,
                relative,
                stamp,
                json.dumps(inspected.get("metadata", {})),
                int(inspected["valid"]),
                inspected.get("error", ""),
            ),
        )

    def add_item(self, dataset_id: str, path: Path, inspected: dict[str, Any] | None = None) -> None:
        """Record one new media file without rescanning the dataset.

        `inspected` is a probe of this file whose thumbnail is already in place; without it the file is probed here.
        """
        folder = self.folder(dataset_id)
        relative = path.relative_to(folder).as_posix()
        item_id = self.item_id(dataset_id, relative)
        resolved = regular_path(path, folder)
        info = resolved.stat()
        if inspected is None:
            inspected = self.probe(resolved, self.thumbnail(item_id))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            known = db.execute("SELECT 1 FROM items WHERE id=?", (item_id,)).fetchone()
            self._save_item(db, dataset_id, item_id, relative, f"{info.st_mtime_ns}:{info.st_size}", inspected)
            row = db.execute("SELECT scan FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            scan = json.loads(row["scan"])
            # A finished scan's count stays true; a running scan reports its own progress.
            if not known and scan["state"] == "complete":
                scan.update(completed=scan["completed"] + 1, total=scan["total"] + 1)
                db.execute("UPDATE datasets SET scan=? WHERE id=?", (json.dumps(scan), dataset_id))

    def managed(self, dataset_id: str) -> bool:
        with self._db() as db:
            row = db.execute("SELECT managed FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        if row is None:
            raise KeyError("Dataset was not found.")
        return bool(row["managed"])

    def _inspect(self, dataset_id: str, folder: Path, path: Path) -> tuple[str, str, str, dict[str, Any]] | None:
        """Probe one media file for a scan, or return None when its stored inspection is current."""
        relative = path.relative_to(folder).as_posix()
        item_id = self.item_id(dataset_id, relative)
        thumbnail = self.thumbnail(item_id)
        try:
            resolved = regular_path(path, folder)
            info = resolved.stat()
            stamp = f"{info.st_mtime_ns}:{info.st_size}"
            with self._db() as db:
                old = db.execute("SELECT stamp,valid FROM items WHERE id=?", (item_id,)).fetchone()
            if old and old["valid"] and old["stamp"] == stamp and thumbnail.is_file():
                return None
            return item_id, relative, stamp, self.probe(resolved, thumbnail)
        except ValueError as error:
            return item_id, relative, "", {"valid": False, "error": str(error)}
        except (OSError, subprocess.SubprocessError):
            return (
                item_id,
                relative,
                "",
                {
                    "valid": False,
                    "error": "Media is unreadable or escapes the registered folder. Restore access or exclude this item.",
                },
            )

    def scan(self, dataset_id: str) -> dict[str, Any]:
        folder = self.folder(dataset_id)
        if not folder.is_dir():
            self._progress(
                dataset_id,
                {
                    "state": "failed",
                    "completed": 0,
                    "total": 0,
                    "error": "Dataset folder is missing. Restore its original location and re-scan.",
                },
            )
            return self.get(dataset_id)
        paths = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGES | VIDEOS)
        seen = {path.relative_to(folder).as_posix() for path in paths}
        self._progress(dataset_id, {"state": "scanning", "completed": 0, "total": len(paths)})
        with ThreadPoolExecutor(PROBE_WORKERS) as pool:
            inspections = [pool.submit(self._inspect, dataset_id, folder, path) for path in paths]
            for completed, inspection in enumerate(as_completed(inspections), start=1):
                result = inspection.result()
                if result:
                    item_id, relative, stamp, inspected = result
                    with self._db() as db:
                        self._save_item(db, dataset_id, item_id, relative, stamp, inspected)
                self._progress(dataset_id, {"state": "scanning", "completed": completed, "total": len(paths)})
        with self._db() as db:
            for row in db.execute("SELECT id,relative FROM items WHERE dataset=?", (dataset_id,)).fetchall():
                if row["relative"] not in seen:
                    db.execute(
                        "UPDATE items SET valid=0,error=? WHERE id=?",
                        ("Source media is missing. Restore it and re-scan.", row["id"]),
                    )
        self._progress(dataset_id, {"state": "complete", "completed": len(paths), "total": len(paths)})
        return self.get(dataset_id)

    def media_path(self, dataset_id: str, item_id: str) -> Path:
        folder = self.folder(dataset_id)
        with self._db() as db:
            row = db.execute("SELECT relative FROM items WHERE dataset=? AND id=?", (dataset_id, item_id)).fetchone()
        if row is None:
            raise KeyError("Dataset item was not found.")
        return media_file(folder / row["relative"], folder)

    def delete_item(self, dataset_id: str, item_id: str) -> dict[str, bool | str]:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT relative, scan FROM items JOIN datasets ON datasets.id=items.dataset "
                "WHERE items.dataset=? AND items.id=?",
                (dataset_id, item_id),
            ).fetchone()
            if row is None:
                raise KeyError("Dataset item was not found.")
            if json.loads(row["scan"])["state"] in {"pending", "scanning"}:
                raise ValueError("Wait for the dataset scan to finish before deleting an item.")
            folder = self.folder(dataset_id)
            media = regular_path(folder / row["relative"], folder)
            if media.suffix.lower() not in IMAGES | VIDEOS:
                raise ValueError("Expected an image or video.")
            caption = regular_path(media.with_suffix(".txt"), folder)
            shared = caption.exists() and any(
                other != media
                and other.suffix.lower() in IMAGES | VIDEOS
                and other.with_suffix(".txt") == caption
                and other.is_file()
                for other in media.parent.iterdir()
            )
            # Keep the caption recoverable if Windows refuses to delete an open video.
            staged = None
            if caption.exists() and not shared:
                if not caption.is_file():
                    raise ValueError("The caption path is not a regular file.")
                staged = caption.with_name(f".{uuid.uuid4().hex}.tmp")
                caption.rename(staged)
            try:
                media.unlink(missing_ok=True)
            except OSError as error:
                if staged:
                    staged.rename(caption)
                raise ValueError("Could not delete the media. Close any open file and check permissions.") from error
            db.execute("DELETE FROM items WHERE dataset=? AND id=?", (dataset_id, item_id))
        if staged:
            try:
                staged.unlink()
            except OSError:
                return {"shared_caption": False, "warning": f"Remove the remaining caption manually at {staged}."}
        return {"shared_caption": shared, "warning": ""}

    def folder(self, dataset_id: str) -> Path:
        with self._db() as db:
            row = db.execute("SELECT path FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        if row is None:
            raise KeyError("Dataset was not found.")
        stored = Path(row["path"])
        self._folder(str(stored))
        return regular_path(stored, stored)

    def caption(self, dataset_id: str, item_id: str) -> dict[str, Any]:
        media = self.media_path(dataset_id, item_id)
        path = regular_path(media.with_suffix(".txt"), self.folder(dataset_id))
        return read_caption(path)

    def save_caption(
        self, dataset_id: str, item_id: str, text: str, revision: str, exists: bool = True
    ) -> dict[str, Any]:
        if len(text.encode("utf-8")) > 2 * 1024**2:
            raise ValueError("Caption exceeds the 2 MiB text limit.")
        media = self.media_path(dataset_id, item_id)
        folder = self.folder(dataset_id)
        path = regular_path(media.with_suffix(".txt"), folder)
        history_root = self.root / "caption-history" / item_id
        history_root.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            media_file(media, folder)
            original = read_caption(path)
            if original["revision"] != revision:
                raise CaptionConflict(
                    "Caption changed outside this editor. Your text is retained. Reload the current sidecar before deciding which text to save."
                )
            history_id = uuid.uuid4().hex
            record = {
                "version": 1,
                "id": history_id,
                "dataset_id": dataset_id,
                "item_id": item_id,
                "created_utc": datetime.now(UTC).isoformat(),
                "before": original,
                "after": {"text": text, "exists": exists},
                "state": "prepared",
            }
            history_file = history_root / f"{history_id}.json"
            atomic_json(history_file, record)
            descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-caption-", suffix=".txt")
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                    stream.write(text)
                    stream.flush()
                    os.fsync(stream.fileno())
                regular_path(media, folder)
                regular_path(media.with_suffix(".txt"), folder)
                deadline = time.monotonic() + CAPTION_REPLACE_SECONDS
                while True:
                    # Checked on every attempt, so an external edit made during a wait is never overwritten.
                    if read_caption(path)["revision"] != revision:
                        raise CaptionConflict(
                            "Caption changed during save. Your text is retained; reload and review the external edit."
                        )
                    try:
                        if exists:
                            os.replace(temporary, path)
                        else:
                            path.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                saved = read_caption(path)
                record.update(state="applied", after=saved)
                atomic_json(history_file, record)
                return {**saved, "history_id": history_id}
            finally:
                Path(temporary).unlink(missing_ok=True)

    def caption_history(self, dataset_id: str, item_id: str) -> builtins.list[dict[str, Any]]:
        self.media_path(dataset_id, item_id)
        records = []
        for path in (self.root / "caption-history" / item_id).glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("version") != 1:
                raise ValueError("Unsupported caption history version. Preserve the history files.")
            records.append(record)
        return sorted(records, key=lambda value: value["created_utc"], reverse=True)

    def restore_caption(self, dataset_id: str, item_id: str, history_id: str, revision: str) -> dict[str, Any]:
        history = next(
            (value for value in self.caption_history(dataset_id, item_id) if value["id"] == history_id), None
        )
        if history is None:
            raise KeyError("Caption revision was not found.")
        before = history["before"]
        return self.save_caption(dataset_id, item_id, before["text"], revision, before["exists"])

    def items(self, dataset_id: str) -> builtins.list[dict[str, Any]]:
        with self._db() as db:
            dataset = db.execute("SELECT path FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            if dataset is None:
                raise KeyError("Dataset was not found.")
            rows = db.execute(
                "SELECT * FROM items WHERE dataset=? ORDER BY relative COLLATE NOCASE", (dataset_id,)
            ).fetchall()
        folder = Path(dataset["path"])
        folder_error = ""
        try:
            # Resolve the location once, without computing library counts or rereading sidecars.
            self._folder(str(folder))
            regular_path(folder, folder)
        except (OSError, ValueError) as error:
            folder_error = str(error)
        result = []
        for row in rows:
            item = {
                "id": row["id"],
                "path": row["relative"],
                "name": row["relative"],
                "absolute_path": str(folder / row["relative"]),
                "kind": "image" if Path(row["relative"]).suffix.lower() in IMAGES else "video",
                "valid": bool(row["valid"]),
                "error": row["error"],
                "excluded": bool(row["excluded"]),
                "metadata": json.loads(row["metadata"]),
            }
            try:
                if folder_error:
                    raise ValueError(folder_error)
                # Recheck each path, including the root, so a concurrent junction swap is rejected.
                media = media_file(folder / row["relative"], folder)
                item["caption"] = read_caption(regular_path(media.with_suffix(".txt"), folder))
            except (OSError, ValueError, KeyError) as error:
                item["caption"] = {"text": "", "revision": "", "exists": False, "error": str(error)}
            result.append(item)
        return result

    def manifest(self, dataset_id: str) -> dict[str, Any]:
        items = self.items(dataset_id)
        included = []
        for item in items:
            if item["valid"] and not item["excluded"]:
                path = self.media_path(dataset_id, item["id"])
                audio = self.inspect_h3(dataset_id, item["id"]) if item["kind"] == "video" else None
                included.append({**item, "absolute_path": str(path), "sha256": content_hash(path), "audio": audio})
        manifest = {
            "dataset": self.get(dataset_id),
            "items": included,
            "excluded": [item["id"] for item in items if item["excluded"]],
            "invalid": [
                {"id": item["id"], "name": item["name"], "error": item["error"]} for item in items if not item["valid"]
            ],
        }
        return {**manifest, "digest": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}

    def set_audio(self, dataset_id: str, item_id: str, path: str, frames: int = 124) -> dict[str, Any]:
        self.media_path(dataset_id, item_id)
        if path:
            if not Path(path).is_absolute():
                raise ValueError("Use an absolute audio path inside this registered dataset folder.")
            within_root(Path(path), [self._folder(self.get(dataset_id)["path"])])
        with self._db() as db:
            db.execute("UPDATE items SET explicit_audio=? WHERE id=? AND dataset=?", (path, item_id, dataset_id))
        return self.inspect_h3(dataset_id, item_id, frames)

    def exclude(self, dataset_id: str, item_ids: builtins.list[str], excluded: bool) -> dict[str, Any]:
        known = {item["id"] for item in self.items(dataset_id)}
        if not item_ids or not set(item_ids).issubset(known):
            raise ValueError("Select existing items in this dataset before changing exclusions.")
        with self._db() as db:
            for item_id in set(item_ids):
                db.execute("UPDATE items SET excluded=? WHERE dataset=? AND id=?", (int(excluded), dataset_id, item_id))
        return self.get(dataset_id)

    def create_managed(self, name: str, root: str) -> dict[str, Any]:
        """Create a dataset in a new folder named after it; an existing folder is never taken over."""
        folder = self._folder(root)
        destination = within_root(folder / folder_name(name), [folder])
        folder.mkdir(parents=True, exist_ok=True)
        try:
            destination.mkdir()
        except FileExistsError as error:
            raise ValueError(
                f'A folder named "{destination.name}" already exists in {folder}. Choose another dataset name.'
            ) from error
        try:
            return self.register(name, str(destination), managed=True)
        except Exception:
            destination.rmdir()
            raise

    def inspect_h3(
        self, dataset_id: str, item_id: str, frames: int = 124, *, check_geometry: bool = True
    ) -> dict[str, Any]:
        path = self.media_path(dataset_id, item_id)
        folder = self._folder(self.get(dataset_id)["path"])
        errors: builtins.list[str] = []
        warnings: builtins.list[str] = []
        checked = self.probe(path, timeline=True)
        metadata = checked.get("metadata", {})
        inspection: dict[str, Any] = {
            "source": "missing",
            "audio_path": None,
            "errors": errors,
            "warnings": warnings,
            "coverage": 0.0,
            "metadata": metadata,
            "target_frames": frames,
            "target_fps": 24,
        }
        if not checked["valid"]:
            errors.append(checked.get("error", "Media cannot be decoded."))
            return inspection
        if path.suffix.lower() not in VIDEOS:
            errors.append("The initial H3 T2VA recipe requires video targets.")
        width, height = int(metadata.get("width", 0)), int(metadata.get("height", 0))
        if check_geometry and (width <= 0 or height <= 0 or width % 32 or height % 32):
            errors.append(
                "H3 geometry requires positive width and height in multiples of 32. Re-encode or choose compatible training geometry."
            )
        if frames < 124 or frames > 345 or (frames - 5) % 17:
            errors.append("H3 target frames must follow 17*n+5 from 124 through 345 at 24 fps.")
        required = frames / 24
        if float(metadata.get("duration", 0)) + 1 / 48 < required:
            errors.append(f"Video is too short for {frames} frames at 24 fps; supply at least {required:.3f} seconds.")
        if float(metadata.get("max_video_backwards_seconds", 0)) > 4 / max(float(metadata.get("fps", 24)), 1):
            errors.append("Video timestamps must be nondecreasing. Re-encode the source timeline.")
        with self._db() as db:
            row = db.execute(
                "SELECT explicit_audio FROM items WHERE id=? AND dataset=?", (item_id, dataset_id)
            ).fetchone()
        explicit = str(row["explicit_audio"])
        audio_path: Path | None = None
        if explicit:
            inspection["source"] = "explicit"
            audio_path = within_root(Path(explicit), [folder])
        else:
            candidates = sorted(
                candidate
                for candidate in path.parent.iterdir()
                if candidate.is_file() and candidate.stem == path.stem and candidate.suffix.lower() in AUDIO
            )
            if len(candidates) > 1:
                errors.append(
                    "Multiple same-stem audio sidecars are ambiguous: "
                    + ", ".join(candidate.name for candidate in candidates)
                    + ". Choose an explicit audio source."
                )
                inspection["source"] = "ambiguous"
                return inspection
            if candidates:
                inspection["source"] = "sidecar"
                audio_path = within_root(candidates[0], [folder])
            elif metadata.get("audio"):
                inspection["source"] = "embedded"
                audio_path = path
        if audio_path is None:
            warnings.append(
                "No audio is supplied. Upstream uses a silence placeholder excluded from audio supervision; choose allow-missing audio policy to prepare this item."
            )
            return inspection
        inspection["audio_path"] = str(audio_path)
        try:
            audio_checked = checked if audio_path == path else self.probe(audio_path, timeline=True)
        except (OSError, subprocess.SubprocessError):
            audio_checked = {
                "valid": False,
                "error": "Supplied audio cannot be decoded. Restore or re-encode that source.",
            }
        audio = audio_checked.get("metadata", {}).get("audio")
        if not audio_checked["valid"] or not audio:
            errors.append(audio_checked.get("error", "Supplied audio contains no decodable audio stream."))
            return inspection
        inspection["audio_metadata"] = audio
        inspection["audio_sha256"] = content_hash(audio_path)
        offset = (
            float(audio["start"]) - float(metadata.get("video_start", 0)) if inspection["source"] == "embedded" else 0.0
        )
        inspection["offset_seconds"] = offset
        if abs(offset) > 0.025:
            warnings.append(
                f"Embedded audio is offset by {offset:.3f} seconds from the first video frame; inspect alignment before preparation."
            )
        jumps = audio.get("timestamp_jumps", [])
        wobble = (
            jumps
            and any(jump["seconds"] > 0 for jump in jumps)
            and any(jump["seconds"] < 0 for jump in jumps)
            and max(abs(jump["seconds"]) for jump in jumps) <= 0.05
        )
        missing = max(0.0, offset) + max(0.0, required - (offset + float(audio["duration"])))
        if not wobble:
            for jump in jumps:
                if abs(jump["seconds"]) > 0.05:
                    errors.append(
                        "Audio stream is discontinuous beyond the pinned 50 ms tolerance. Re-encode its timestamps."
                    )
                    break
                if 0 <= float(jump["at"]) + offset <= required:
                    missing += abs(float(jump["seconds"]))
        if missing <= 800 / 32000:
            missing = 0.0
        inspection["missing_seconds"] = missing
        inspection["coverage"] = round(max(0.0, min(1.0, (required - missing) / required)), 6)
        if missing > 0.2:
            errors.append(
                f"Audio is materially short or misaligned: {missing:.3f} seconds missing in this training window exceeds the pinned 200 ms limit. Re-encode aligned audio or exclude the item."
            )
        return inspection
