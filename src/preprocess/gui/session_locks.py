"""Process-wide exclusion for LFP and CellExplorer on this computer."""
from hashlib import sha256
import os
from pathlib import Path

from PySide6.QtCore import QLockFile, QStandardPaths


class SessionLocks:
    def __init__(self, *folders: Path) -> None:
        local = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
        if not local:
            raise RuntimeError("No user-local data directory is available for session locks.")
        directory = Path(local) / "PreprocessPipeline" / "session-locks"
        directory.mkdir(parents=True, exist_ok=True)
        keys = {}
        for folder in folders:
            resolved = folder.resolve(strict=True)
            stat = resolved.stat()
            # Use filesystem identity so drive mappings and alternate spellings agree.
            key = f"{stat.st_dev}:{stat.st_ino}" if stat.st_ino else os.path.normcase(str(resolved))
            keys[key] = resolved
        self._locks = []
        try:
            for key, folder in sorted(keys.items()):
                lock = QLockFile(str(directory / (sha256(key.encode("utf-8")).hexdigest() + ".lock")))
                lock.setStaleLockTime(0)
                if not lock.tryLock(0):
                    if lock.error() == QLockFile.LockError.LockFailedError:
                        raise RuntimeError(f"Another LFP or CellExplorer job owns this session: {folder}")
                    raise OSError(f"Cannot lock this session in the user-local data directory: {folder}")
                self._locks.append(lock)
        except Exception:
            self.release()
            raise

    def release(self) -> None:
        while self._locks:
            self._locks.pop().unlock()
