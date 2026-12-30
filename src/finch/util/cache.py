import atexit
import shutil
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from types import FunctionType
from uuid import UUID

from .config import config, get_version

finch_uuid = UUID("ef66f312-ff6e-4b8a-bb8c-9a843f3ecdf4")


def file_cache(*, ext: str, domain: str) -> Callable:
    """Caches the result of a function to a file.

    Args:
        ext: The file extension for the cache file.
        domain: The domain name for the cache file.

    Returns:
        A wrapper function that caches the result of the original function.
    """

    def decorator(f: FunctionType) -> FunctionType:
        nonlocal domain
        nonlocal ext
        ext = ext.lstrip(".")
        if config.get("cache_enable"):
            cache_dir = Path(config.get("data_path")) / "cache" / get_version() / domain
        else:
            cache_dir = Path(
                tempfile.mkdtemp(
                    prefix=str(Path(config.get("data_path")) / "tmp" / domain)
                )
            )
            atexit.register(
                lambda: shutil.rmtree(cache_dir) if cache_dir.exists() else None
            )

        cache_dir.mkdir(parents=True, exist_ok=True)

        def inner(*args):
            id = uuid.uuid5(finch_uuid, str((f.__name__, f.__module__, args)))
            filename = cache_dir / f"{f.__name__}_{id}.{ext}"
            if not config.get("cache_enable") or not filename.exists():
                # Other processes may load the file as soon as it exists, so it is
                # moved into place once it is complete.
                with tempfile.TemporaryDirectory(dir=cache_dir) as staging_dir:
                    staged = Path(staging_dir) / filename.name
                    f(str(staged), *args)
                    try:
                        staged.replace(filename)
                    except PermissionError:
                        # Windows can't replace a file which a process has loaded.
                        if not filename.exists():
                            raise
            return filename

        return inner

    return decorator
