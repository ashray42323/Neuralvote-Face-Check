"""Unpacks a visitor's .zip of photos with strict limits, because the demo is open to anyone."""
from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

from .evaluate import IMG_EXT

MB = 1024 * 1024
MAX_ZIP_MB = 50             # keep equal to server.maxUploadSize in .streamlit/config.toml
MAX_IMAGES = 300
MAX_UNPACKED_MB = 200       # a small .zip can unpack to a huge size


def unpack_photos(upload, folder: str | Path) -> int:
    """Write only the photos from the .zip into folder. Returns how many. Raises ValueError with a clear message.

    Keeps the last sub-folder name, because the evaluation uses it as the person's name.
    """
    upload.seek(0, 2)
    if upload.tell() > MAX_ZIP_MB * MB:
        raise ValueError(f"The .zip is larger than {MAX_ZIP_MB} MB.")
    upload.seek(0)
    try:
        with zipfile.ZipFile(upload) as z:
            photos = []
            for info in z.infolist():
                path = PurePosixPath(info.filename.replace("\\", "/"))
                hidden = path.name.startswith(".") or "__MACOSX" in path.parts
                if not info.is_dir() and not hidden and path.suffix.lower() in IMG_EXT:
                    photos.append((info, path))
            if not photos:
                raise ValueError("The .zip contains no photos.")
            if len(photos) > MAX_IMAGES:
                raise ValueError(f"The .zip has {len(photos)} photos. The limit is {MAX_IMAGES}.")
            if sum(info.file_size for info, _ in photos) > MAX_UNPACKED_MB * MB:
                raise ValueError(f"The photos are larger than {MAX_UNPACKED_MB} MB after unpacking.")
            flat = len({path.parent for _, path in photos}) == 1     # one folder for everyone: names are in the files
            for i, (info, path) in enumerate(photos):
                person = path.parent.name
                target = Path(folder)
                if person and person != ".." and not flat:
                    target = target / person
                    target.mkdir(exist_ok=True)
                    target = target / f"{i:03d}_{path.name}"     # two folders may share a name
                else:
                    target = target / path.name
                target.write_bytes(z.read(info))                 # read() stops at the size declared above
            return len(photos)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError) as e:    # damaged, encrypted, odd names
        raise ValueError("That .zip could not be read. It may be damaged or password protected.") from e
