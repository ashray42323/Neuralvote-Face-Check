"""Limits for the .zip upload, because anyone can open the public demo."""
import io
import zipfile

import pytest

from neuralvote import uploads
from neuralvote.evaluate import list_images
from neuralvote.uploads import MAX_IMAGES, unpack_photos


def make_zip(files: dict, compression=zipfile.ZIP_STORED) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf


def test_only_photos_are_unpacked_and_people_are_kept_apart(tmp_path):
    z = make_zip({"set/anna/1.jpg": b"a", "set/ben/1.jpg": b"b", "set/readme.txt": b"x", "run.py": b"x",
                  "__MACOSX/set/anna/._1.jpg": b"x", "set/anna/.hidden.jpg": b"x"})
    assert unpack_photos(z, tmp_path) == 2
    assert sorted(person for person, _ in list_images(tmp_path)) == ["anna", "ben"]


def test_one_folder_for_everyone_uses_the_file_names(tmp_path):
    unpack_photos(make_zip({"photos/anna_1.jpg": b"a", "photos/ben_1.jpg": b"b"}), tmp_path)
    assert sorted(person for person, _ in list_images(tmp_path)) == ["anna", "ben"]


def test_a_zip_cannot_write_outside_its_folder(tmp_path):
    inside = tmp_path / "in"; inside.mkdir()
    unpack_photos(make_zip({"../../evil_1.jpg": b"x", "/abs/evil_2.jpg": b"x", "..\\evil_3.jpg": b"x"}), inside)
    assert len([p for p in inside.rglob("*.jpg")]) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["in"]


def test_image_count_limit(tmp_path):
    names = [f"a_{i}.jpg" for i in range(MAX_IMAGES + 1)]
    with pytest.raises(ValueError, match="limit is 300"):
        unpack_photos(make_zip({n: b"x" for n in names}), tmp_path)
    assert list(tmp_path.iterdir()) == []                       # refused before anything is written
    assert unpack_photos(make_zip({n: b"x" for n in names[:-1]}), tmp_path) == MAX_IMAGES


def test_size_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "MB", 1024)                    # 50 KB and 200 KB, to keep the test fast
    with pytest.raises(ValueError, match="larger than 50 MB"):
        unpack_photos(make_zip({"a_1.jpg": bytes(51 * 1024)}), tmp_path)
    bomb = make_zip({"a_1.jpg": bytes(201 * 1024)}, zipfile.ZIP_DEFLATED)
    assert len(bomb.getvalue()) < 2000
    with pytest.raises(ValueError, match="after unpacking"):
        unpack_photos(bomb, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bad_files_give_a_clear_message(tmp_path):
    with pytest.raises(ValueError, match="could not be read"):
        unpack_photos(io.BytesIO(b"not a zip"), tmp_path)
    with pytest.raises(ValueError, match="no photos"):
        unpack_photos(make_zip({"notes.txt": b"x"}), tmp_path)
