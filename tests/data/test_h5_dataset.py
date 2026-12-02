# Copyright 2023 solo-learn development team.

# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies
# or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import os
from io import BytesIO

import h5py
import numpy as np
import pytest
from PIL import Image

from solo.data.h5_dataset import H5Dataset, h5_info_cache_path


def _make_image_bytes():
    img = Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8))
    buf = BytesIO()
    img.save(buf, format="png")
    return buf.getvalue()


def _make_h5_file(path, classes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        for class_name, img_names in classes.items():
            group = f.create_group(class_name)
            for img_name in img_names:
                group.create_dataset(img_name, data=_make_image_bytes())


@pytest.fixture
def cache_files():
    """Tracks the metadata cache files created during a test and removes them afterwards."""

    paths = []
    yield paths
    for path in paths:
        if os.path.isfile(path):
            os.remove(path)


def test_same_basename_h5_files_do_not_share_cache(tmp_path, cache_files):
    """Two h5 files with the same basename must not reuse each other's metadata cache."""

    h5_path_a = tmp_path / "a" / "data.h5"
    h5_path_b = tmp_path / "b" / "data.h5"
    _make_h5_file(str(h5_path_a), {"cat": ["img1", "img2"]})
    _make_h5_file(str(h5_path_b), {"dog": ["img1"]})

    cache_files.append(h5_info_cache_path(str(h5_path_a)))
    cache_files.append(h5_info_cache_path(str(h5_path_b)))
    assert h5_info_cache_path(str(h5_path_a)) != h5_info_cache_path(str(h5_path_b))

    ds_a = H5Dataset(dataset="imagenet", h5_path=str(h5_path_a))
    ds_b = H5Dataset(dataset="imagenet", h5_path=str(h5_path_b))

    assert ds_a._data == [("cat", "img1", 0), ("cat", "img2", 0)]
    assert ds_b._data == [("dog", "img1", 0)]

    assert len(ds_a) == 2
    assert len(ds_b) == 1

    _, y_a = ds_a[0]
    _, y_b = ds_b[0]
    assert y_a == 0
    assert y_b == 0

    # the second file must not inherit the classes of the first one
    assert ds_a.classes == ["cat"]
    assert ds_b.classes == ["dog"]


def test_warm_cache_populates_classes_and_matches_fresh_scan(tmp_path, cache_files):
    """A cache-hit instantiation must expose the same classes and data as a fresh scan."""

    h5_path = tmp_path / "data.h5"
    _make_h5_file(str(h5_path), {"cat": ["img1", "img2"], "dog": ["img1"]})
    cache_files.append(h5_info_cache_path(str(h5_path)))

    # first instantiation: fresh scan, writes the cache file
    ds_fresh = H5Dataset(dataset="imagenet", h5_path=str(h5_path))
    assert os.path.isfile(h5_info_cache_path(str(h5_path)))

    assert ds_fresh.classes == ["cat", "dog"]
    assert ds_fresh.class_to_idx == {"cat": 0, "dog": 1}
    assert ds_fresh._data == [
        ("cat", "img1", 0),
        ("cat", "img2", 0),
        ("dog", "img1", 1),
    ]

    # second instantiation: cache hit, must expose the same attributes
    ds_cached = H5Dataset(dataset="imagenet", h5_path=str(h5_path))

    assert ds_cached.classes == ds_fresh.classes
    assert ds_cached.class_to_idx == ds_fresh.class_to_idx
    assert ds_cached._data == ds_fresh._data
    assert len(ds_cached) == len(ds_fresh)

    x, y = ds_cached[2]
    assert isinstance(x, Image.Image)
    assert y == 1


def test_cache_file_format_is_preserved(tmp_path, cache_files):
    """The metadata cache file must still be written as 'class_name/img_name label' lines."""

    h5_path = tmp_path / "data.h5"
    _make_h5_file(str(h5_path), {"cat": ["img1"], "dog": ["img1"]})
    cache_files.append(h5_info_cache_path(str(h5_path)))

    H5Dataset(dataset="imagenet", h5_path=str(h5_path))

    with open(h5_info_cache_path(str(h5_path))) as f:
        lines = f.read().splitlines()

    assert lines == ["cat/img1 0", "dog/img1 1"]
