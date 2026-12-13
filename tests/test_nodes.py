"""Loads the node folder the way ComfyUI does and runs each node."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)  # the folder_paths stand-in
import folder_paths  # noqa: E402

spec = importlib.util.spec_from_file_location("ailabel_nodes", os.path.join(ROOT, "__init__.py"),
                                              submodule_search_locations=[ROOT])
pkg = importlib.util.module_from_spec(spec)
sys.modules["ailabel_nodes"] = pkg
spec.loader.exec_module(pkg)
M = pkg.NODE_CLASS_MAPPINGS


def picture(h, w, seed=0):
    """A busy-ish stand-in picture: smooth colour blobs plus fine texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    img = np.stack([0.5 + 0.4 * np.sin(6 * x + c) * np.cos(5 * y - c) for c in (0, 1, 2)], -1)
    img += rng.normal(0, 0.03, img.shape)
    return torch.from_numpy(np.clip(img, 0, 1).astype(np.float32))


def test_node_shapes():
    for cls in M.values():
        assert "required" in cls.INPUT_TYPES()
        assert hasattr(cls, cls.FUNCTION)
        assert set(pkg.NODE_DISPLAY_NAME_MAPPINGS) == set(M)


@pytest.mark.parametrize("h,w", [(512, 512), (1024, 1024), (1216, 832)])
def test_mark_check_and_crop(h, w):
    imgs = torch.stack([picture(h, w, 1), picture(h, w, 2)])
    marked, ids = M["AILabelMark"]().mark(imgs, True, "AI-generated", "bottom-right", 0.8, 2.5)
    assert marked.shape == imgs.shape
    ids = ids.split(",")
    report, found = M["AILabelCheck"]().check(marked)["result"]
    assert found and all(i in report for i in ids)
    # ComfyUI's own Save Image truncates to 8 bits; the label must survive that
    saved = torch.from_numpy(np.clip(255.0 * marked.numpy(), 0, 255).astype(np.uint8).astype(np.float32) / 255)
    crop = saved[:, int(h * 0.15):int(h * 0.85), int(w * 0.1):int(w * 0.8), :]
    report, found = M["AILabelCheck"]().check(crop)["result"]
    assert found and all(i in report for i in ids)


def test_unmarked_reads_clean():
    report, found = M["AILabelCheck"]().check(picture(768, 768, 3).unsqueeze(0))["result"]
    assert not found


@pytest.mark.parametrize("fmt", ["png", "jpeg", "webp"])
def test_save_without_certificate(fmt):
    marked, ids = M["AILabelMark"]().mark(picture(512, 512).unsqueeze(0), False, "", "bottom-right", 0.8, 2.5)
    out = M["AILabelSave"]().save(marked, "ailabel/test", fmt, "Test model", "", content_ids=ids)
    item = out["ui"]["images"][0]
    assert os.path.exists(os.path.join(folder_paths.OUT, item["subfolder"], item["filename"]))
