"""ComfyUI nodes for the ailabel kit: mark AI pictures, save them with signed
Content Credentials, and check pictures for the hidden marks.

Prototype only: not legal advice, and using it does not by itself make an app
compliant with the EU AI Act or any other law.
"""
from __future__ import annotations

import io
import json
import os

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .ailabel import core, credentials, fingerprint, tilemark, visible, watermark

CATEGORY = "AI label"
SUPPORT = " Free and open source. Support it at ko-fi.com/strazpent"
CORNERS = list(visible.CORNERS)


def _to_rgb(t: torch.Tensor) -> np.ndarray:
    """One ComfyUI image (H, W, C floats 0..1) to an RGB uint8 array."""
    a = t.detach().cpu().float().numpy()
    if a.shape[-1] == 4:
        a = a[..., :3]
    elif a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    return np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)


def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb.astype(np.float32) / 255.0)


def _key(key: str) -> str:
    return key.strip() or os.environ.get("AILABEL_KEY") or watermark.DEFAULT_KEY


def _output_dir() -> str:
    import folder_paths  # provided by ComfyUI
    return folder_paths.get_output_directory()


class AILabelMark:
    """Adds the two hidden marks (and an optional visible badge) to each picture."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "add_badge": ("BOOLEAN", {"default": False, "tooltip": "Draw a small visible label on the picture."}),
                "badge_text": ("STRING", {"default": "AI-generated"}),
                "badge_corner": (CORNERS, {"default": "bottom-right"}),
                "mark_strength": ("FLOAT", {"default": watermark.DEFAULT_STRENGTH, "min": 0.3, "max": 2.0, "step": 0.1,
                                            "tooltip": "Whole-picture hidden mark. Higher is tougher but less invisible."}),
                "crop_mark_strength": ("FLOAT", {"default": tilemark.DEFAULT_AMP, "min": 0.0, "max": 5.0, "step": 0.1,
                                                 "tooltip": "Repeating mark that survives crops. 0 turns it off."}),
            },
            "optional": {
                "key": ("STRING", {"default": "", "tooltip": "Secret key for the hidden marks. Empty uses AILABEL_KEY or the demo key."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "content_ids")
    FUNCTION = "mark"
    CATEGORY = CATEGORY
    DESCRIPTION = "Hides an AI label code in each picture, so it can be checked later even after re-saving, resizing or cropping." + SUPPORT

    def mark(self, images, add_badge, badge_text, badge_corner, mark_strength, crop_mark_strength, key=""):
        key = _key(key)
        out, ids = [], []
        for t in images:
            rgb = _to_rgb(t)
            if add_badge and badge_text.strip():
                rgb = visible.add_badge(rgb, badge_text.strip(), badge_corner)
            cid = watermark.new_content_id()
            if crop_mark_strength > 0:
                rgb = tilemark.embed(rgb, cid, crop_mark_strength, key)
            rgb = watermark.embed(rgb, cid, mark_strength, key)
            out.append(_to_tensor(rgb))
            ids.append(f"{cid:08x}")
        return (torch.stack(out).to(images.device), ",".join(ids))


class AILabelSave:
    """Saves pictures to the output folder, signed with Content Credentials when a certificate is given."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ailabel/ComfyUI"}),
                "file_format": (["png", "jpeg", "webp"], {"default": "png"}),
                "model_name": ("STRING", {"default": "Unknown AI model", "tooltip": "Written into the Content Credentials."}),
                "app_name": ("STRING", {"default": ""}),
            },
            "optional": {
                "content_ids": ("STRING", {"forceInput": True, "tooltip": "Connect from AI Label: Mark Image."}),
                "certificate_chain": ("STRING", {"default": "", "tooltip": "Path to the signing certificate chain (PEM). Empty: no Content Credentials."}),
                "private_key": ("STRING", {"default": "", "tooltip": "Path to the signing key (PEM)."}),
                "log_file": ("STRING", {"default": "", "tooltip": "Optional fingerprint log (JSON Lines), e.g. ailabel/label-log.jsonl"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = "Saves pictures with a signed record saying they were made by AI (C2PA Content Credentials)." + SUPPORT

    def save(self, images, filename_prefix, file_format, model_name, app_name, content_ids=None,
             certificate_chain="", private_key="", log_file="", prompt=None, extra_pnginfo=None):
        import folder_paths
        out_dir = folder_paths.get_output_directory()
        h, w = images[0].shape[0], images[0].shape[1]
        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, w, h)
        ids = [s.strip() for s in (content_ids or "").split(",") if s.strip()]
        signer = None
        if certificate_chain.strip() and private_key.strip():
            signer = credentials.make_signer(certificate_chain.strip(), private_key.strip())
        log = fingerprint.Log(log_file if os.path.isabs(log_file) else os.path.join(out_dir, log_file)) if log_file.strip() else None
        ext, mime = {"png": (".png", "image/png"), "jpeg": (".jpg", "image/jpeg"), "webp": (".webp", "image/webp")}[file_format]
        results = []
        for i, t in enumerate(images):
            rgb = _to_rgb(t)
            img = Image.fromarray(rgb)
            buf = io.BytesIO()
            if file_format == "png":
                meta = PngInfo()  # keep the workflow, as ComfyUI's own Save Image does
                if prompt is not None:
                    meta.add_text("prompt", json.dumps(prompt))
                for k, v in (extra_pnginfo or {}).items():
                    meta.add_text(k, json.dumps(v))
                img.save(buf, "PNG", pnginfo=meta, compress_level=4)
            elif file_format == "jpeg":
                img.save(buf, "JPEG", quality=92)
            else:
                img.save(buf, "WEBP", quality=92)
            data = buf.getvalue()
            cid = ids[i] if i < len(ids) else None
            name = f"{filename}_{counter:05}_{ext}"
            if signer is not None:
                data = credentials.sign(data, mime, signer, title=name, model=model_name.strip() or "Unknown AI model",
                                        app=app_name.strip() or None, watermark_id=cid,
                                        watermark_alg=core.WM_ALG if cid else None, visible_label=False)
            with open(os.path.join(full_folder, name), "wb") as f:
                f.write(data)
            if log is not None and cid:
                log.add(int(cid, 16), rgb, data, model=model_name, app=app_name or None, title=name)
            results.append({"filename": name, "subfolder": subfolder, "type": "output"})
            counter += 1
        return {"ui": {"images": results}}


class AILabelCheck:
    """Looks for the hidden marks in a picture and reports what it finds."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {"key": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("report", "label_found")
    FUNCTION = "check"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = "Checks a picture for the hidden AI label. Content Credentials are lost when ComfyUI loads a picture, so only the hidden marks are read here." + SUPPORT

    def check(self, image, key=""):
        key = _key(key)
        lines, any_found = [], False
        for i, t in enumerate(image):
            rgb = _to_rgb(t)
            wm = watermark.read(rgb, key)
            tm = tilemark.read(rgb, key)
            cid = wm.content_id if wm.content_id is not None else tm.content_id
            found = wm.found or tm.found
            any_found = any_found or found
            if found:
                how = " and ".join(n for n, r in (("whole-picture mark", wm), ("repeating mark", tm)) if r.found)
                lines.append(f"Picture {i + 1}: AI label found ({how})" + (f", content ID {cid:08x}" if cid is not None else ", ID damaged"))
            else:
                lines.append(f"Picture {i + 1}: no AI label found")
        report = "\n".join(lines)
        print("[AI label] " + report.replace("\n", " | "))
        return {"ui": {"text": [report]}, "result": (report, any_found)}


NODE_CLASS_MAPPINGS = {
    "AILabelMark": AILabelMark,
    "AILabelSave": AILabelSave,
    "AILabelCheck": AILabelCheck,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AILabelMark": "AI Label: Mark Image",
    "AILabelSave": "AI Label: Save with Credentials",
    "AILabelCheck": "AI Label: Check Image",
}
