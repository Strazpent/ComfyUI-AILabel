"""Stand-in for ComfyUI's folder_paths module, used only by the tests."""
import os
import tempfile

OUT = tempfile.mkdtemp(prefix="ailabel-out-")


def get_output_directory():
    return OUT


def get_save_image_path(filename_prefix, output_dir, image_width=0, image_height=0):
    subfolder = os.path.dirname(os.path.normpath(filename_prefix))
    filename = os.path.basename(os.path.normpath(filename_prefix))
    full = os.path.join(output_dir, subfolder)
    os.makedirs(full, exist_ok=True)
    counter = len([f for f in os.listdir(full) if f.startswith(filename + "_")]) + 1
    return full, filename, counter, subfolder, filename_prefix
