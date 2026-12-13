"""AI image labeling nodes for ComfyUI (prototype). See README.md."""
# ComfyUI imports this folder as a package. Test runners may import this file
# on its own, where the relative import below can't work, so skip it then.
if __package__:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
