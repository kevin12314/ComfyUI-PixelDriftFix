from .pixel_drift_fix_node import PixelDriftFixNode

NODE_CLASS_MAPPINGS = {
    "PixelDriftFix": PixelDriftFixNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelDriftFix": "Pixel Drift Fix"
}

WEB_DIRECTORY = "./web"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']