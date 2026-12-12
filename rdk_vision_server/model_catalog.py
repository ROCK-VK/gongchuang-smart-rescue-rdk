"""Explicit X5 model profiles; class IDs belong to each model, never its filename."""
from pathlib import Path

V7_CLASSES = ('BLACK', 'BLUE', 'GREEN', 'ORANGE', 'SAFE_BLUE', 'SAFE_RED', 'Center', 'MIDDLE', 'Departure')
MODEL_ROOT = Path('/userdata/rdk_vision_console/models')
DEFAULT_MODEL_ID = 'v7-notrand'
PROFILES = (
    dict(id='v7-notrand', label='V7 notrand · 当前比赛模型', file='V7_20261119/v7notrand_yolo11n_x5_bayese_640x640_nv12.bin', classes=V7_CLASSES, block_flow_supported=True),
    dict(id='v7-rand', label='V7 rand · 备用比赛模型', file='V7_20261119/v7rand_yolo11n_x5_bayese_640x640_nv12.bin', classes=V7_CLASSES, block_flow_supported=True),
)

def model_profile(model_id):
    for profile in PROFILES:
        if profile['id'] == model_id:
            return dict(profile, path=str(MODEL_ROOT / profile['file']))
    raise ValueError('未知模型，请刷新RDK模型列表')

def validate_class_names(value):
    if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x for x in value) or len(set(value)) != len(value):
        raise ValueError('class names must be a nonempty list of unique names')
    return tuple(value)
