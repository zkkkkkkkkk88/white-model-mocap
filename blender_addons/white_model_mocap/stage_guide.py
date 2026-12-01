"""Read the shot's explicit support plane and front/back observation."""

import hashlib
import json
from pathlib import Path


def load_stage_guide(path, source, first, last):
    if path is None:
        return None
    guide = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_stage_guide(guide, first, last)
    if "source_sha256" in guide:
        with Path(source).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != guide["source_sha256"]:
                raise ValueError("地面与纵深校准文件引用了不同的源视频")
    return guide


def validate_stage_guide(guide, first, last):
    if not isinstance(guide, dict) or type(guide.get("schema_version")) is not int or guide["schema_version"] != 1:
        raise ValueError("支撑与纵深文件需要 schema_version 1")
    span = guide.get("source_range")
    if (not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span)
            or span != [first, last]):
        raise ValueError("支撑与纵深文件的 source_range 必须与所选镜头完全一致")
    if guide.get("ground") is None and guide.get("depth") is None:
        raise ValueError("请提供地面支撑 ground 或纵深顺序 depth")
    for key in ("ground", "depth"):
        if key in guide and not isinstance(guide[key], dict):
            raise ValueError(f"{key} 需要一个配置对象")
