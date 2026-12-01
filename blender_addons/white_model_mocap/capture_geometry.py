"""Frame geometry for pose inference. Encoding and output use the original stream."""
from fractions import Fraction


def detector_size(info):
    if not info["cfr_detected"]:
        raise ValueError("动捕需要可确认的恒定帧率和连续的源帧编号")
    if info["rotation"] % 360:
        raise ValueError("请先校正源视频的显示旋转，再标记人物范围")
    video = info["video"]
    width, height = video["width"], video["height"]
    ratio = video.get("sample_aspect_ratio", "1:1")
    if ratio == "N/A":
        return width, height
    try:
        sar = Fraction(ratio.replace(":", "/"))
    except (AttributeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"无法读取源像素宽高比 {ratio!r}") from error
    if sar <= 0:
        raise ValueError(f"源像素宽高比必须为正数，实测 {ratio!r}")
    # Shrink one axis to the intended display aspect without upscaling or cropping.
    result = (round(width * sar), height) if sar < 1 else (width, round(height / sar))
    if min(result) < 1:
        raise ValueError("按源像素宽高比还原后，分析画面的一边小于一个像素")
    return result
