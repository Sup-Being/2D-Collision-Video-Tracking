"""仅在保存时计算运动学。录制期间不评估修正场、不回填速度。"""

from .timing import CenteredMotion, Measurement


def calculate_motion(records, fps, span, *, grid=None, mode="four"):
    """从同一份匹配结果独立生成一套数据。每次导出都使用新窗口和新行。"""
    if mode not in ("four", "grid", "pitch") or (grid is None) != (mode == "four"):
        raise ValueError("导出坐标系与孔阵校正参数不一致")
    motions = {}
    result = []
    for frame in records:
        rows = []
        for sample in frame:
            number = sample.object_id
            if number not in motions:
                motions[number] = CenteredMotion(span, fps)
            world = sample.world
            if world is None:
                row = Measurement(sample.timing, number, span, sample.status, reason=sample.status)
            else:
                region = ""
                if grid is not None:
                    # 分别投影三个标记，再求中心和姿态；不能对中心或速度直接加偏移。
                    world, region = grid.project(world)
                row = Measurement.observed(
                    sample.timing, number, span, world, sample.trust, sample.status
                )
                row.grid_region = region
                row.drawing = sample.drawing
            row.geometry_mode = mode
            # 缺测行也必须传入，以截断该盘的差分窗口而不影响其余盘。
            motions[number].add(row)
            rows.append(row)
        result.append(tuple(rows))
    return result
