from pathlib import Path

from workers.run_vggt_envelope import select_evenly


def test_select_evenly_includes_video_endpoints() -> None:
    paths = [Path(f"f_{index:03d}.png") for index in range(20)]
    selected = select_evenly(paths, 6)
    assert len(selected) == 6
    assert selected[0] == paths[0]
    assert selected[-1] == paths[-1]
