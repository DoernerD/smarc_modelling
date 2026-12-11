"""Mission files (control/mission.py): loading and path resolution. The
closed-loop behaviour is tested by the sim batches (closed_loop_sim --mission)."""
import os

import pytest

from smarc_modelling.control.mission import MISSION_DIR, load_mission, load_path_csv, resolve_mission


@pytest.mark.parametrize("name", sorted(f[:-5] for f in os.listdir(MISSION_DIR) if f.endswith(".yaml")))
def test_shipped_missions_load(name):
    m = load_mission(name)
    assert m["hold_s"] >= 0 and m["warm_successes"] >= 1
    for seg in m["segments"]:
        assert seg["type"] in ("path", "area_turn")
        if seg["type"] == "path":
            P = load_path_csv(seg["path_file"])
            assert P.shape[1] == 19 and P.shape[0] >= 2


def test_resolve_by_name_and_file():
    f = resolve_mission("dive_turn180_return")
    assert resolve_mission(f) == f


def test_bad_segment_type():
    with pytest.raises(ValueError):
        load_mission({"mission": {"segments": [{"type": "hover"}]}})
