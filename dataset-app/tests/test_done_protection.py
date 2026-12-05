"""Verify that images marked ``done`` are never overwritten by automated tools.

The guard lives in :func:`app.core.labels.write_working_state_if_not_done`,
which the scene analysis / propagation / re-match write-back loops use instead of
:func:`write_working_state`. A ``done`` image's labels must be treated as final.
"""

from __future__ import annotations

import json

from app.core.labels import Detection, read_working_state, write_working_state, write_working_state_if_not_done


def _dets() -> list[Detection]:
    return [Detection(cx=10.0, cy=20.0, r=30.0, denom=100, group="bimetallic", id=0, source="reference")]


def test_writes_when_no_label_file(tmp_path) -> None:
    path = tmp_path / "img.json"
    assert write_working_state_if_not_done(path, _dets()) is True
    dets, done = read_working_state(path)
    assert done is False
    assert len(dets) == 1


def test_writes_when_not_done_preserving_flag(tmp_path) -> None:
    path = tmp_path / "img.json"
    write_working_state(path, _dets(), done=False)
    assert write_working_state_if_not_done(path, _dets()) is True
    _, done = read_working_state(path)
    assert done is False


def test_skips_when_done(tmp_path) -> None:
    path = tmp_path / "img.json"
    write_working_state(path, _dets(), done=True)
    original = path.read_text()

    # A tool tries to overwrite the done image with different geometry.
    changed = [Detection(cx=999.0, cy=999.0, r=1.0, denom=1, group="copper", id=5, source="projected")]
    assert write_working_state_if_not_done(path, changed) is False

    # The on-disk labels are byte-for-byte unchanged.
    assert path.read_text() == original
    dets, done = read_working_state(path)
    assert done is True
    assert dets[0].cx == 10.0 and dets[0].denom == 100


def test_propagate_loop_leaves_done_image_unchanged(tmp_path) -> None:
    """Simulate the propagate endpoint's write-back loop."""
    from app.core.correspondence import propagate_denoms

    done_stem, work_stem = "done_img", "work_img"
    done_path = tmp_path / f"{done_stem}.json"
    work_path = tmp_path / f"{work_stem}.json"
    write_working_state(done_path, _dets(), done=True)
    write_working_state(work_path, _dets(), done=False)
    done_before = done_path.read_text()

    labels_by_stem = {
        done_stem: _dets(),
        work_stem: _dets(),
    }
    updated = propagate_denoms(labels_by_stem, {0: 50})  # reference denom 50c

    skipped_done = 0
    for stem, dets in updated.items():
        path = tmp_path / f"{stem}.json"
        if not write_working_state_if_not_done(path, dets):
            skipped_done += 1

    assert skipped_done == 1
    assert done_path.read_text() == done_before  # done image untouched
    _, work_done = read_working_state(work_path)
    assert work_done is False
    work_dets, _ = read_working_state(work_path)
    assert work_dets[0].denom == 50  # not-done image was updated
