"""Which vertebra embedding the inference dataset hands the model.

The model learned one embedding per entry of its training ``include_vert_list``. At
inference the dataset's vert list is the subset present in the scan, plus C6/C7, so the
index has to come from the training list, not from that subset.
"""

from __future__ import annotations

import pandas as pd
import pytest

from verpex.cli.infer import SpineInferenceDataset

TRAINED = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 28, 20, 21, 22, 23, 24]


def _index(scan_verts, **kwargs) -> dict:
    ds = SpineInferenceDataset(pd.DataFrame(), (1, 1, 1), "surface_msk", scan_verts, **kwargs)
    return ds.vert_idx_to_list_idx


def test_the_index_is_the_position_in_the_training_list():
    """A scan from C6 down to L3: T1 is the first trained level, whatever comes before it."""
    index = _index([6, 7, 8, 9, 22], vert_embedding_list=TRAINED)

    assert index[8] == 0
    assert index[9] == 1
    assert index[22] == TRAINED.index(22)


def test_untrained_levels_borrow_the_first_trained_embedding():
    index = _index([6, 7, 8], vert_embedding_list=TRAINED)

    assert index[6] == 0
    assert index[7] == 0


def test_an_alias_points_a_level_at_a_trained_neighbour():
    """L6 (25) takes L5's (24) embedding; T13 (28) takes T12's (19)."""
    trained = [*TRAINED, 25]
    index = _index([19, 28, 24, 25], vert_embedding_list=trained, vert_embedding_alias={25: 24, 28: 19})

    assert index[25] == trained.index(24)
    assert index[28] == trained.index(19)


def test_an_alias_to_an_untrained_level_is_refused():
    with pytest.raises(ValueError, match="not in the training vert list"):
        _index([6, 8], vert_embedding_list=TRAINED, vert_embedding_alias={6: 7})


def test_without_a_training_list_the_scan_list_is_used():
    """The behaviour before vert_embedding_list existed."""
    assert _index([8, 9, 10]) == {8: 0, 9: 1, 10: 2}
