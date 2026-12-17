"""This module will test the functionality of nglpy.utils"""

import pytest

from nglpy import utils

MESSAGE = "Warning: the current version of nglpy does not accept"


def test_consume_extra_args_with_exception():
    """Tests the consume_extra_args function raises an exception."""
    with pytest.raises(NotImplementedError) as excinfo:
        utils.consume_extra_args(fail_on_missing=True, extra="word")

    assert MESSAGE in str(excinfo.value)


def test_consume_extra_args():
    """Tests the consume_extra_args function raises a warning."""
    with pytest.warns(UserWarning) as record:
        utils.consume_extra_args(fail_on_missing=False, extra="word")

    assert len(record) == 1
    assert issubclass(record[0].category, UserWarning)
    assert MESSAGE in str(record[0].message)
