import re

import pandas as pd
import pytest

from causalml.optimize.pns import get_pns_bounds


def _pns_data():
    data_exp = pd.DataFrame(
        {
            "T": [1] * 10 + [0] * 10,
            "Y": [1] * 7 + [0] * 3 + [1] * 3 + [0] * 7,
        }
    )
    data_obs = pd.DataFrame(
        {
            "T": [1] * 4 + [0] * 6,
            "Y": [1] * 3 + [0] + [1] + [0] * 5,
        }
    )
    return data_exp, data_obs


@pytest.mark.parametrize(
    "probability_type, expected",
    [
        ("PNS", (0.4, 0.6)),
        ("PN", (1 / 3, 2 / 3)),
        ("PS", (0.6, 0.8)),
    ],
)
def test_get_pns_bounds(probability_type, expected):
    data_exp, data_obs = _pns_data()

    # With P(y_x)=.7, P(y_x')=.3 and observational cells .3, .1, .1, .5:
    # PNS=[max(0,.4,.1,.3), min(.7,.7,.8,.6)]=(.4,.6),
    # PN=[max(0,.1/.3), min(1,.2/.3)]=(1/3,2/3),
    # PS=[max(0,.3/.5), min(1,.4/.5)]=(.6,.8).
    bounds = get_pns_bounds(data_exp, data_obs, "T", "Y", type=probability_type)

    assert bounds == pytest.approx(expected)


@pytest.mark.parametrize("invalid_type", ["pns", "XYZ", ""])
def test_get_pns_bounds_rejects_unsupported_type(invalid_type):
    data_exp, data_obs = _pns_data()

    with pytest.raises(
        ValueError, match=rf"PNS.*PN.*PS.*{re.escape(repr(invalid_type))}"
    ):
        get_pns_bounds(data_exp, data_obs, "T", "Y", type=invalid_type)
