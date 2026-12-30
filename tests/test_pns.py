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


@pytest.mark.parametrize("probability_type", ["PNS", "PN", "PS"])
def test_get_pns_bounds_rejects_empty_observational_data(probability_type):
    data_exp, data_obs = _pns_data()

    with pytest.raises(
        ValueError,
        match=rf"data_obs.*non-empty.*{re.escape(repr(probability_type))}",
    ):
        get_pns_bounds(data_exp, data_obs.iloc[0:0], "T", "Y", type=probability_type)


@pytest.mark.parametrize(
    "probability_type, missing_arm",
    [("PNS", 0), ("PNS", 1), ("PN", 0), ("PS", 1)],
)
def test_get_pns_bounds_rejects_empty_experimental_arm(probability_type, missing_arm):
    data_exp, data_obs = _pns_data()
    data_exp = data_exp.loc[data_exp["T"] != missing_arm]

    with pytest.raises(
        ValueError,
        match=(
            rf"experimental treatment arm T={missing_arm}.*"
            rf"{re.escape(repr(probability_type))}"
        ),
    ):
        get_pns_bounds(data_exp, data_obs, "T", "Y", type=probability_type)


@pytest.mark.parametrize(
    "probability_type, retained_arm, expected",
    [("PN", 0, (1 / 3, 2 / 3)), ("PS", 1, (0.6, 0.8))],
)
def test_get_pns_bounds_allows_unused_experimental_arm_to_be_empty(
    probability_type, retained_arm, expected
):
    data_exp, data_obs = _pns_data()
    data_exp = data_exp.loc[data_exp["T"] == retained_arm]

    bounds = get_pns_bounds(data_exp, data_obs, "T", "Y", type=probability_type)

    assert bounds == pytest.approx(expected)


@pytest.mark.parametrize(
    "probability_type, empty_t, empty_y",
    [("PN", 1, 1), ("PS", 0, 0)],
)
def test_get_pns_bounds_rejects_empty_conditioning_cell(
    probability_type, empty_t, empty_y
):
    data_exp, data_obs = _pns_data()
    data_obs = data_obs.loc[~((data_obs["T"] == empty_t) & (data_obs["Y"] == empty_y))]

    with pytest.raises(
        ValueError,
        match=(
            rf"observational cell T={empty_t}, Y={empty_y}.*"
            rf"{re.escape(repr(probability_type))}"
        ),
    ):
        get_pns_bounds(data_exp, data_obs, "T", "Y", type=probability_type)


@pytest.mark.parametrize(
    "empty_t, empty_y, expected",
    [(1, 1, (39 / 70, 24 / 35)), (0, 0, (0.5, 0.6))],
)
def test_get_pns_bounds_allows_empty_pn_or_ps_cell_for_pns(empty_t, empty_y, expected):
    data_exp, data_obs = _pns_data()
    data_obs = data_obs.loc[~((data_obs["T"] == empty_t) & (data_obs["Y"] == empty_y))]

    # Removing (T=1,Y=1) leaves cells (0,1/7,1/7,5/7), so the bounds are
    # [max(0,.4,-11/70,39/70), min(.7,.7,5/7,24/35)]=(39/70,24/35).
    # Removing (T=0,Y=0) leaves cells (.6,.2,.2,0), so the bounds are
    # [max(0,.4,.5,-.1), min(.7,.7,.6,.8)]=(.5,.6).
    bounds = get_pns_bounds(data_exp, data_obs, "T", "Y", type="PNS")

    assert bounds == pytest.approx(expected)


@pytest.mark.parametrize("kind, arm", [("PNS", 1), ("PN", 0), ("PS", 1)])
def test_pns_missing_experimental_outcomes(kind, arm):
    exp, obs = _pns_data()
    exp.loc[exp["T"] == arm, "Y"] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        get_pns_bounds(exp, obs, "T", "Y", type=kind)


@pytest.mark.parametrize("column", ["T", "Y"])
def test_pns_missing_observations(column):
    exp, obs = _pns_data()
    obs.loc[0, column] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        get_pns_bounds(exp, obs, "T", "Y")


@pytest.mark.parametrize("source", ["experimental", "observational"])
@pytest.mark.parametrize("column", ["T", "Y"])
def test_pns_rejects_nonbinary_values(source, column):
    exp, obs = _pns_data()
    data = exp if source == "experimental" else obs
    data.loc[0, column] = 2
    with pytest.raises(ValueError, match=source):
        get_pns_bounds(exp, obs, "T", "Y")


@pytest.mark.parametrize(
    "kind, unused_arm, expected", [("PN", 1, (1 / 3, 2 / 3)), ("PS", 0, (0.6, 0.8))]
)
def test_nonbinary_outcomes_in_unused_experimental_arm(kind, unused_arm, expected):
    exp, obs = _pns_data()
    exp.loc[exp["T"] == unused_arm, "Y"] = 2
    assert get_pns_bounds(exp, obs, "T", "Y", type=kind) == pytest.approx(expected)


def test_pns_accepts_boolean_indicators():
    exp, obs = _pns_data()
    bounds = get_pns_bounds(exp.astype(bool), obs.astype(bool), "T", "Y")
    assert bounds == pytest.approx((0.4, 0.6))
