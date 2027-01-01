from functools import partial
import logging
from operator import add
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from causalml.features import OneHotEncoder, LabelEncoder, load_data


@pytest.fixture
def generate_categorical_data():
    generated = False

    def _generate_data():
        if not generated:
            df = pd.DataFrame(
                {
                    "cat1": ["a", "a", "b", "a", "c", "b", "d"],
                    "cat2": ["aa", "aa", "aa", "bb", "bb", "bb", "cc"],
                    "num1": [1, 2, 1, 2, 1, 1, 1],
                }
            )

        return df

    yield _generate_data


def test_load_data(generate_categorical_data):
    df = generate_categorical_data()

    features = load_data(df, df.columns)

    assert df.shape[0] == features.shape[0]


def test_load_data_all_numeric_features():
    # OneHotEncoder asserts when nothing is categorical, so load_data used to
    # raise instead of returning the numeric columns unchanged.
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4, 5, 6]})

    features = load_data(df, df.columns)

    assert isinstance(features, np.ndarray) and not isinstance(features, np.matrix)
    assert features.shape == (3, 2)
    np.testing.assert_array_equal(features, df.values)


def test_load_data_converts_boolean_columns():
    # Writing integers into a bool column through .loc raises on pandas 3.
    df = pd.DataFrame(
        {"num": [1.5, 2.0, 3.0], "flag": [True, False, True], "cat": ["x", "y", "x"]}
    )

    features = load_data(df, ["num", "flag", "cat"])

    np.testing.assert_array_equal(features[:, :2], [[1.5, 1], [2.0, 0], [3.0, 1]])
    assert df["flag"].dtype == bool


def test_load_data_categorical_column_that_encodes_to_nothing():
    # A single-valued categorical column maps entirely to label 0, which
    # _transform_col drops, so the encoder produces nothing and used to assert.
    df = pd.DataFrame({"const_cat": ["x"] * 7, "num1": [1, 2, 1, 2, 1, 1, 1]})

    features = load_data(df, ["const_cat", "num1"])

    assert isinstance(features, np.ndarray) and not isinstance(features, np.matrix)
    assert features.shape == (7, 1)
    np.testing.assert_array_equal(features, df[["num1"]].values)


def test_load_data_when_transform_returns_none(monkeypatch):
    # Under python -O the assertion inside OneHotEncoder.transform is stripped
    # and it returns None rather than raising, so load_data has to handle the
    # value as well as the exception.
    monkeypatch.setattr(OneHotEncoder, "fit_transform", lambda self, X, y=None: None)
    df = pd.DataFrame({"const_cat": ["x"] * 7, "num1": [1, 2, 1, 2, 1, 1, 1]})

    features = load_data(df, ["const_cat", "num1"])

    assert isinstance(features, np.ndarray) and not isinstance(features, np.matrix)
    assert features.shape == (7, 1)
    np.testing.assert_array_equal(features, df[["num1"]].values)


def test_load_data_returns_ndarray_with_categorical_features(generate_categorical_data):
    df = generate_categorical_data()

    features = load_data(df, df.columns)

    assert isinstance(features, np.ndarray) and not isinstance(features, np.matrix)


def _add_ten(x):
    return x + 10


@pytest.mark.parametrize(
    "transformation, name", [(_add_ten, "_add_ten"), (partial(add, 10), "partial")]
)
def test_load_data_logs_transformation_name(caplog, transformation, name):
    # functools.partial objects and other callable instances have no __name__.
    df = pd.DataFrame({"x": [1, 2]})

    with caplog.at_level(logging.INFO, logger="causalml"):
        features = load_data(df, ["x"], {"x": transformation})

    np.testing.assert_array_equal(features, [[11], [12]])
    assert "Applying {} to x".format(name) in caplog.messages
    assert df["x"].tolist() == [1, 2]


def test_LabelEncoder(generate_categorical_data):
    df = generate_categorical_data()
    cat_cols = [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])]
    n_category = 0
    for col in cat_cols:
        n_category += df[col].nunique()

    lbe = LabelEncoder(min_obs=2)
    X_cat = lbe.fit_transform(df[cat_cols])
    n_label = 0
    for col in cat_cols:
        n_label += X_cat[col].nunique()

    assert df.shape[0] == X_cat.shape[0] and n_label < n_category


def test_OneHotEncoder(generate_categorical_data):
    df = generate_categorical_data()
    cat_cols = [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])]
    n_category = 0
    for col in cat_cols:
        n_category += df[col].nunique()

    ohe = OneHotEncoder(min_obs=2)
    X_cat = ohe.fit_transform(df[cat_cols]).todense()

    assert df.shape[0] == X_cat.shape[0] and X_cat.shape[1] < n_category


@pytest.mark.parametrize("encoder_class", [LabelEncoder, OneHotEncoder])
@pytest.mark.parametrize(
    "dtype, values",
    [
        ("category", ["a", "a", "b", None, "a", "b", None]),
        ("boolean", [True, True, False, None, True, False, None]),
        ("Int8", [-1, -1, 2, None, -1, 2, None]),
        ("UInt8", [0, 0, 255, None, 0, 255, None]),
    ],
)
def test_encoders_with_missing_values(encoder_class, dtype, values):
    df_obj = pd.DataFrame({"cat": pd.Series(values, dtype=object)})
    df_cat = pd.DataFrame({"cat": pd.Series(values, dtype=dtype)})
    original = df_cat.copy()

    expected = encoder_class(min_obs=2).fit_transform(df_obj)
    result = encoder_class(min_obs=2).fit_transform(df_cat)

    if encoder_class is OneHotEncoder:
        expected, result = expected.toarray(), result.toarray()
    else:
        expected, result = expected.values, result.values
    np.testing.assert_array_equal(result, expected)

    # transform after fit takes the same path
    encoder = encoder_class(min_obs=2).fit(df_cat)
    out = encoder.transform(df_cat)
    out = out.toarray() if encoder_class is OneHotEncoder else out.values
    np.testing.assert_array_equal(out, expected)
    pd.testing.assert_frame_equal(df_cat, original)


def _string_column(values, dtype):
    if dtype == "arrow":
        dtype = pd.ArrowDtype(pytest.importorskip("pyarrow").string())
    return pd.Series(values, dtype=dtype)


# pandas 2.0 to 2.2 raise when a "string" column is filled with an integer, and
# pandas 3.1 warns that it will raise again, so the warning counts as a failure.
@pytest.mark.filterwarnings("error:.*fill value")
@pytest.mark.parametrize("dtype", ["string", "arrow"])
@pytest.mark.parametrize("encoder_class", [LabelEncoder, OneHotEncoder])
def test_encoders_string_dtype_with_missing_values(encoder_class, dtype):
    values = ["a", "a", "b", None, "a", "b", None, "c"]
    df_obj = pd.DataFrame({"cat": pd.Series(values, dtype=object)})
    df_str = pd.DataFrame({"cat": _string_column(values, dtype)})
    df_input = df_str.copy()

    def encode(df):
        fitted = encoder_class(min_obs=2).fit_transform(df)
        transformed = encoder_class(min_obs=2).fit(df).transform(df)
        if encoder_class is OneHotEncoder:
            return fitted.toarray(), transformed.toarray()
        return fitted.values, transformed.values

    np.testing.assert_array_equal(encode(df_str), encode(df_obj))
    pd.testing.assert_frame_equal(df_str, df_input)


@pytest.mark.filterwarnings("error:.*fill value")
@pytest.mark.parametrize("dtype", ["string", "arrow"])
def test_load_data_string_dtype_with_missing_values(dtype):
    values = ["a", "a", "b", None, "a", "b", None]
    num = np.arange(7.0)
    df_obj = pd.DataFrame({"num": num, "cat": pd.Series(values, dtype=object)})
    df_str = pd.DataFrame({"num": num, "cat": _string_column(values, dtype)})

    result = load_data(df_str, ["num", "cat"])

    np.testing.assert_array_equal(result, load_data(df_obj, ["num", "cat"]))


@pytest.mark.parametrize("encoder_class", [LabelEncoder, OneHotEncoder])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
@pytest.mark.parametrize(
    "columns",
    [
        ["device", "city"],
        ["city"],
        ["city", "device", "extra"],
        ["town", "device"],
    ],
)
def test_encoders_reject_mismatched_columns(encoder_class, method, columns):
    train = pd.DataFrame({"city": ["a", "a", "b"], "device": ["x", "y", "y"]})
    encoder = encoder_class(min_obs=1)
    getattr(encoder, method)(train)
    test = train.assign(town=train.city, extra="z")[columns]
    original = test.copy()

    with pytest.raises(ValueError, match="columns") as exc:
        encoder.transform(test)
    assert str(list(train.columns)) in str(exc.value)
    assert str(columns) in str(exc.value)
    pd.testing.assert_frame_equal(test, original)


@pytest.mark.parametrize("encoder_class", [LabelEncoder, OneHotEncoder])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_encoders_column_schema_after_pickle_and_refit(encoder_class, method):
    train = pd.DataFrame({"city": ["a", "a", "b"], "device": ["x", "y", "y"]})
    original = train.copy()
    encoder = encoder_class(min_obs=1)
    getattr(encoder, method)(train)
    encoder = pickle.loads(pickle.dumps(encoder))

    def check_encoding(frame, expected):
        result = encoder.transform(frame)
        if encoder_class is OneHotEncoder:
            assert sparse.issparse(result)
            np.testing.assert_array_equal(result.toarray(), expected)
        else:
            pd.testing.assert_frame_equal(
                result,
                pd.DataFrame(
                    expected, index=frame.index, columns=frame.columns, dtype=float
                ),
            )

    check_encoding(train, [[0, 1], [0, 0], [1, 0]])
    test = pd.DataFrame({"city": ["new", "a"], "device": ["x", "new"]}, index=[7, 9])
    check_encoding(test, [[0, 1], [0, 0]])
    reversed_train = train[["device", "city"]]
    with pytest.raises(ValueError, match="columns"):
        encoder.transform(reversed_train)

    getattr(encoder, method)(reversed_train)
    check_encoding(reversed_train, [[1, 0], [0, 0], [0, 1]])
    with pytest.raises(ValueError, match="columns"):
        encoder.transform(train)
    pd.testing.assert_frame_equal(train, original)


@pytest.mark.parametrize("encoder_class", [LabelEncoder, OneHotEncoder])
@pytest.mark.parametrize("columns", [[0, 1], [0, "device"], [("a", 1), ("b", 2)]])
def test_encoders_non_string_columns(encoder_class, columns):
    train = pd.DataFrame([["a", "x"], ["a", "y"], ["b", "y"]], columns=columns)
    encoder = encoder_class(min_obs=1).fit(train)
    result = encoder.transform(train.copy())
    values = result.toarray() if sparse.issparse(result) else result.to_numpy()
    np.testing.assert_array_equal(values, [[0, 1], [0, 0], [1, 0]])
    with pytest.raises(ValueError, match="columns"):
        encoder.transform(train.iloc[:, ::-1])


def test_OneHotEncoder_transform_keeps_fitted_columns():
    # A column whose rows in new data all fall on the base (or an infrequent)
    # label must still produce its dummy columns, or the remaining columns
    # shift left and the output no longer matches the fitted layout.
    train = pd.DataFrame({"a": ["x"] * 10 + ["y"] * 10, "b": ["u"] * 10 + ["v"] * 10})
    test = pd.DataFrame({"a": ["x"] * 5, "b": ["u"] * 2 + ["v"] * 3})

    ohe = OneHotEncoder(min_obs=2).fit(train)
    X_train = ohe.transform(train).toarray()
    X_test = ohe.transform(test).toarray()

    assert X_test.shape == (test.shape[0], X_train.shape[1])
    # each row encodes the same whatever data it is transformed with
    X_both = ohe.transform(pd.concat([test, train], ignore_index=True)).toarray()
    np.testing.assert_array_equal(X_test, X_both[: len(test)])


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
@pytest.mark.parametrize("old, new", [(10, 2), (2, 10)])
def test_OneHotEncoder_set_params_min_obs(method, old, new):
    df = pd.DataFrame({"cat": ["a"] * 12 + ["b"] * 11 + ["c"] * 4 + ["d"] * 3})
    expected = OneHotEncoder(min_obs=new).fit_transform(df).toarray()

    ohe = OneHotEncoder(min_obs=old)
    fitted = ohe.fit_transform(df).toarray()
    assert fitted.shape != expected.shape

    # a fitted encoder keeps its encoding until it is fitted again
    ohe.set_params(min_obs=new)
    np.testing.assert_array_equal(ohe.transform(df).toarray(), fitted)

    if method == "fit":
        result = ohe.fit(df).transform(df)
    else:
        result = ohe.fit_transform(df)
    np.testing.assert_array_equal(result.toarray(), expected)


@pytest.mark.parametrize("encoder_class", [LabelEncoder, OneHotEncoder])
def test_missing_category_distinct_from_negative_code(encoder_class):
    df = pd.DataFrame({"code": [1, 1, 1, -98765, None]})
    encoder = encoder_class(min_obs=1)
    result = encoder.fit_transform(df)
    transformed = encoder.fit(df).transform(df)
    if encoder_class is OneHotEncoder:
        result, transformed = result.toarray(), transformed.toarray()
        assert result.shape == (5, 2)
    else:
        result, transformed = result.values, transformed.values
    assert np.unique(result, axis=0).shape[0] == 3
    np.testing.assert_array_equal(transformed, result)


@pytest.mark.parametrize("include_category", [False, True])
def test_load_data_nullable_numeric_features(include_category):
    df = pd.DataFrame(
        {
            "count": pd.Series([1, None, 3], dtype="Int64"),
            "flag": pd.Series([True, False, None], dtype="boolean"),
        }
    )
    if include_category:
        df["group"] = ["a", "b", "a"]
    X = load_data(df, list(df.columns))
    assert np.issubdtype(X.dtype, np.number)
    np.testing.assert_allclose(X[:, :2], [[1, 1], [np.nan, 0], [3, np.nan]])


def test_onehot_stacks_encoded_columns_once(monkeypatch):
    df = pd.DataFrame(
        {"a": [1, 1, 2], "constant": [0] * 3, "b": [2, 1, 1], "c": [1, 2, 1]}
    )
    calls = []
    hstack = sparse.hstack

    def record_stack(blocks, **kwargs):
        calls.append(len(blocks))
        return hstack(blocks, **kwargs)

    monkeypatch.setattr(sparse, "hstack", record_stack)
    result = OneHotEncoder(min_obs=1).fit_transform(df)
    np.testing.assert_array_equal(result.toarray(), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert calls == [3]
