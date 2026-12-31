import argparse
import logging
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

logger = logging.getLogger("causalml")


def smd(feature, treatment):
    """Calculate the standard mean difference (SMD) of a feature between the
    treatment and control groups.

    The definition is available at
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3144483/#s11title

    Args:
        feature (pandas.Series): a column of a feature to calculate SMD for
        treatment (pandas.Series): a column that indicate whether a row is in
                                   the treatment group or not

    Returns:
        (float): The SMD of the feature
    """
    t = feature[treatment == 1]
    c = feature[treatment == 0]
    return (t.mean() - c.mean()) / np.sqrt(0.5 * (t.var() + c.var()))


def create_table_one(data, treatment_col, features, with_std=True, with_counts=True):
    """Report balance in input features between the treatment and control groups.

    References:
        R's tableone at CRAN: https://github.com/kaz-yos/tableone
        Python's tableone at PyPi: https://github.com/tompollard/tableone

    Args:
        data (pandas.DataFrame): total or matched sample data
        treatment_col (str): the column name for the treatment
        features (list of str): the column names of features
        with_std (bool): whether to output std together with mean values as in <mean> (<std>) format
        with_counts (bool): whether to include a row counting the total number of samples

    Returns:
        (pandas.DataFrame): A table with the means and standard deviations in
            the treatment and control groups, and the SMD between two groups
            for the features.
    """
    t1 = pd.pivot_table(
        data[features + [treatment_col]],
        columns=treatment_col,
        aggfunc=[
            lambda x: (
                "{:.2f} ({:.2f})".format(x.mean(), x.std())
                if with_std
                else "{:.2f}".format(x.mean())
            )
        ],
    )
    t1.columns = t1.columns.droplevel(level=0)
    t1["SMD"] = data[features].apply(lambda x: smd(x, data[treatment_col])).round(4)

    if with_counts:
        n_row = data.groupby(treatment_col).size().to_frame().T
        n_row["SMD"] = ""
        n_row.index = ["n"]

        t1 = pd.concat([n_row, t1], axis=0)

    # A categorical treatment can put 1 before 0 in both the pivot and counts.
    if list(t1.columns) == [1, 0, "SMD"]:
        t1 = t1[[0, 1, "SMD"]]
    t1.columns.name = ""
    t1.columns = ["Control", "Treatment", "SMD"]
    t1.index.name = "Variable"

    return t1


def _abs_difference(values, value):
    """Absolute difference without integer wraparound."""
    is_sparse = isinstance(values.dtype, pd.SparseDtype)
    if (
        not is_sparse
        and pd.api.types.is_signed_integer_dtype(values.dtype)
        and values.dtype.itemsize == 8
    ):
        # A signed 64-bit difference can span the entire uint64 range.
        # Choose the extrema before casting, preserving signed ordering.
        # Use the nullable counterpart for pandas extension dtypes.
        unsigned = "uint64" if isinstance(values.dtype, np.dtype) else "UInt64"
        return np.maximum(values, value).astype(unsigned) - np.minimum(
            values, value
        ).astype(unsigned)
    if pd.api.types.is_unsigned_integer_dtype(values.dtype) and not is_sparse:
        return np.maximum(values, value) - np.minimum(values, value)
    return np.abs(values - value)


class NearestNeighborMatch:
    """
    Propensity score matching based on the nearest neighbor algorithm.

    Attributes:
        caliper (float): threshold to be considered as a match.
        replace (bool): whether to match with replacement or not
        ratio (int): ratio of control / treatment to be matched.
        shuffle (bool): whether to shuffle the treatment group data before
            matching
        treatment_to_control (bool): whether to match treatment to control
            or control to treatment
        random_state (numpy.random.RandomState or int): RandomState or an int
            seed
        n_jobs (int): The number of parallel jobs to run for neighbors search.
            None means 1 unless in a joblib.parallel_backend context. -1 means using all processors

    Fitted attributes (populated after :meth:`match`):
        ``matched_indexes_`` (pandas.DataFrame): two-column dataframe with the
            ``(from, to)`` pairs of original data indices produced by the most
            recent :meth:`match` call. ``from`` corresponds to the matching
            source group (treatment if ``treatment_to_control`` else control);
            ``to`` is the matched counterpart from the opposite group. Each row
            is one matched pair, so with ``ratio > 1`` a single ``from`` index
            can appear multiple times against distinct ``to`` indices. Useful
            for joining matched pairs back to upstream metadata or auditing the
            matching outcome (see uber/causalml#621). ``match_by_group`` calls
            :meth:`match` once per group, so the attribute reflects the last
            group processed.
    """

    def __init__(
        self,
        caliper=0.2,
        replace=False,
        ratio=1,
        shuffle=True,
        treatment_to_control=True,
        random_state=None,
        n_jobs=-1,
    ):
        """Initialize a propensity score matching model.

        Args:
            caliper (float): threshold to be considered as a match.
            replace (bool): whether to match with replacement or not
            ratio (int): ratio of control / treatment to be matched.
            shuffle (bool): whether to shuffle the treatment group data before
                matching or not
            random_state (numpy.random.RandomState or int): RandomState or an
                int seed
            n_jobs (int): The number of parallel jobs to run for neighbors search.
                None means 1 unless in a joblib.parallel_backend context. -1 means using all processors
        """
        self.caliper = caliper
        self.replace = replace
        self.ratio = ratio
        self.shuffle = shuffle
        self.treatment_to_control = treatment_to_control
        self.random_state = check_random_state(random_state)
        self.n_jobs = n_jobs

    def match(self, data, treatment_col, score_cols):
        """Find matches from the control group by matching on specified columns
        (propensity preferred).

        Args:
            data (pandas.DataFrame): total input data
            treatment_col (str): the column name for the treatment
            score_cols (list): list of column names for matching (propensity
                column should be included)

        Returns:
            (pandas.DataFrame): The subset of data consisting of matched
                treatment and control group data.
        """
        assert isinstance(score_cols, list), "score_cols must be a list"
        if (
            isinstance(self.ratio, bool)
            or not isinstance(self.ratio, (int, np.integer))
            or self.ratio < 1
        ):
            raise ValueError(
                f"ratio must be a positive integer, but was {self.ratio!r}"
            )
        if (
            isinstance(self.caliper, bool)
            or not isinstance(self.caliper, (int, float, np.integer, np.floating))
            or not np.isfinite(self.caliper)
            or self.caliper < 0
        ):
            raise ValueError(
                f"caliper must be a non-negative finite float, but was {self.caliper!r}"
            )
        # Match on row positions so duplicate index labels cannot pull in rows
        # that were not matched (uber/causalml#1154). The original labels are
        # restored for ``matched_indexes_`` and the returned rows are picked
        # by position below.
        original_data = data
        index_labels = data.index
        data = data.reset_index(drop=True)
        treatment = data.loc[data[treatment_col] == 1, score_cols]
        control = data.loc[data[treatment_col] == 0, score_cols]

        # Picks whether to use treatment or control for matching direction
        match_from = treatment if self.treatment_to_control else control
        match_to = control if self.treatment_to_control else treatment
        # Rows without a score do not count towards the caliper.
        score_values = data[score_cols].astype(float).values
        sdcal = np.nan
        if self.replace or not np.isnan(score_values).all():
            sdcal = self.caliper * np.nanstd(score_values)

        if self.replace:
            if len(match_from) == 0 or len(match_to) == 0:
                # Nothing to match, e.g. a group without control rows in
                # match_by_group(). StandardScaler rejects an empty side.
                self.matched_indexes_ = pd.DataFrame(
                    {"from": index_labels[:0], "to": index_labels[:0]}
                )
                return original_data.iloc[0:0]

            # Use every candidate when there are fewer of them than the ratio,
            # as the search without replacement does.
            ratio = min(self.ratio, len(match_to))

            scaler = StandardScaler()
            scaler.fit(data[score_cols])
            if self.caliper == 0:
                # Scaling can round different scores to the same float, so give
                # each distinct score its own code. Missing scores stay NaN.
                scores = data[score_cols]
                codes = scores.apply(lambda col: pd.factorize(col, sort=True)[0])
                codes = codes.where(scores.notna())
                match_from_scaled = codes.loc[match_from.index]
                match_to_scaled = codes.loc[match_to.index]
            else:
                match_from_scaled = pd.DataFrame(
                    scaler.transform(match_from), index=match_from.index
                )
                match_to_scaled = pd.DataFrame(
                    scaler.transform(match_to), index=match_to.index
                )

            # SD is the same as caliper because we use a StandardScaler above
            sdcal = self.caliper

            # At zero caliper only equality matters. Manhattan distance avoids
            # cancellation that can round small Euclidean distances to zero.
            matching_model = NearestNeighbors(
                n_neighbors=ratio,
                n_jobs=self.n_jobs,
                metric="manhattan" if sdcal == 0 else "minkowski",
            )
            matching_model.fit(match_to_scaled)
            distances, indices = matching_model.kneighbors(match_from_scaled)
            # The output pairs are ordered by neighbor rank, then source row.
            # Keep the distance/index matrices two-dimensional instead of
            # repeating every scaled feature row once per neighbor.
            if sdcal == 0:
                cond = distances == 0
            else:
                cond = (distances / np.sqrt(len(score_cols))) < sdcal
            # NumPy traverses the transposed mask in rank-major order, matching
            # the previous transpose/flatten/concat sequence exactly.
            from_positions = np.nonzero(cond.T)[1]
            from_pairs = match_from_scaled.index.to_numpy()[from_positions]
            to_pairs = match_to_scaled.index.to_numpy()[indices.T[cond.T]]
            # Deduplicate the indices of the treatment group
            from_idx_matched = np.unique(from_pairs)
            # XXX: Should we deduplicate the indices of the control group too?
            to_idx_matched = to_pairs
        else:
            assert len(score_cols) == 1, (
                "Matching on multiple columns is only supported using the "
                "replacement method (if matching on multiple columns, set "
                "replace=True)."
            )
            # Rows with a missing score cannot be matched.
            match_from, match_to = match_from.dropna(), match_to.dropna()
            # unpack score_cols for the single-variable matching case
            score_col = score_cols[0]
            score_dtype = match_to[score_col].dtype
            if pd.api.types.is_bool_dtype(score_dtype):
                # Booleans cannot be subtracted, so match them as 0 and 1.
                match_from = match_from.astype("int64")
                match_to = match_to.astype("int64")
            elif (
                pd.api.types.is_signed_integer_dtype(score_dtype)
                and not isinstance(score_dtype, pd.SparseDtype)
                and score_dtype.itemsize < 8
            ):
                # Differences of small signed integers can overflow their own type.
                wide = "int64" if isinstance(score_dtype, np.dtype) else "Int64"
                match_from, match_to = match_from.astype(wide), match_to.astype(wide)

            if self.shuffle:
                from_indices = self.random_state.permutation(match_from.index)
            else:
                from_indices = match_from.index

            from_idx_matched = []
            to_idx_matched = []
            # Track each accepted (from, to) pair so ``matched_indexes_`` can
            # report the actual row-aligned pairing: ``from_idx_matched`` only
            # records a from-index the first time a candidate is accepted,
            # so it cannot be repeated to recover pairs under ``ratio > 1``.
            from_pairs_list = []
            to_pairs_list = []
            to_scores = match_to[score_col]
            if (
                match_to.index.is_unique
                and match_from.index.is_unique
                and isinstance(to_scores.dtype, np.dtype)
                and to_scores.dtype.kind in "iuf"
            ):
                # Same greedy search on plain arrays. argpartition sees the same
                # distances in the same order as the pandas loop below, so ties
                # and the order of the ``ratio`` picks are unchanged, but the
                # unmatched pool is no longer rebuilt as a Series for every row.
                to_values = to_scores.to_numpy()
                from_values = match_from[score_col].to_numpy()[
                    match_from.index.get_indexer(from_indices)
                ]
                unmatched = np.ones(len(to_values), dtype=bool)
                for from_idx, from_value in zip(from_indices, from_values):
                    available = np.flatnonzero(unmatched)
                    if len(available) == 0:
                        break
                    dist = _abs_difference(to_values[available], from_value)
                    kth = min(self.ratio, len(dist) - 1)
                    from_idx_added = False
                    for pos in np.argpartition(dist, kth)[: self.ratio]:
                        if dist[pos] <= sdcal:
                            if not from_idx_added:
                                from_idx_matched.append(from_idx)
                                from_idx_added = True
                            to_idx = match_to.index[available[pos]]
                            to_idx_matched.append(to_idx)
                            from_pairs_list.append(from_idx)
                            to_pairs_list.append(to_idx)
                            unmatched[available[pos]] = False
            else:
                unmatched = pd.Series(True, index=match_to.index)

                for from_idx in from_indices:
                    dist = _abs_difference(
                        match_to.loc[unmatched, score_col],
                        match_from.loc[from_idx, score_col],
                    )
                    # Stop early once the control pool is exhausted; otherwise
                    # np.argpartition below would be called on an empty array.
                    if len(dist) == 0:
                        break
                    # Gets up to self.ratio lowest dists. Cap the partition index at
                    # the last available position so argpartition does not raise
                    # "kth out of bounds" when fewer than self.ratio controls remain
                    # (e.g. balanced 1:1 matching, where the final treatment unit
                    # sees a single unmatched control).
                    kth = min(self.ratio, len(dist) - 1)
                    to_np_idx_list = np.argpartition(dist, kth)[: self.ratio]
                    to_idx_list = dist.index[to_np_idx_list]
                    from_idx_added = False
                    for i, to_idx in enumerate(to_idx_list):
                        if dist[to_idx] <= sdcal:
                            if not from_idx_added:
                                from_idx_matched.append(from_idx)
                                from_idx_added = True
                            to_idx_matched.append(to_idx)
                            from_pairs_list.append(from_idx)
                            to_pairs_list.append(to_idx)
                            unmatched.loc[to_idx] = False

        # Persist the (from, to) pair mapping so callers can join matched pairs
        # back onto the original data without re-running the matching. See
        # uber/causalml#621.
        if self.replace:
            self.matched_indexes_ = pd.DataFrame(
                {"from": index_labels[from_pairs], "to": index_labels[to_pairs]}
            )
        else:
            self.matched_indexes_ = pd.DataFrame(
                {
                    "from": index_labels[np.array(from_pairs_list, dtype=int)],
                    "to": index_labels[np.array(to_pairs_list, dtype=int)],
                }
            )

        return original_data.iloc[
            np.concatenate(
                [
                    np.array(from_idx_matched, dtype=int),
                    np.array(to_idx_matched, dtype=int),
                ]
            )
        ]

    def match_by_group(self, data, treatment_col, score_cols, groupby_col):
        """Find matches from the control group stratified by groupby_col, by
        matching on specified columns (propensity preferred).

        Args:
            data (pandas.DataFrame): total sample data
            treatment_col (str): the column name for the treatment
            score_cols (list): list of column names for matching (propensity
                column should be included)
            groupby_col (str): the column name to be used for stratification

        Returns:
            (pandas.DataFrame): The subset of data consisting of matched
                treatment and control group data.
        """
        # Iterate over the groups instead of using groupby().apply(): recent
        # pandas versions leave the grouping column out of the frame that apply
        # passes in, which would drop groupby_col from the matched data.
        matched = [
            self.match(data=group, treatment_col=treatment_col, score_cols=score_cols)
            for _, group in data.groupby(groupby_col)
        ]
        if not matched:
            return data.iloc[0:0]
        return pd.concat(matched)


class MatchOptimizer:
    def __init__(
        self,
        treatment_col="is_treatment",
        ps_col="pihat",
        user_col=None,
        matching_covariates=None,
        max_smd=0.1,
        max_deviation=0.1,
        caliper_range=(0.01, 0.5),
        max_pihat_range=(0.95, 0.999),
        max_iter_per_param=5,
        min_users_per_group=1000,
        smd_cols=None,
        dev_cols_transformations=None,
        dev_factor=1.0,
        verbose=True,
    ):
        """Finds the set of parameters that gives the best matching result.

        Score = (number of features with SMD > max_smd)
                + (sum of deviations for important variables
                   * deviation factor)

        The logic behind the scoring is that we are most concerned with
        minimizing the number of features where SMD is lower than a certain
        threshold (max_smd). However, we would also like the matched dataset
        not deviate too much from the original dataset, in terms of key
        variable(s), so that we still retain a similar userbase.

        Args:
            - treatment_col (str): name of the treatment column
            - ps_col (str): name of the propensity score column
            - user_col (str, optional): name of the user ID column
            - matching_covariates (list, optional): columns to balance. Defaults
                to [ps_col]
            - max_smd (float): maximum acceptable SMD
            - max_deviation (float): maximum acceptable deviation for
                important variables
            - caliper_range (tuple): low and high bounds for caliper search
                range
            - max_pihat_range (tuple): low and high bounds for max pihat
                search range
            - max_iter_per_param (int): maximum number of search values per
                parameters
            - min_users_per_group (int): minimum number of users per group in
                matched set
            - smd_cols (list, optional): score is more sensitive to these
                features exceeding max_smd. They must be in matching_covariates.
                Defaults to [ps_col] if ps_col is in matching_covariates,
                otherwise to no feature
            - dev_factor (float): importance weight factor for dev_cols
                (e.g. dev_factor=1 means a 10% deviation leads to penalty of 1
                in score)
            - dev_cols_transformations (dict, optional): dict of transformations
                to be made on dev_cols. Defaults to {ps_col: np.mean}
            - verbose (bool): boolean flag for printing statements

        Returns:
            The best matched dataset (pd.DataFrame)
        """
        if matching_covariates is None:
            matching_covariates = [ps_col]
        if smd_cols is None:
            smd_cols = [ps_col] if ps_col in matching_covariates else []
        if dev_cols_transformations is None:
            dev_cols_transformations = {ps_col: np.mean}

        self.treatment_col = treatment_col
        self.ps_col = ps_col
        self.user_col = user_col
        self.matching_covariates = matching_covariates
        self.max_smd = max_smd
        self.max_deviation = max_deviation
        self.caliper_range = np.linspace(*caliper_range, num=max_iter_per_param)
        self.max_pihat_range = np.linspace(*max_pihat_range, num=max_iter_per_param)
        self.max_iter_per_param = max_iter_per_param
        self.min_users_per_group = min_users_per_group
        self.smd_cols = smd_cols
        self.dev_factor = dev_factor
        self.dev_cols_transformations = dev_cols_transformations
        self.best_params = {}
        self.best_score = 1e7  # ideal score is 0
        self.verbose = verbose
        self.pass_all = False

    def single_match(self, score_cols, pihat_threshold, caliper):
        matcher = NearestNeighborMatch(caliper=caliper, replace=True)
        df_matched = matcher.match(
            data=self.df[self.df[self.ps_col] < pihat_threshold],
            treatment_col=self.treatment_col,
            score_cols=score_cols,
        )
        return df_matched

    def check_table_one(self, tableone, matched, score_cols, pihat_threshold, caliper):
        # check if better than past runs
        smd_values = np.abs(tableone[tableone.index != "n"]["SMD"].astype(float))
        num_cols_over_smd = (smd_values >= self.max_smd).sum()
        self.cols_to_fix = (
            smd_values[smd_values >= self.max_smd]
            .sort_values(ascending=False)
            .index.values
        )
        if self.user_col is None:
            num_users_per_group = matched.groupby(self.treatment_col).size().min()
        else:
            num_users_per_group = (
                matched.groupby(self.treatment_col)[self.user_col].nunique().min()
            )
        deviations = []
        for col, trans in self.dev_cols_transformations.items():
            original_stat = self.original_stats[col]
            matched_stat = trans(matched[matched[self.treatment_col] == 1][col])
            deviation = (
                0.0
                if original_stat == 0 and matched_stat == 0
                else np.abs(np.divide(original_stat, matched_stat) - 1)
            )
            deviations.append(deviation)

        score = num_cols_over_smd
        score += len(
            [col for col in self.smd_cols if smd_values.loc[col] >= self.max_smd]
        )
        score += np.sum([dev * 10 * self.dev_factor for dev in deviations])

        # check if can be considered as best score
        if score < self.best_score and num_users_per_group >= self.min_users_per_group:
            self.best_score = score
            self.best_params = {
                "score_cols": score_cols.copy(),
                "pihat": pihat_threshold,
                "caliper": caliper,
            }
            self.best_matched = matched.copy()
        if self.verbose:
            logger.info(
                "\tScore: {:.03f} (Best Score: {:.03f})\n".format(
                    score, self.best_score
                )
            )

        # check if passes all criteria
        self.pass_all = (
            (num_users_per_group >= self.min_users_per_group)
            and (num_cols_over_smd == 0)
            and all(dev < self.max_deviation for dev in deviations)
        )

    def match_and_check(self, score_cols, pihat_threshold, caliper) -> bool:
        """Return whether the trial had both arms and was scored."""
        if self.verbose:
            logger.info(
                "Preparing match for: caliper={:.03f}, "
                "pihat_threshold={:.03f}, "
                "score_cols={}".format(caliper, pihat_threshold, score_cols)
            )
        df_matched = self.single_match(
            score_cols=score_cols, pihat_threshold=pihat_threshold, caliper=caliper
        )
        treatment = df_matched[self.treatment_col]
        if not (treatment == 0).any() or not (treatment == 1).any():
            if self.verbose:
                logger.info("\tSkipping match without both treatment and control rows.")
            return False

        tableone = create_table_one(
            df_matched, self.treatment_col, self.matching_covariates
        )
        self.check_table_one(tableone, df_matched, score_cols, pihat_threshold, caliper)
        return True

    def search_best_match(self, df):
        self.best_score = 1e7
        self.best_params = {}
        self.best_matched = None
        self.df = df

        self.original_stats = {}
        for col, trans in self.dev_cols_transformations.items():
            self.original_stats[col] = trans(
                self.df[self.df[self.treatment_col] == 1][col]
            )

        # search best max pihat
        if self.verbose:
            logger.info("SEARCHING FOR BEST PIHAT")
        score_cols = [self.ps_col]
        caliper = self.caliper_range[-1]
        for pihat_threshold in self.max_pihat_range:
            self.match_and_check(score_cols, pihat_threshold, caliper)

        if self.best_matched is None:
            raise ValueError(
                "No matching result met "
                f"min_users_per_group={self.min_users_per_group} users per group."
            )

        # search best score_cols
        if self.verbose:
            logger.info("SEARCHING FOR BEST SCORE_COLS")
        pihat_threshold = self.best_params["pihat"]
        caliper = self.caliper_range[int(self.caliper_range.shape[0] / 2)]
        score_cols = [self.ps_col]
        while not self.pass_all:
            if len(self.cols_to_fix) == 0:
                break
            elif np.intersect1d(self.cols_to_fix, score_cols).shape[0] > 0:
                break
            else:
                score_cols.append(self.cols_to_fix[0])
                if not self.match_and_check(score_cols, pihat_threshold, caliper):
                    break

        # search best caliper
        if self.verbose:
            logger.info("SEARCHING FOR BEST CALIPER")
        score_cols = self.best_params["score_cols"]
        pihat_threshold = self.best_params["pihat"]
        for caliper in self.caliper_range:
            self.match_and_check(score_cols, pihat_threshold, caliper)

        # summarize
        if self.verbose:
            logger.info("\n-----\nBest params are:\n{}".format(self.best_params))

        return self.best_matched


if __name__ == "__main__":
    from .features import load_data
    from .propensity import ElasticNetPropensityModel

    TREATMENT_COL = "treatment"
    SCORE_COL = "score"
    GROUPBY_COL = "group"

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True, dest="input_file")
    parser.add_argument("--output-file", required=True, dest="output_file")
    parser.add_argument("--treatment-col", default=TREATMENT_COL, dest="treatment_col")
    parser.add_argument("--groupby-col", default=GROUPBY_COL, dest="groupby_col")
    parser.add_argument("--score-col", default=SCORE_COL, dest="score_col")
    parser.add_argument("--feature-cols", nargs="+", required=True, dest="feature_cols")
    parser.add_argument(
        "--matching-cols", nargs="+", required=True, dest="matching_cols"
    )
    parser.add_argument("--caliper", type=float, default=0.2)
    parser.add_argument("--replace", default=False, action="store_true")
    parser.add_argument("--ratio", type=int, default=1)

    args = parser.parse_args()

    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

    logger.info("Loading data from {}".format(args.input_file))
    df = pd.read_csv(args.input_file)
    df[args.treatment_col] = df[args.treatment_col].astype(int)
    logger.info("shape: {}\n{}".format(df.shape, df.head()))

    pm = ElasticNetPropensityModel(random_state=42)
    w = df[args.treatment_col].values
    X = load_data(
        data=df,
        features=args.feature_cols,
    )

    logger.info("Scoring with a propensity model: {}".format(pm))
    df[args.score_col] = pm.fit_predict(X, w)

    logger.info(
        "Balance before matching:\n{}".format(
            create_table_one(
                data=df, treatment_col=args.treatment_col, features=args.matching_cols
            )
        )
    )
    logger.info(
        "Matching based on the propensity score with the nearest neighbor model"
    )
    psm = NearestNeighborMatch(replace=args.replace, ratio=args.ratio, random_state=42)
    matched = psm.match_by_group(
        data=df,
        treatment_col=args.treatment_col,
        score_cols=[args.score_col],
        groupby_col=args.groupby_col,
    )
    logger.info("shape: {}\n{}".format(matched.shape, matched.head()))

    logger.info(
        "Balance after matching:\n{}".format(
            create_table_one(
                data=matched,
                treatment_col=args.treatment_col,
                features=args.matching_cols,
            )
        )
    )
    matched.to_csv(args.output_file, index=False)
    logger.info("Matched data saved as {}".format(args.output_file))
