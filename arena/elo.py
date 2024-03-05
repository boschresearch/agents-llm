# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""functions to compute elo ratings for models"""

import json
import math
import numpy as np
import os
from typing import Optional

import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from enum import Enum


class MatchResult(Enum):
    AWins = "a wins"
    Tie = "tie"
    BWins = "b wins"

def collate_results(
    result_directories: list[str], root_dir: str = "./"
) -> tuple[pd.DataFrame, list[str]]:
    """Collate match results.
    Collates the match results from the given result directories and returns a DataFrame with the match outcomes and a list of unique models.

    Args:
        result_directories (list[str]): A list of result directories.
        root_dir (str): The root directory.

    Returns:
        tuple: A tuple containing the DataFrame and a list of unique models.
    """
    model_a_list = []
    model_b_list = []
    results_list = []
    category_list = []

    for directory in result_directories:
        state_file = os.path.join(root_dir, directory, "state.json")
        if os.path.exists(state_file):
            with open(state_file, "r") as f:
                state = json.load(f)
                matches = state.get("matches", [])
                for match in matches:
                    result = match.get("result")
                    if result is not None:
                        model_a_list.append(
                            match.get("model_a", "model name not found")
                        )
                        model_b_list.append(
                            match.get("model_b", "model name not found")
                        )
                        results_list.append(result)
                        category_list.append(match.get("category_label", "category not found"))

    df = pd.DataFrame.from_dict(
        {"model_a": model_a_list, "model_b": model_b_list, "result": results_list, "category": category_list},
        dtype=str,
    )
    df["a_wins"] = df["result"] == MatchResult.AWins.value
    df["b_wins"] = df["result"] == MatchResult.BWins.value
    df["tie"] = df["result"] == MatchResult.Tie.value

    return df, list(set(model_a_list + model_b_list))


def compute_win_rate(
    results: pd.DataFrame, models: Optional[pd.Index] = None
) -> tuple[pd.DataFrame]:
    """
    Computes the win rate for each model based on the given match results.

    Args:
        results (pd.DataFrame): A DataFrame containing battle results.
        models (pd.Index): A list of unique models. If not provided, it will be inferred from the results.

    Returns:
        Tuple of pd.DataFrames containing:
            overall win rate
            overall pairwise win rates
            pairwise win count as `model a`
            pairwise win count as `model b`
            pairwise tie count
            pairwise match count as `model a`
            pairwise match count as `model b`
    """
    if models is None:
        models = pd.Index(pd.concat((results["model_a"], results["model_b"])).unique())

    # win count
    win_count_a = pd.pivot_table(
        results,
        values="a_wins",
        index="model_a",
        columns="model_b",
        aggfunc="sum",
        fill_value=0,
    ).reindex(index=models, columns=models, fill_value=0)
    match_count_a = pd.pivot_table(
        results, index="model_a", columns="model_b", aggfunc="size", fill_value=0
    ).reindex(index=models, columns=models, fill_value=0)
    win_count_b = pd.pivot_table(
        results,
        values="b_wins",
        index="model_b",
        columns="model_a",
        aggfunc="sum",
        fill_value=0,
    ).reindex(index=models, columns=models, fill_value=0)
    match_count_b = pd.pivot_table(
        results, index="model_b", columns="model_a", aggfunc="size", fill_value=0
    ).reindex(index=models, columns=models, fill_value=0)
    tie_count = pd.pivot_table(
        results,
        values="tie",
        index="model_a",
        columns="model_b",
        aggfunc="sum",
        fill_value=0,
    ).reindex(index=models, columns=models, fill_value=0)

    # win rate
    joint_win_rates = pd.DataFrame.from_dict(
        {
            "win_count_a": win_count_a.sum(axis=1),
            "match_count_a": match_count_a.sum(axis=1),
            "win_count_b": win_count_b.sum(axis=1),
            "match_count_b": match_count_b.sum(axis=1),
        }
    )
    joint_win_rates["win_rate_as_a"] = (
        joint_win_rates["win_count_a"] / joint_win_rates["match_count_a"]
    )
    joint_win_rates["win_rate_as_b"] = (
        joint_win_rates["win_count_b"] / joint_win_rates["match_count_b"]
    )
    joint_win_rates["win_count"] = (
        joint_win_rates["win_count_a"] + joint_win_rates["win_count_b"]
    )
    joint_win_rates["match_count"] = (
        joint_win_rates["match_count_a"] + joint_win_rates["match_count_b"]
    )
    joint_win_rates["win_rate"] = (
        joint_win_rates["win_count"] / joint_win_rates["match_count"]
    )

    pairwise_win_rates = (win_count_a + win_count_b) / (match_count_a + match_count_b)

    return (
        joint_win_rates,
        pairwise_win_rates,
        win_count_a,
        win_count_b,
        tie_count,
        match_count_a,
        match_count_b,
    )


# compute elo ratings
def compute_mle_elo(
    ptbl_a_win: pd.DataFrame,
    ptbl_b_win: pd.DataFrame,
    ptbl_tie: pd.DataFrame,
    SCALE=400,
    BASE=10,
    INIT_RATING=1000,
    reference_model: Optional[str] = "human_expert",
) -> pd.Series:
    """Compute Elo ratings using maximum likelihood estimation.

    Args:
        ptbl_a_win (pd.DataFrame): Number of wins as model A.
        ptbl_b_win (pd.DataFrame): Number of wins as model B.
        ptbl_tie (pd.DataFrame): Number of ties as model A.
        SCALE (int, optional): Elo scale. Defaults to 400.
        BASE (int, optional): Base for the log function. Defaults to 10.
        INIT_RATING (int, optional): Initial rating. Defaults to 1000.
        reference_model (str, optional): Reference model for calibration. Defaults to "human_expert".

    Returns:
        pd.Series: Elo ratings (sorted).
    """
    raise NotImplementedError("""
        No implementation is provided for the function compute_mle_elo.
        Consider implementing it based on the code available https://colab.research.google.com/drive/1KdwokPjirkTmpO_P1WByFNFiqxWQquwH.
        Do so at your own risk regarding license terms.
    """)


def compute_confidence_interval(
    results: pd.DataFrame,
    models: pd.Index,
    num_samples: int,
    num_round: int,
    normalize_human: bool = False,
) -> pd.DataFrame:
    """Compute confidence intervals on Elo.

    Compute configuration interval for Elo rating via bootstrapping, while resampling the same number of samples for
    every matchup.

    Args:
        results (pd.DataFrame): DataFrame containing the match results.
        models (pd.Index): List of models.
        num_samples (int): Number of samples to resample for each matchup. If None, adapt dynamically to existing data for each matchup.
        num_round (int): Number of rounds to resample.
        normalize_human (bool, optional): Normalize Elo ratings with respect to human expert. Defaults to False.

    Returns:
        pd.DataFrame: DataFrame with `num_round` rows containing the bootstrapped Elo ratings.
    """

    reference_model = "human_expert" if normalize_human else None

    # Create commutative index of model pairs
    model_pair_index = {}
    for n in range(len(models)):
        for m in range(n, len(models)):
            pair_str = models[n] + " vs " + models[m]
            model_pair_index[(models[n], models[m])] = pair_str
            if n != m:
                model_pair_index[(models[m], models[n])] = pair_str

    group_idx = results[["model_a", "model_b"]].apply(
        lambda x: model_pair_index[(x["model_a"], x["model_b"])], axis=1
    )
    groups = results.groupby(group_idx, as_index=False)

    def _sample_with_replacement(group):
        n_smp = len(group) if num_samples is None else num_samples
        return group.sample(n_smp, replace=True)
    
    rows = []
    for n in tqdm(range(num_round), desc="bootstrap Elo confidence intervals"):
        resampled_results = groups.apply(_sample_with_replacement).reset_index(drop=True)
        _, _, win_count_a, win_count_b, tie_count, _, _ = compute_win_rate(
            resampled_results, models
        )
        rows.append(
            compute_mle_elo(
                win_count_a, win_count_b, tie_count, reference_model=reference_model
            )
        )

    df = pd.DataFrame(rows)
    return df[df.median().sort_values(ascending=False).index]


# visualize elo ratings
def visualize_confidence_intervals(
    df: pd.DataFrame, title: str, fname: str, new_index: Optional[dict[str, str]] = None
) -> None:
    """Visualize confidence intervals.

    Visualize the confidence intervals for Elo ratings and save the plot as an image.

    Args:
        df (pd.DataFrame): DataFrame containing the bootstrapped Elo ratings.
        title (str): Title of the plot.
        fname (str): File name to save the plot.
        new_index (dict[str, str], optional): A dict used to rename the models. Defaults to None.
    """
    if new_index is None:
        new_index = {}
    bars = (
        pd.DataFrame(
            dict(
                lower=df.quantile(0.025),
                rating=df.quantile(0.5),
                upper=df.quantile(0.975),
            )
        )
        .rename(index=new_index)
        .reset_index(names="model")
        .sort_values("rating", ascending=False)
    )
    bars["error_y"] = bars["upper"] - bars["rating"]
    bars["error_y_minus"] = bars["rating"] - bars["lower"]
    bars["rating_rounded"] = np.round(bars["rating"], 2)
    fig = plt.figure()
    x = bars.index
    y = bars["rating"]
    yerr = [bars["error_y_minus"], bars["error_y"]]  # 'down' error  # 'up' error
    plt.errorbar(x, y, yerr=yerr, capsize=3, fmt="ko", ecolor="black")
    plt.xticks(x, bars["model"], rotation=90)
    plt.title(title)
    plt.ylabel("Rating")
    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches='tight')
    plt.close(fig)


def print_leaderboard_table(elo: pd.Series, ci: pd.DataFrame, displ_names: dict = None, rank_ub: bool = False, df: pd.DataFrame = None) -> str:
    """Print a leaderboard as latex table
    
    Args:
        elo (pd.Series): Elo ratings.
        ci (pd.DataFrame): Confidence intervals.
        displ_names (dict): Dictionary mapping model names to display names.
        rank_ub (bool): If True, add column showing `rank (upper bound)`.
        df: Optional raw voting data. If not None, add column showing number of votes.
    
    Returns:
        str: Latex table.
    """
    models = elo.index
    if not set(models) == set(ci.columns):
        raise ValueError("Elo index and confidence interval columns do not match.")
    if displ_names is None:
        displ_names = {}
    lower_bound = ci.quantile(0.025)
    upper_bound = ci.quantile(0.975)
    
    # make table head
    table_str = r"\begin{tabular}{c|c c"
    if rank_ub:
        table_str += " c"
    if df is not None:
        table_str += " c"
    table_str += "}\nModel"
    if rank_ub:
        table_str += " & Rank (UB)"
    table_str += r" & Elo & 95\% CI"
    if df is not None:
        table_str += " & Votes"
    table_str += r"\\" + "\n\\hline\n\\hline\n"

    for model in models:
        table_str += displ_names.get(model, model) + " & "
        if rank_ub:
            table_str += str(np.sum(lower_bound > upper_bound[model]) + 1) + " & "
        table_str += str(int(elo[model])) + " & "
        table_str += f"{lower_bound[model] - elo[model]:+0.0f}/{upper_bound[model] - elo[model]:+0.0f}"
        if df is not None:
            num_votes = np.sum(df["model_a"] == model) + np.sum(df["model_b"] == model)
            table_str += " & " + str(num_votes)
        table_str += r"\\" + "\n"
    table_str += r"\end{tabular}"
    
    print(table_str)
    return table_str
