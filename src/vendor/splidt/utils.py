# *****************************************************************************
#
# Copyright 2026
#   Murayyiam Parvez (Purdue University),
#   Annus Zulfiqar (University of Michigan),
#   Roman Beltiukov (University of California, Santa Barbara),
#   Shir Landau Feibish (The Open University of Israel),
#   Walter Willinger (NIKSUN Inc.),
#   Arpit Gupta (University of California, Santa Barbara),
#   Muhammad Shahbaz (University of Michigan)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# *****************************************************************************


from collections import defaultdict

import pandas as pd


def cut_to_partitions(depth, this_cut):
    # 0. process the recommended cut
    LOGICAL_PSIZE = depth / len(this_cut)
    cut_0s_and_1s = [0] * (depth - 1)
    for this_part, logical_p_cut_placement in enumerate(this_cut):
        if logical_p_cut_placement > 0:
            cut_here = int((this_part + logical_p_cut_placement) * LOGICAL_PSIZE)
            cut_here = min(cut_here, depth - 2)
            cut_0s_and_1s[cut_here] = 1

    # 1. get number of partitions with this cut
    this_cut_num_partitions = cut_0s_and_1s.count(1) + 1

    # 2. get partition sizes for this cut
    this_cut_partition_sizes = []
    current_partition_size = 1
    for do_cut in cut_0s_and_1s:
        # if not to cut, increment current partition size
        if not do_cut:
            current_partition_size += 1
            continue
        # cut found, add current partition size to partition sizes
        this_cut_partition_sizes.append(current_partition_size)
        current_partition_size = 1

    # this can happen for the last partition
    if len(this_cut_partition_sizes) < this_cut_num_partitions:
        this_cut_partition_sizes.append(current_partition_size)

    return this_cut_num_partitions, this_cut_partition_sizes

def read_processed_dataset(dataset_file):
    grouped_df = pd.read_pickle(dataset_file)
    if "grouped_test_df" not in grouped_df:
        grouped_df["grouped_test_df"] = grouped_df["ungrouped_test_df"].groupby("Flow ID")
    return grouped_df

def get_filtered_samples_and_labels(
    ungrouped_dataset,
    flows=None,
    min_window=1,
    max_window=10,
    windows=[1],
):
    filtered_df = filter_ungrouped_dataset(
        ungrouped_dataset, flows, min_window, max_window, windows
    )
    return filtered_df.drop(columns=["Label"]), filtered_df["Label"]


def filter_ungrouped_dataset(
    df,
    flows=None,
    min_window=1,
    max_window=10,
    windows=[1],
):
    if not all(min_window <= window <= max_window for window in windows):
        print(f"Error: Window values should be between {min_window} and {max_window}")
        return None
    if flows is None:
        return df[df["Window"].isin(windows)]
    return df[(df["Flow ID"].isin(flows)) & (df["Window"].isin(windows))]


def get_partition_exit_nodes_and_features(
    partition_size, children_left, children_right, features, feature_names, node_id=0, level=0
):
    # Initialize partition_roots for this call
    partition_exit_nodes = defaultdict(list)
    partition_features = defaultdict(set)

    # Check if it is a leaf node
    if children_left[node_id] == children_right[node_id]:
        return partition_exit_nodes, partition_features

    # Entering next partition, this is an exit node
    this_partition = level // partition_size
    if level % partition_size == 0:
        partition_exit_nodes[this_partition].append(node_id)

    # check for the feature of this node
    partition_features[this_partition].add(feature_names[features[node_id]])

    # Recur for left and right children and get their partition roots
    left_partition_roots, left_partition_features = get_partition_exit_nodes_and_features(
        partition_size,
        children_left,
        children_right,
        features,
        feature_names,
        children_left[node_id],
        level + 1,
    )

    right_partition_roots, right_partition_features = get_partition_exit_nodes_and_features(
        partition_size,
        children_left,
        children_right,
        features,
        feature_names,
        children_right[node_id],
        level + 1,
    )

    # Combine the partition roots from left and right subtrees
    for partition, roots in left_partition_roots.items():
        partition_exit_nodes[partition].extend(roots)

    for partition, roots in right_partition_roots.items():
        partition_exit_nodes[partition].extend(roots)

    # combine the partition features from left and right subtrees
    for partition, features in left_partition_features.items():
        partition_features[partition].update(features)

    for partition, features in right_partition_features.items():
        partition_features[partition].update(features)

    return partition_exit_nodes, partition_features

def get_partition_exit_node(
    partition_entry_points,
    children_left,
    children_right,
    feature,
    threshold,
    value,
    classes,
    sample,
    node_id=0,
):
    # Check if it is a leaf node
    if children_left[node_id] == children_right[node_id]:  # Leaf node
        # print(f"Leaf node reached. (Node ID: {node_id})")
        return None, classes[value[node_id][0].argmax()], True

    # entering next partition, exit now
    if node_id in partition_entry_points:
        return node_id, classes[value[node_id][0].argmax()], False

    # Get the feature to split on and the threshold
    feature_id = feature[node_id]
    threshold_value = threshold[node_id]

    if (sample.iloc[feature_id] if isinstance(sample, pd.Series) else sample[feature_id]) <= threshold_value:
        return get_partition_exit_node(
            partition_entry_points,
            children_left,
            children_right,
            feature,
            threshold,
            value,
            classes,
            sample,
            children_left[node_id],
        )
    else:
        return get_partition_exit_node(
            partition_entry_points,
            children_left,
            children_right,
            feature,
            threshold,
            value,
            classes,
            sample,
            children_right[node_id],
        )

def get_distinct_flow_features(model):
    # get distinct features of the model
    features = []
    for feature in model.feature:
        if feature not in features:
            features.append(feature)
    return features

def get_max_feat_threshold(max_feat_thres):
    max_feat_threshold = []
    for key in max_feat_thres.keys():
        max_feat_threshold.append(max_feat_thres[key])
    return max_feat_threshold
