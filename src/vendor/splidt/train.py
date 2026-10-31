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


import json
import os
import pickle
import shutil
import numpy as np
from sklearn.metrics import classification_report
from . import model, utils
from . import switch_resources as sw_resources

def train_partitions_recursively(
    ungrouped_training_dataset,
    tree_depth,
    leaf_nodes,
    num_partitions,
    partition_sizes,
    save_partition_trees=False,
    tree_save_path=None,
    feature_limit=0,
    flows=None,
    window=1,
    node_id_base=0,
):
    # # Train partition = P
    # print(f"\nTraining partition = {window}\n")
    # print(f"Partition size = {partition_sizes[window-1]}")

    # get the training and testing dataset for first window for all flows
    X_train, y_train = utils.get_filtered_samples_and_labels(
        ungrouped_training_dataset, flows=flows, min_window=1, max_window=50, windows=[window]
    )
    # drop the 'Flow ID' and 'Window' columns
    X_train_without_id = X_train.drop(columns=["Flow ID", "Window"])

    # get all unique features and labels
    all_features = X_train_without_id.columns
    all_labels = y_train.unique()

    # Train the first partition
    partition_dt = model.PartitionBasedDecisionTree(
        max_depth=tree_depth,
        max_leaf_nodes=leaf_nodes,
        partition_size=partition_sizes[window - 1],
        all_features=all_features,
        feature_limit=feature_limit,
        all_labels=all_labels,
        node_id_base=node_id_base,
    )

    # Replace inf values with NaN
    X_train_without_id = X_train_without_id.replace([np.inf, -np.inf], np.nan)
    # Identify rows with NaN values
    dropped_indices = X_train_without_id[X_train_without_id.isna().any(axis=1)].index
    # Drop rows with NaN and reset index
    X_train_without_id = X_train_without_id.drop(dropped_indices).reset_index(drop=True)
    X_train = X_train.drop(dropped_indices).reset_index(drop=True)
    y_train = y_train.drop(dropped_indices).reset_index(drop=True)

    if X_train_without_id.shape[0] == 0:
        print("Error: Empty training dataset. Exiting.")
        return None

    partition_dt.fit_parent_tree(X_train_without_id, y_train)
    partition_dt.show_partition_exit_nodes_and_features()

    # generate TCAM rules for this partitions
    partition_dt.generate_TCAM_entries()

    # save pkl model
    if save_partition_trees and tree_save_path is not None:
        subtree_id = node_id_base
        pkl_path = os.path.join(tree_save_path, f"subtree_{subtree_id}_model.pkl")
        json_path = os.path.join(tree_save_path, f"subtree_{subtree_id}_feature_map.json")

        with open(pkl_path, "wb") as pkl_file:
            pickle.dump(
                {
                    "subtree_id": subtree_id,
                    "feature_table_entries": partition_dt.ft_entries,
                    "tree_table_entries": partition_dt.tt_entries,
                },
                pkl_file,
            )

        feature_map = {}

        for fid, fname in enumerate(partition_dt.partition_features[0]):
            feature_map[f"feature_{fid}"] = fname

        with open(json_path, "w") as json_file:
            json.dump(
                {
                    "subtree_id": int(subtree_id),
                    "feature_map": {k: str(v) for k, v in feature_map.items()},
                },
                json_file,
                indent=4,
            )
        # print(f"[JSON SAVED] {json_path}")

    if partition_dt._exit_nodes is None:
        print("Error: Partition exit nodes not found. Exiting.")
        return partition_dt

    # do inference on the this window to determine split of the data
    train_data_split = partition_dt.get_data_split_at_partition_exit_nodes(X_train)

    # Train partition = P+1

    # train the second partition with the split data
    next_tree_depth = tree_depth - partition_sizes[window - 1]
    if next_tree_depth == 0:
        return partition_dt

    true_partition_flows = {
        node_id: samples for node_id, samples in enumerate(partition_dt._n_nodes)
    }

    for partition_exit_node in train_data_split.keys():
        # get training dataset for this next partition and train it
        train_partition_flows = train_data_split[partition_exit_node]
        if len(train_partition_flows) != int(true_partition_flows[partition_exit_node]):
            # issue warning but don't exit
            print(
                f"Warning: True partition flows: {true_partition_flows[partition_exit_node]}, ",
                end="",
            )
            print(f"Training partition flows: {len(train_partition_flows)}")

        this_partition_dt = train_partitions_recursively(
            ungrouped_training_dataset=ungrouped_training_dataset,
            tree_depth=next_tree_depth,
            leaf_nodes=leaf_nodes,
            num_partitions=num_partitions,
            partition_sizes=partition_sizes,
            save_partition_trees=save_partition_trees,
            tree_save_path=tree_save_path,
            feature_limit=feature_limit,
            flows=train_partition_flows,
            window=window + 1,
            node_id_base=partition_exit_node,
        )

        if this_partition_dt is None:
            print("Info: Skipping this partition model because of empty training dataset.")
            continue

        # add this partition classifier at the exit node
        partition_dt.next_partition_models[partition_exit_node] = this_partition_dt

        # add children TCAM rules to parent
        partition_dt.feature_table_entries += this_partition_dt.feature_table_entries
        partition_dt.tree_table_entries += this_partition_dt.tree_table_entries

        # add features for this partition to the parent
        partition_dt.partition_features[0].update(this_partition_dt.partition_features[0])

    return partition_dt


def single_run_train_arbitrary_partitions(parsed_args, results_path, model_config, save_tree=False,
                                         write_run_log=True):
    # extract model params
    max_depth = model_config.max_depth
    features_per_partition = model_config.features_per_partition
    c1 = model_config.c1
    c2 = model_config.c2
    c3 = model_config.c3
    c4 = model_config.c4
    c5 = model_config.c5
    c6 = model_config.c6

    # pick corresponding max_leaf_nodes
    leaf_nodes = min(2**max_depth, 4096)

    num_partitions, partition_sizes = utils.cut_to_partitions(
        depth=max_depth, this_cut=[c1, c2, c3, c4, c5, c6]
    )

    # Reject single-partition layouts: SpliDT requires multiple partitions.
    if num_partitions <= 1:
        return model.ModelConfig(
            max_depth=max_depth,
            features_per_partition=features_per_partition,
            c1=c1,
            c2=c2,
            c3=c3,
            c4=c4,
            c5=c5,
            c6=c6,
            num_partitions=num_partitions,
        )

    dataset_path = os.path.join(
        parsed_args.dataset.path,
        parsed_args.dataset.name,
        parsed_args.dataset.destination,
        f"dataset_df_p{num_partitions}.pkl",
    )

    read_processed_df = utils.read_processed_dataset(dataset_path)
    ungrouped_training_dataset = read_processed_df["ungrouped_train_df"]
    grouped_testing_dataset = read_processed_df["grouped_test_df"]

    tree_save_dir = None
    if save_tree:
        # Base directory construction
        base_dir = os.path.join(
            getattr(parsed_args, "HOME_DIRECTORY", os.path.expanduser("~")),  # fallback to home
            getattr(parsed_args, "PROJECT_ROOT", "/models"),  # fallback if missing
        )

        # Build the full path for tree saving
        tree_save_dir = os.path.join(
            base_dir,
            "models",
            f"{parsed_args.dataset.name}",
            f"d{max_depth}_np{num_partitions}_fl{features_per_partition}",
        )

        # Clean up any existing directory
        if os.path.exists(tree_save_dir):
            print(f"Existing directory found — removing: {tree_save_dir}")
            shutil.rmtree(tree_save_dir)

        # Create fresh directory
        os.makedirs(tree_save_dir, exist_ok=True)
        print(f"Trees will be saved to: {os.path.abspath(tree_save_dir)}")

    partition_classifier = train_partitions_recursively(
        ungrouped_training_dataset=ungrouped_training_dataset,
        tree_depth=max_depth,
        leaf_nodes=leaf_nodes,
        num_partitions=num_partitions,
        partition_sizes=partition_sizes,
        save_partition_trees=save_tree,
        tree_save_path=tree_save_dir,
        feature_limit=features_per_partition,
    )

    model_features = partition_classifier.partition_features[0]
    total_features = len(model_features)
    feature_entries = partition_classifier.feature_table_entries
    table_entries = partition_classifier.tree_table_entries

    # resources logic: select the model for resource estimation
    switch_model = parsed_args.switch_model.tofino1
    if parsed_args.switch_model.use_tofino2:
        switch_model = parsed_args.switch_model.tofino2

    FEATURE_WIDTH = switch_model.feature_width
    NODE_ID_WIDTH = switch_model.node_id_width
    NUM_MAU_STAGES = switch_model.num_ma_units
    # this is must for node_id (16-bit) and pkt_count (16-bit) ( always needed )
    BOOKKEEPING = switch_model.bookkeeping_stages
    # for IAT features only; include this if such a feature is being used
    IAT_BOOKKEEPING = switch_model.iat_bookkeeping_stages
    if any("IAT" in feat for feat in model_features):
        BOOKKEEPING += IAT_BOOKKEEPING

    # calculate number of stages
    feature_tcam_entries_per_key = sw_resources.calculate_allocated_tcam_entries(
        num_tcam_entries=feature_entries, width_per_key=FEATURE_WIDTH
    )

    table_tcam_entries_per_key = sw_resources.calculate_allocated_tcam_entries(
        num_tcam_entries=table_entries, width_per_key=FEATURE_WIDTH * features_per_partition
    )

    feature_table_stages = sw_resources.tcam_entries_to_stages(
        num_tcam_entries=feature_tcam_entries_per_key,
        width_per_key=NODE_ID_WIDTH + (FEATURE_WIDTH * features_per_partition),
    )

    tree_table_stage = sw_resources.tcam_entries_to_stages(
        num_tcam_entries=table_tcam_entries_per_key,
        width_per_key=NODE_ID_WIDTH + (FEATURE_WIDTH * features_per_partition),
    )

    remaining_stages = NUM_MAU_STAGES - (feature_table_stages + tree_table_stage)
    num_flows = sw_resources.stages_to_registers(
        num_features=BOOKKEEPING + features_per_partition, remaining_stages=remaining_stages
    )

    # resubmission traffic estimation
    resubmission_traffic = sw_resources.get_resubmission_traffic_Gbps(
        switch_model, num_flows, num_partitions
    )
    is_resubmission_feasible = resubmission_traffic <= switch_model.resubmission_bw_Gbps

    # drop the 'Flow ID' and 'Window' columns
    train_features = ungrouped_training_dataset.drop(columns=["Flow ID", "Window"]).columns
    # train_labels = ungrouped_training_dataset['Label'].unique()

    # generate the window-based model
    window_dt = model.WindowBasedDecisionTree(partition_classifier)
    ground_truth, predictions = window_dt.evaluate_test_set(grouped_testing_dataset, train_features)

    # get the classification report
    report = classification_report(ground_truth, predictions, output_dict=True, zero_division=0)

    result_str = f"Max Depth = {max_depth}, "
    result_str += f"Feature Limit = {features_per_partition}, "
    result_str += f"Total Features = {total_features}, "
    result_str += f"Number of Partitions = {num_partitions}, "
    result_str += f"F1 Score = {report['macro avg']['f1-score']}, "
    result_str += f"Feature Table Entries = {feature_entries}, "
    result_str += f"Tree Table Entries = {table_entries}, "
    result_str += f"Number of flows = {num_flows}, "
    result_str += f"Partition Sizes = {partition_sizes}, "
    result_str += f"Resubmission Traffic = {resubmission_traffic}, "
    result_str += f"Model Features = {model_features}\n"

    if write_run_log:
        with open(os.path.join(results_path, f"results-d{max_depth}.txt"), "a") as results_file:
            results_file.write(result_str)

    f1_score = report["macro avg"]["f1-score"]

    # the design is feasible if the resubmission traffic is within the bandwidth
    # and it's able to support some flows
    is_feasible = num_flows > 0 and is_resubmission_feasible
    if not is_resubmission_feasible:
        # this allows us to encode feasibility within number of flows
        f1_score *= 0
        num_flows *= 0

    metrics = model.ModelConfig(
        max_depth=max_depth,
        features_per_partition=features_per_partition,
        c1=c1,
        c2=c2,
        c3=c3,
        c4=c4,
        c5=c5,
        c6=c6,
        num_partitions=num_partitions,
        f1_score=f1_score,
        num_flows=num_flows,
        feasible=is_feasible,
        total_features=total_features,
        feature_entries=feature_entries,
        table_entries=table_entries,
    )



    return metrics, partition_classifier, ground_truth, predictions

