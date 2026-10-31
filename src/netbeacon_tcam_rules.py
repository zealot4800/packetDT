from itertools import product

import numpy as np


def find_next_split(minz, maxz):
    count = 0
    while (minz >> count) & 1 == 0 and (minz + (1 << count)) < maxz:
        count += 1
    if (minz + (1 << count)) > maxz:
        return 1 << (count - 1)
    return 1 << count


def range_to_tenary(minz, maxz):  # [minz,maxz)
    # return value: for example, range_to_tenary(0,48) return [0, 32] and [32, 16],
    # Two prefixes, the first covering 32 numbers starting from 0 and the second covering 16 numbers starting from 32
    if maxz <= minz:
        return [[], []]
    start_num = []
    bcount = []
    while True:
        a = find_next_split(minz, maxz)
        start_num.append(minz)
        bcount.append(a)
        if minz + a == maxz:
            break
        minz += a

    return start_num, bcount


def get_mask(length, num):
    # length: the number of mask bits, num: the number of covers, i.e., the bcount returned by range_to_tenary
    a = int(np.log2(num))
    result = "0b"
    for i in range(length - a):
        result += "1"
    for i in range(a):  # mask position is 0
        result += "0"
    return result


def get_value_mask(s, bits):  # Convert 1**00 to 10000 and mask 10011,bits is the number of bits
    value = s.copy()
    mask = ["1"] * bits
    for i in range(len(s)):
        if s[i] == "*":
            value[i] = "0"
            mask[i] = "0"  # 0 is anything
    return "".join(value), "".join(mask)


def get_feature_table_range_mark(length, num, valid):
    # length: range mark bits，valid: the number of feature thresholds，num: the serial number of basis range

    result = "0b"
    for i in range(num):
        result += "0"
    for i in range(valid - num):
        result += "1"
    for i in range(length - valid):  # Invalid bits default to 0
        result += "0"

    return result


def get_model_table_range_mark(length, a, b, valid):
    # length: the bits of range mark，valid: the number of feature thresholds，a,b: the left and right of associate range，
    result = ["0"] * length
    for n in range(valid):
        if n < abs(b):
            result[n] = "0"
        elif n >= a - 1:
            result[n] = "1"
        else:
            result[n] = "*"
    return result


def get_feature_table_entries(feat_dict, key_bits, key_encode_bits, pkts=None):
    # feat_dict: the threshold value of each feature, key_bits: the number of bits of the feature, key_encode_bits: the number of bits of the range mark, pkts: the number of pkts packets, optional
    # return value is a dict, key is feature, value is list, each item in the list is a table item in the corresponding feature table, including: [priority, value, mask, action parameter, (number of packets)
    feat_table_datas = {}
    for key in feat_dict.keys():
        thres = feat_dict[key]

        feat_table = []
        sum1 = 0
        priority = 1
        for i in range(len(thres)):
            # inside thresh loop
            best_start = 0
            best_end = 0
            min_entries = 100000
            end = thres[i]

            while (i != len(thres) - 1 and end < thres[i + 1]) or (
                i == len(thres) - 1 and end < (2 ** key_bits[key])
            ):
                right_entries = len(range_to_tenary(thres[i], end)[0])
                start = thres[i - 1] if i > 0 else 0
                while start >= 0:
                    temp = range_to_tenary(start, end)
                    now_entries = len(temp[0]) + right_entries

                    if now_entries < min_entries:
                        min_entries = now_entries
                        best_start = start
                        best_end = end
                    if len(temp[0]) > 1 and temp[1][0] - temp[1][1] < 0:
                        start += temp[1][0] - temp[1][1]
                    else:
                        break

                if len(temp[0]) > 1 and temp[1][-1] - temp[1][-2] < 0:
                    end += temp[1][-2] - temp[1][-1]
                else:
                    break
            temp = range_to_tenary(thres[i], best_end)
            for j in range(len(temp[0])):
                feat_table.append(
                    [
                        priority,
                        temp[0][j],
                        int(get_mask(key_bits[key], temp[1][j]), 2),
                        int(
                            get_feature_table_range_mark(key_encode_bits[key], i + 1, len(thres)), 2
                        ),
                    ]
                )
                if pkts is not None:
                    feat_table[-1].append(pkts)
            priority += 1
            temp = range_to_tenary(best_start, best_end)

            for j in range(len(temp[0])):
                feat_table.append(
                    [
                        priority,
                        temp[0][j],
                        int(get_mask(key_bits[key], temp[1][j]), 2),
                        int(get_feature_table_range_mark(key_encode_bits[key], i, len(thres)), 2),
                    ]
                )
                if pkts is not None:
                    feat_table[-1].append(pkts)
            priority += 1

            sum1 += min_entries
        feat_table_datas[key] = feat_table
    return feat_table_datas


def get_rf_feature_thres(model, pkt_flow_feat):
    feat_dict = {}
    for key in pkt_flow_feat:
        feat_dict[key] = []
        for node in range(model.node_count):
            # Check if the node splits on the desired feature
            if model.feature[node] == key:
                feat_dict[key].append(int(model.threshold[node]) + 1)

    return feat_dict


def get_rf_trees_table_entries(model, keys, feat_dict, key_encode_bits, tree_num, pkts=None):
    tree_data = []
    tree_leaves = []  # Each row is a leaf node, recording that smallest threshold index in left subtree and smallest threshold index (negative) in right subtree on the path of that leaf node
    trees = []
    leaf_index = []
    leaf_info = []
    trees.append(len(tree_leaves))
    nodes = {}
    tree = model

    # Recursive function to build node structure and extract paths
    def traverse(node, path):
        nodes[node] = {}
        nodes[node]["path"] = [1000, 0] * len(keys)  # Initialize paths

        # If it's a leaf node
        if tree.children_left[node] == tree.children_right[node]:
            leaf_info.append(tree.value[node])
            leaf_index.append(node)
            nodes[node]["path"] = path.copy()
            tree_leaves.append(nodes[node]["path"])
            return

        # Non-leaf node: extract feature and threshold information
        feat_name = tree.feature[node]
        thre = tree.threshold[node]

        nodes[node]["info"] = [feat_name, thre]
        thre = int(float(thre)) + 1

        # Traverse left
        left_path = path.copy()
        left_path[keys.index(feat_name) * 2] = min(
            left_path[keys.index(feat_name) * 2], feat_dict[feat_name].index(int(thre)) + 1
        )
        traverse(tree.children_left[node], left_path)

        # Traverse right
        right_path = path.copy()
        right_path[keys.index(feat_name) * 2 + 1] = min(
            right_path[keys.index(feat_name) * 2 + 1], -feat_dict[feat_name].index(int(thre)) - 1
        )
        traverse(tree.children_right[node], right_path)

    # Start traversal from root node
    traverse(0, [1000, 0] * len(keys))

    # After traversal, 'nodes' will be filled with the tree structure, paths, and other information
    trees.append(len(tree_leaves))

    loop_val = []
    for i in range(len(trees))[:-1]:
        loop_val.append(range(trees[i], trees[i + 1]))
    for tup in product(*loop_val):
        flag = 0
        for f in range(len(keys)):  # Check for conflicting feature values
            a = 1000
            b = 1000
            for i in tup:
                a = min(tree_leaves[i][f * 2], a)
                b = min(tree_leaves[i][f * 2 + 1], b)
            if a + b <= 0:
                flag = 1
                break
        # Semantic conflict check can be added here
        if flag == 0:
            if pkts is None:
                tree_data.append([])  #
            else:
                tree_data.append([pkts])
            for f in range(len(keys)):
                a = 1000
                b = 1000
                for i in tup:
                    a = min(tree_leaves[i][f * 2], a)
                    b = min(tree_leaves[i][f * 2 + 1], b)
                key = keys[f]
                te = get_model_table_range_mark(key_encode_bits[key], a, b, len(feat_dict[key]))
                tree_data[-1].extend(
                    [
                        int(get_value_mask(te, key_encode_bits[key])[0], 2),
                        int(get_value_mask(te, key_encode_bits[key])[1], 2),
                    ]
                )  # The value and mask of each feature
            leaf_sum = leaf_info[tup[0]].copy()
            for i in tup[1:]:
                for j in range(len(leaf_sum)):
                    leaf_sum[j] += leaf_info[i][j]
            tree_data[-1].append(np.array(leaf_sum) / len(tup))  # classification probabilities list
    return tree_data


class CustomTreeModel:
    def __init__(self, tree, node_mask):
        """
        Initialize the custom tree model by filtering the nodes based on the node_mask.

        Args:
            tree: The original tree object from a DecisionTreeClassifier or DecisionTreeRegressor.
            node_mask: A boolean array where True indicates that the node should be included.
        """
        # Create a list of node indices based on the mask
        selected_nodes = [i for i, mask in enumerate(node_mask) if mask]

        # Create value-to-index mappings for children and features
        self.value_to_index = {node: idx for idx, node in enumerate(selected_nodes)}

        # Filter the tree arrays using the node_mask
        self.children_left = tree.children_left[selected_nodes]
        self.children_right = tree.children_right[selected_nodes]
        self.feature = tree.feature[selected_nodes]
        self.threshold = tree.threshold[selected_nodes]
        self.value = tree.value[selected_nodes]
        self.node_count = len(self.children_left)  # Number of nodes after filtering

    def get_value_from_shortened_array(self, original_value):
        """
        Access the corresponding index in the shortened array based on the original value.

        Args:
            original_value: The original node value you want to access.

        Returns:
            The index in the shortened arrays if the value exists, or None if it doesn't exist.
        """
        if original_value in self.value_to_index:
            idx = self.value_to_index[original_value]
            return {
                "children_left": self.children_left[idx],
                "children_right": self.children_right[idx],
                "feature": self.feature[idx],
                "threshold": self.threshold[idx],
                "value": self.value[idx],
            }
        else:
            return None

    def __repr__(self):
        return f"CustomTreeModel with {self.node_count} nodes"


def get_class_flow(orig_model, node_mask=None, exit_node_ids=None):
    model = CustomTreeModel(orig_model, node_mask)
    pkt_flow_feat = []
    feat_table_sum = 0

    # get the distinct features of the model
    pkt_flow_feat = get_distinct_flow_features(model)

    # calculate len of flow features where it is non-negative
    pkt_flow_feat = [x for x in pkt_flow_feat if x >= 0]
    pkt_flow_feat_bit = [32] * len(pkt_flow_feat)

    max_feat_thres = {}
    for i in range(len(pkt_flow_feat)):
        max_feat_thres[pkt_flow_feat[i]] = 0

    feat_dict = get_rf_feature_thres(model, pkt_flow_feat)

    for key in feat_dict.keys():
        # adding positive values to the max_feat_thres
        if max_feat_thres[key] < len(feat_dict[key]):
            max_feat_thres[key] = len(feat_dict[key])

    # max_feat_threshold
    pkt_flow_mark_bit = get_max_feat_threshold(max_feat_thres)
    feat_key_bits = {}
    range_mark_bits = {}

    for i in range(len(pkt_flow_feat)):
        feat_key_bits[pkt_flow_feat[i]] = pkt_flow_feat_bit[i]
        range_mark_bits[pkt_flow_feat[i]] = pkt_flow_mark_bit[i]

    feat_table_data_all = {}
    feat_table_len = {}
    for i in range(len(pkt_flow_feat)):
        feat_table_data_all[pkt_flow_feat[i]] = []
        feat_table_len[pkt_flow_feat[i]] = {}
        feat_table_len[pkt_flow_feat[i]]["num_entries"] = 0
    tree_data_all = []
    tree_table_len = 0

    tree_num = 1
    feat_table_datas = get_feature_table_entries(feat_dict, feat_key_bits, range_mark_bits)
    sum_e = 0

    for key in feat_table_datas.keys():
        sum_e += len(feat_table_datas[key])
        feat_table_len[key]["num_entries"] += len(feat_table_datas[key])
        feat_table_len[key]["size"] = feat_key_bits[key]

    tree_data = get_rf_trees_table_entries(
        orig_model, pkt_flow_feat, feat_dict, range_mark_bits, tree_num
    )

    for i in range(len(pkt_flow_feat)):
        feat_table_data_all[pkt_flow_feat[i]].extend(feat_table_datas[pkt_flow_feat[i]])
    tree_data_all.extend(tree_data)
    tree_table_len += len(tree_data_all)

    # Integrate next-subtree routing for non-leaf partitions

    num_exit_nodes = len(exit_node_ids) if exit_node_ids is not None else 0
    for i in range(len(tree_data_all)):
        entry = tree_data_all[i]

        if exit_node_ids is not None and i < num_exit_nodes:
            # Non-leaf partition → store both ID and class vector (for debugging or hybrid use)
            next_subtree_id = exit_node_ids[i]
            class_vector = entry[-1]
            entry[-1] = {"next_subtree_id": int(next_subtree_id), "class_probs": class_vector}
        else:
            # Leaf partition → keep the full class probability array
            entry[-1] = {"next_subtree_id": None, "class_probs": entry[-1]}

        tree_data_all[i] = entry

    return feat_table_data_all, tree_data_all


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
