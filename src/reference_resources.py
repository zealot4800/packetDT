"""Artifact resource formulas; see ARCHITECTURE_AUDIT.md."""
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


import math
from functools import lru_cache


def calculate_allocated_tcam_entries(num_tcam_entries, width_per_key, entry_width_per_block=44):
    """
    Calculate the number of TCAM entries allocated per key based on the number of TCAM entries and keys.

    Args:
    - num_tcam_entries (int): The total number of TCAM entries.
    - width_per_key (int): The width of each key in bits.
    - entry_width_per_block (int): The width of each TCAM entry in bits (default is 44).
    """

    num_tcam_entries = math.ceil(num_tcam_entries / 512) * 512
    total_width = width_per_key
    num_tcam_entries_per_key = num_tcam_entries * (math.ceil(total_width / entry_width_per_block))
    return num_tcam_entries_per_key


def tcam_entries_to_stages(
    num_tcam_entries,
    width_per_key=32,
    entry_width_per_block=44,
    num_entries_per_block=512,
    num_blocks_per_mau=24,
):
    """
    Calculate the number of TCAM stages used based on the number of TCAM entries and keys.

    Args:
    - num_tcam_entries (int): The total number of TCAM entries.
    - num_keys (int): The total number of keys to be stored in the TCAM.
    - width_per_key (list): The width of each key in bits (default is [8,16,8,8,4,16,16]).
    - entry_width_per_block (int): The width of each TCAM entry in bits (default is 44).
    - num_entries_per_block (int): The number of entries per TCAM block (default is 512).
    - num_blocks_per_mau (int): The number of blocks per memory access unit (default is 24).
    - num_stages (int): The number of TCAM stages (default is 12).

    Returns:
    - int: The number of TCAM stages required for the model table.
    """

    num_tcam_entries = math.ceil(num_tcam_entries / 512) * 512
    total_width = width_per_key

    # Calculate the total number of keys that can be stored in one stage
    max_entires_per_stage = num_entries_per_block * num_blocks_per_mau

    # take the mod of the total number of entries and the max entries per stage
    max_entires_per_stage_per_key = max_entires_per_stage / math.ceil(
        total_width / entry_width_per_block
    )
    # Calculate the number of stages required to handle all the keys
    required_stages = math.ceil(num_tcam_entries / max_entires_per_stage_per_key)

    # Ensure that at least one stage is used, even if the number of keys is small
    return max(required_stages, 1)


def stages_to_registers(num_features, remaining_stages, feature_width=32):
    FEATURE_WIDTH = feature_width
    MAX_32BIT_SLOTS_PER_STAGE = 128 * 1024  # two full registers 94208 * 2
    MEMORY_BLOCKS_PER_STAGE = 80 - 32  # number of SRAM memory blocks available per stage
    TOTAL_SRAM_PER_MAU = MAX_32BIT_SLOTS_PER_STAGE * MEMORY_BLOCKS_PER_STAGE / FEATURE_WIDTH

    full_stages = remaining_stages // num_features
    partial_stages = remaining_stages % num_features

    full_stage_flows = TOTAL_SRAM_PER_MAU * full_stages
    partial_stage_flows = 0
    if partial_stages > 0 and num_features / partial_stages <= 4:
        partial_stage_flows += (
            TOTAL_SRAM_PER_MAU * 1 / (math.floor(4 * partial_stages / num_features))
        )

    if full_stage_flows + partial_stage_flows < 0:
        return 0

    return full_stage_flows + partial_stage_flows


@lru_cache(maxsize=64)
def get_leo_tcam_entries(tree_depth: int) -> tuple[int, int, int]:
    """Select one consistent static LEO layout under the artifact's key limit.

    The upstream implementation mixed the best layout's layer count with the
    final enumerated layout's entries. Here all returned values belong to the
    same layout. This corrects the artifact estimator, not a hardware compiler.
    """
    if tree_depth < 1:
        raise ValueError("LEO depth must be positive")
    # outkeys + 1 <= 8 permits at most three tree levels per ALU layer.
    layer_count = math.ceil(tree_depth / 3)
    candidates = []

    def visit(remaining, levels):
        slots = layer_count - len(levels)
        if not slots:
            if remaining:
                return
            nodes = tuple((1 << level) - 1 for level in levels)
            previous = 1
            entries = 0
            for i in range(len(nodes) + 1):
                combinations = nodes[i - 1] + 1 if i else 1
                size = combinations * previous
                entries += size * (nodes[i] if i < len(nodes) else 1)
                previous *= combinations
            outkeys = (max(nodes) + 1) // 2
            candidates.append((entries, outkeys, nodes))
            return
        for level in range(1, 4):
            if slots - 1 <= remaining - level <= 3 * (slots - 1):
                visit(remaining - level, levels + (level,))

    visit(tree_depth, ())
    entries, outkeys, _ = min(candidates)
    return layer_count + 1, entries, outkeys


def get_leo_capacity(tree_depth: int, features: int) -> tuple[int, int]:
    """Return allocated TCAM entries and estimated static Tofino1 capacity."""
    if features < 1:
        raise ValueError("LEO requires at least one feature slot")
    layers, entries, outkeys = get_leo_tcam_entries(tree_depth)
    width = 16 + 32 * outkeys
    allocated = calculate_allocated_tcam_entries(entries, width)
    stages = max(tcam_entries_to_stages(allocated, width), layers)
    return allocated, int(stages_to_registers(features, 12 - stages))
