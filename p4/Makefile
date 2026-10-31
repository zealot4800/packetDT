ROOT := $(abspath ..)
BUILD_DIR ?= $(ROOT)/p4/build
TOFINO_BUILD_DIR ?= $(BUILD_DIR)/tofino
TOFINO2_BUILD_DIR ?= $(BUILD_DIR)/tofino2
MODEL ?= $(ROOT)/results/CIC-IDS-2018/packetdt/model_p4.pkl
PYTHON ?= $(if $(wildcard $(ROOT)/.venv/bin/python),$(ROOT)/.venv/bin/python,python3)
P4C_BMV2 ?= p4c-bm2-ss
BF_P4C ?= p4c
BF_P4C_FLAGS ?=
VITIS_P4C ?= p4c-vitisnet
VITIS_ROOT ?= /opt/Xilinx/Vivado/2024.2
VITIS_P4_INCLUDE ?= $(VITIS_ROOT)/data/ip/xilinx/vitis_net_p4_v2_2/include/p4
VITIS_COMPAT_LIB ?= /opt/Xilinx/Model_Composer/2024.2/lib/lnx64.o/Ubuntu
VITIS_LICENSE ?= /opt/Xilinx/licenses/Xilinx_P4_2025_2.lic

.PHONY: generate bmv2 tofino tofino2 xilinx

generate:
	PYTHONPATH=$(ROOT)/src $(PYTHON) $(ROOT)/p4/tools/generate_packetdt.py $(MODEL) \
		--output-dir $(ROOT)/p4/common

bmv2: generate
	mkdir -p $(BUILD_DIR)/bmv2
	env -u LD_LIBRARY_PATH $(P4C_BMV2) --std p4-16 -I $(ROOT)/p4/bmv2 -I $(ROOT)/p4/common \
		-o $(BUILD_DIR)/bmv2/packetdt.json $(ROOT)/p4/bmv2/packetdt.p4

tofino: generate
	mkdir -p $(TOFINO_BUILD_DIR)
	env -u LD_LIBRARY_PATH $(BF_P4C) $(BF_P4C_FLAGS) --std p4-16 --target tofino --arch tna \
		--bf-rt-schema $(TOFINO_BUILD_DIR)/bf-rt.json \
		-I $(ROOT)/p4/tofino -I $(ROOT)/p4/common \
		-o $(TOFINO_BUILD_DIR) $(ROOT)/p4/tofino/packetdt.p4

tofino2: generate
	mkdir -p $(TOFINO2_BUILD_DIR)
	env -u LD_LIBRARY_PATH $(BF_P4C) $(BF_P4C_FLAGS) --std p4-16 --target tofino2 --arch t2na \
		--bf-rt-schema $(TOFINO2_BUILD_DIR)/bf-rt.json \
		-I $(ROOT)/p4/tofino -I $(ROOT)/p4/common \
		-o $(TOFINO2_BUILD_DIR) $(ROOT)/p4/tofino/packetdt.p4

xilinx: generate
	mkdir -p $(BUILD_DIR)/xilinx
	PYTHONPATH=$(ROOT)/src $(PYTHON) $(ROOT)/p4/tools/xilinx/generate_packetdt_rtl.py \
		$(MODEL) $(BUILD_DIR)/xilinx/packetdt_model.svh
	env -u LD_LIBRARY_PATH LD_LIBRARY_PATH=$(VITIS_COMPAT_LIB):$(VITIS_ROOT)/lib/lnx64.o \
		XILINXD_LICENSE_FILE=$(VITIS_LICENSE) $(VITIS_P4C) \
		-I $(VITIS_P4_INCLUDE) \
		$(ROOT)/p4/xilinx/packetdt.p4 -o $(BUILD_DIR)/xilinx/packetdt.json
