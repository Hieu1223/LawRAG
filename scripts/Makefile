.PHONY: help count-all count-hinh-su

PYTHON := python
SCRIPT_DIR := ../src/analysis
COUNT_SCRIPT := $(SCRIPT_DIR)/count_noi_dung_vu_an.py

help:
	@echo "Available targets:"
	@echo "  count-all      - Count patterns in all files"
	@echo "  count-hinh-su  - Count patterns in hình sự (criminal) category only"

count-all:
	$(PYTHON) $(COUNT_SCRIPT)

count-hinh-su:
	$(PYTHON) $(COUNT_SCRIPT) --category hinh_su

count-%:
	$(PYTHON) $(COUNT_SCRIPT) --category $*