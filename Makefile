PYTHON ?= python3
SHELLCHECK ?= shellcheck
WRAPPERS := $(wildcard bin/*.sh)
PY_SRCS := $(wildcard src/tfspark_suite/*.py tools/*.py)

.PHONY: check test compile lint verify clean wrappers

check: test compile lint verify

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

compile:
	$(PYTHON) -m compileall -q src tests tools

lint:
	$(SHELLCHECK) $(filter %.sh,$(WRAPPERS))

verify:
	./bin/tfspark verify --json
	./bin/modelctl list >/dev/null
	./bin/modelctl verify qwen38-flash-next/tensorfold-current >/dev/null
	./bin/modelctl verify qwen38-27b/tensorfold-current >/dev/null
	./bin/tfconvert support >/dev/null
	./bin/tfstream list >/dev/null
	./bin/tfstream verify-patch >/dev/null

wrappers:
	$(PYTHON) tools/generate_wrappers.py

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
