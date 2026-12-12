# Sign on a trusted machine. The base and key can be selected explicitly.
CONSTITUTION_BASE ?= origin/main
CONSTITUTION_KEY ?= $(HOME)/.local/share/manifoldx-constitution/maintainer.key
.PHONY: constitution constitution-test constitution-check
constitution:
	python3 -I scripts/constitution/gate.py sign --base "$$(git rev-parse '$(CONSTITUTION_BASE)^{commit}')" --key "$(CONSTITUTION_KEY)"

constitution-test:
	python3 -m unittest discover -s scripts/constitution -p 'test_*.py'

constitution-check:
	python3 -I scripts/constitution/gate.py authority --base "$$(git rev-parse '$(CONSTITUTION_BASE)^{commit}')" --head "$$(git rev-parse HEAD)" --maintainer "$(CONSTITUTION_SIGNERS)"
