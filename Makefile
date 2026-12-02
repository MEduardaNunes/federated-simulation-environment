GPU_IDS ?= 1
GPU_COUNT ?= 1
COMPLETE_ROUNDS ?= 200
RUN_CONFIG ?= num-server-rounds=$(COMPLETE_ROUNDS)

.PHONY: tests search-hyperparameters

run:
	flwr run . --stream

run-simple:
	CUDA_VISIBLE_DEVICES=$(GPU_IDS) flwr run . --stream \
	--run-config="num-server-rounds=10" \
    --federation-config="num-supernodes=100 init-args-num-cpus=4 init-args-num-gpus=$(GPU_COUNT) client-resources-num-cpus=2 client-resources-num-gpus=0.5"

run-complete:
	CUDA_VISIBLE_DEVICES=$(GPU_IDS) flwr run . --stream \
    --run-config='$(RUN_CONFIG)' \
    --federation-config="num-supernodes=100 init-args-num-cpus=4 init-args-num-gpus=$(GPU_COUNT) client-resources-num-cpus=1 client-resources-num-gpus=0.5"

clean-data:
	rm -r data/*

clean-results:
	rm -r results/*

install-dependences:
	pip install -e .

tests:
	python3 -m unittest discover -s tests -p "test_*.py" -v

search-hyperparameters:
	python3 scripts/search_agent_hyperparameters.py --rounds $(if $(ROUNDS),$(ROUNDS),$(COMPLETE_ROUNDS))
