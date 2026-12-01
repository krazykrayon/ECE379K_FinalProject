CMAKE ?= cmake
IMAGE ?= data/boat1.jpg
THREADS ?= 8
LEVELS ?= 8
BACKEND ?= cuda
IMAGES ?= data/boat1.jpg data/boat2.jpg data/boat3.jpg
RUNS ?= 3
FEATURES ?= 1200
BUILD := build-$(BACKEND)

.PHONY: cpu cuda test gaussian_test data benchmark compare
cpu:
	@$(CMAKE) -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
	@$(CMAKE) --build build-cpu --parallel

cuda:
	@$(CMAKE) -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTITCH_CUDA=ON
	@$(CMAKE) --build build-cuda --parallel

test:
	@$(CMAKE) --build $(BUILD) --parallel
	@ctest --test-dir $(BUILD) --output-on-failure

gaussian_test:
	@./$(BUILD)/stitcher pyramid "$(IMAGE)" out/pyramid --backend $(BACKEND) --levels $(LEVELS) --threads $(THREADS)
	@python3 tools/open_image.py out/pyramid/overview.png

data:
	@python3 tools/fetch_data.py

benchmark:
	@python3 tools/benchmark.py ./$(BUILD)/stitcher --backend $(BACKEND) --threads $(THREADS)

compare:
	@python3 tools/compare_pipeline.py ./$(BUILD)/stitcher $(IMAGES) --threads $(THREADS) --runs $(RUNS) --levels $(LEVELS) --features $(FEATURES) $(if $(filter cpu,$(BACKEND)),--cpu-only,)
