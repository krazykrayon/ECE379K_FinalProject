CMAKE ?= cmake
IMAGE ?= data/boat1.jpg
THREADS ?= 8
LEVELS ?= 8
BACKEND ?= cuda
IMAGES ?= data/boat1.jpg data/boat2.jpg data/boat3.jpg
UT_IMAGES := data/tower/preview/IMG_0298.png data/tower/preview/IMG_0297.png data/tower/preview/IMG_0299.png data/tower/preview/IMG_0300.png data/tower/preview/IMG_0302.png data/tower/preview/IMG_0305.png
STITCH_LEVELS ?= 6
RUNS ?= 3
FEATURES ?= 1200
SAMPLE ?= boat
WARP_OUT ?= out/warp-$(SAMPLE)
MAX_SIDE ?= 1600
ifeq ($(SAMPLE),ut)
WARP_IMAGES := $(UT_IMAGES)
else
WARP_IMAGES = $(IMAGES)
endif
SWEEP_THREADS ?= 1 2 4 8 12 16 22 32
BUILD := build-$(BACKEND)

.PHONY: cpu cuda test gaussian_test data benchmark compare thread_sweep warp_test boat ut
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

compare: THREADS = 12
compare:
	@python3 tools/compare_pipeline.py ./$(BUILD)/stitcher $(IMAGES) --threads $(THREADS) --runs $(RUNS) --levels $(LEVELS) --features $(FEATURES) $(if $(filter cpu,$(BACKEND)),--cpu-only,)

thread_sweep:
	@python3 tools/sweep_threads.py ./$(BUILD)/stitcher $(IMAGES) --threads $(SWEEP_THREADS) --runs $(RUNS) --levels $(LEVELS) --features $(FEATURES) $(if $(filter cpu,$(BACKEND)),--cpu-only,)

warp_test: THREADS = 12
warp_test: FEATURES = 1800
warp_test:
	@./$(BUILD)/stitcher warp "$(WARP_OUT)" $(WARP_IMAGES) --backend $(BACKEND) --threads $(THREADS) --features $(FEATURES) --max-side $(MAX_SIDE)
	@python3 tools/open_image.py "$(WARP_OUT)/overview.png"

boat ut: THREADS = 12
boat: DEMO_IMAGES = $(IMAGES)
boat: FEATURES = 1200
ut: DEMO_IMAGES = $(UT_IMAGES)
ut: FEATURES = 1800
boat ut:
	@echo "Stitching $@ ($(BACKEND), $(THREADS) CPU workers)..."
	@./$(BUILD)/stitcher stitch "out/demo-$@/stitched.png" $(DEMO_IMAGES) --backend $(BACKEND) --threads $(THREADS) --features $(FEATURES) --levels $(STITCH_LEVELS) --report "out/demo-$@/stitch.json"
	@python3 tools/open_image.py "out/demo-$@/stitched.png"
