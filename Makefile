CONTAINER ?= $(shell command -v docker 2>/dev/null || command -v podman 2>/dev/null)

.PHONY: test example appliance appliance-test test-linux appliance-amd64 clean

test:
	@tests/run_tests.sh

example:
	@bin/cumock run examples/saxpy.cu

appliance:
	$(CONTAINER) build -f appliance/Dockerfile -t cuda-mock-appliance .

appliance-test:
	$(CONTAINER) run --rm cuda-mock-appliance /opt/cumock/tests/run.sh

# Native suite inside a Linux container (any host with docker/podman).
test-linux:
	$(CONTAINER) run --rm -v "$(PWD)":/src -w /src docker.io/library/gcc:13 \
	  bash -c "apt-get update -qq >/dev/null && apt-get install -y -qq python3 >/dev/null; \
	           CUMOCK_CXX=g++ tests/run_tests.sh"

# x86_64 appliance from an arm64 host: rustc can't run under qemu-user, so
# cross-compile the interpreter first, then build with the prebuilt variant.
appliance-amd64:
	cd appliance/ptxrt && cargo build --release --target x86_64-unknown-linux-gnu \
	  && mkdir -p prebuilt/amd64 \
	  && cp target/x86_64-unknown-linux-gnu/release/libptxrt.a prebuilt/amd64/
	$(CONTAINER) build --platform linux/amd64 -f appliance/Dockerfile.prebuilt \
	  --build-arg PTXRT_ARCH=amd64 -t cuda-mock-appliance-amd64 .

clean:
	rm -rf tests/build
