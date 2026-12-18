# Build the alioth CLI and, on macOS, ad-hoc sign it with the entitlements
# Hypervisor.framework and vmnet need. Cargo has no post-build hook, so the
# signing step lives here.
#
#   make              release build with swap-disk, signed
#   make PROFILE=dev  debug build (target/debug/alioth)
#   make FEATURES=    build without swap-disk

PROFILE  ?= release
FEATURES ?= swap-disk

TARGET_DIR := $(if $(filter dev,$(PROFILE)),target/debug,target/$(PROFILE))
BIN        := $(TARGET_DIR)/alioth
ENTITLEMENTS := alioth-cli/cli.entitlements

CARGO_FLAGS := --profile $(PROFILE) -p alioth-cli
ifneq ($(strip $(FEATURES)),)
CARGO_FLAGS += --features $(FEATURES)
endif

UNAME_S := $(shell uname -s)

# block-swap-sys finds OpenSSL and lz4 via pkg-config, falling back to bare
# -l flags. Without pkg-config, point the compiler and linker at Homebrew.
ifeq ($(UNAME_S),Darwin)
BREW_PREFIX ?= $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
OPENSSL     ?= $(BREW_PREFIX)/opt/openssl@3
LZ4         ?= $(BREW_PREFIX)/opt/lz4
export CPATH := $(OPENSSL)/include:$(LZ4)/include$(if $(CPATH),:$(CPATH))
export LIBRARY_PATH := $(OPENSSL)/lib:$(LZ4)/lib$(if $(LIBRARY_PATH),:$(LIBRARY_PATH))
endif

.PHONY: all build sign clean

all: sign

build:
	cargo build $(CARGO_FLAGS)

sign: build
ifeq ($(UNAME_S),Darwin)
	codesign -s - --entitlements $(ENTITLEMENTS) --force $(BIN)
endif

clean:
	cargo clean
