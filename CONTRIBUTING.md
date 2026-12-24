# Contributing

Thanks for helping! Bug reports, benchmark numbers from GPUs we don't have and pull requests are all welcome.

- **Questions and ideas:** [Discussions](https://github.com/Mechres/ocak/discussions). For a larger change, please ask
  there or in an issue first, so nobody does the same work twice.
- **Bugs:** [Issues](https://github.com/Mechres/ocak/issues), with your `ocak hw` and `ocak --version` output.
- **Security problems:** privately, see [SECURITY.md](SECURITY.md).

## Pull requests

[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) covers the build requirements and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
the crates. Small, single-purpose pull requests are the easiest to review. CI runs these checks, so please run them
before pushing:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -A clippy::too_many_arguments \
  -A clippy::needless_range_loop -A clippy::type_complexity -D warnings
RUSTFLAGS="-D warnings" cargo check --workspace --no-default-features
cargo test --workspace --exclude ocak-vk --exclude ocak-server
cargo test -p ocak-vk --lib -- shader_limits
cargo test -p ocak-server --lib loopback
```

CI has no GPU. For changes to shaders, executors or the KV cache, also run `cargo test -p ocak-vk --lib` and try a
model that uses the changed path. Then say in the pull request:

- your GPU, driver and OS, and which model and quantization you ran
- for speed changes, the numbers before and after (`ocak bench`, GPU otherwise idle)
- what you could not test: that is fine, we can run it on other hardware

Vulkan is the main backend and HIP is experimental: HIP changes should fall back to Vulkan when they cannot run.

Contributions are licensed under the [MIT license](LICENSE).
