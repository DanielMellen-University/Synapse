# Follow a Synapse training run

This guide follows the short [README quick start](../README.md#quick-start)
through the Rust source. It does not need a downloaded corpus, a GPU, or
a running server. See the [library examples](library.md) when adapting
these components to another model.

## Start at the CLI

The [train and sample entry points](../crates/synapse/src/main.rs) use
the same byte vocabulary. The CLI fixes the context at 32, width at 192,
and depth at three decoder blocks. Six heads give a width of 32 per
head. Model configuration is serialized with the checkpoint so the
inference path need not guess the parameter shapes.
