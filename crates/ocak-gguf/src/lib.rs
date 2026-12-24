//! Zero-copy GGUF reader, quantization reference math, `.digest` and preset parsing.
pub mod catalog;
pub mod digest;
pub mod gguf;
pub mod iq_tables;
pub mod preset;
pub mod quant;
pub mod shrink;
pub use gguf::MAX_HEADER_BYTES;
pub use gguf::{model_files, read_header, split_name, ArrayValue, GgufError, GgufFile, HeaderPart, TensorInfo, Value};
pub use quant::GgmlType;
