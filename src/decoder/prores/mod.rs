//! Progressive Apple ProRes (SMPTE RDD 36:2022), decoded with Vulkan compute.

mod parser;

use thiserror::Error;

/// Frame syntax errors detected before submission or during bounded GPU entropy decoding.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProResError {
    #[error("expected an icpf ProRes frame (RAW is unsupported)")]
    Identifier,
    #[error("unsupported ProRes bitstream version {0}")]
    Version(u8),
    #[error("unsupported ProRes interlace mode {0}")]
    Interlace(u8),
    #[error("unsupported ProRes chroma format {0}")]
    Chroma(u8),
    #[error("unsupported ProRes alpha channel type or version combination {0}")]
    Alpha(u8),
    #[error("invalid ProRes dimensions or frame size")]
    Size,
    #[error("invalid ProRes {0}")]
    Syntax(&'static str),
    #[error("invalid ProRes entropy data in slice {slice}, component {plane}")]
    Entropy { slice: u32, plane: u32 },
}
