//! Native streaming operations.
//!
//! The first operation is the camera-driven quadtree cut: pick which nodes of a
//! heightfield tree tile the view. It is pure selection over a tree the caller
//! supplies, with no knowledge of a data source, a file format or a game.

pub mod cut;
pub mod coverage;
