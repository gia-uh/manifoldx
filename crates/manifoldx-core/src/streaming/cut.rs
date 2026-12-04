//! Selection of the candidate quadtree cut for a camera.
//!
//! A streamed heightfield is a quadtree of square nodes: node `(L, a, b)` covers
//! `2^L` level-0 cells starting at `(a * 2^L, b * 2^L)`, and the root is
//! `(levels, 0, 0)`. The candidate nodes form a *cut*: they cover the
//! existing tree, with each terminal node under exactly one cut node. This module decides that cut with
//! the same two rules and the same hysteresis the Python streamer uses
//! (`manifoldx.streaming.QuadStreamer._select`):
//!
//! - a node splits into its existing children while its error seen from the
//!   camera, `error * focal / distance`, is above `tau` pixels and the node
//!   is within the far plane;
//! - all existing siblings merge into their parent once the parent's error is at
//!   or below `tau / merge` pixels.
//!
//! The gap between `tau` and `tau / merge` is the hysteresis: a camera that
//! hovers does not make nodes blink. The tree is data (`exists` sets per level
//! and one error per level), so nothing here knows about Cuba, OSM, a DEM or a
//! file format. `Selector` owns the cut and the pass bookkeeping, exactly as
//! the Python streamer does, so a caller can drive both over the same cameras
//! and compare the node keys.
//!
//! `Selector::select` refines to a fixed point in one call. `select_budgeted`
//! spreads a pass over frames the way the Python streamer's `refine_ms` does:
//! it checks at least [`MIN_CHECKS_PER_CALL`] nodes, stops when the budget is
//! spent, and carries the rest of the queue to the next call. The first call is
//! always unbudgeted, matching the Python streamer's first frame.
//!
//! This is selection only. Building nodes, planning the drawn set while
//! replacements are missing, uploading, crossfading and retiring are separate
//! operations and stay on the Python side for now.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

/// A budgeted call always checks this many nodes before it may stop, so a
/// frame with an exhausted budget still makes progress.
pub const MIN_CHECKS_PER_CALL: usize = 16;

/// One quadtree node: level `L`, column `a`, row `b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Node {
    pub level: u32,
    pub a: u32,
    pub b: u32,
}

impl Node {
    pub const fn new(level: u32, a: u32, b: u32) -> Self {
        Self { level, a, b }
    }

    /// The classic `(L, a, b)` tuple a Python caller compares against.
    pub const fn tuple(self) -> (u32, u32, u32) {
        (self.level, self.a, self.b)
    }
}

/// A camera position and the projection the screen-error test reads.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// World x of the camera.
    pub x: f64,
    /// World z of the camera.
    pub z: f64,
    /// Camera height above the ground plane, in metres.
    pub height: f64,
    /// Vertical field of view, in degrees.
    pub fov: f64,
    /// Far plane, in metres. A node beyond it is never split, but stays in the cut.
    pub far: f64,
    /// Viewport height in pixels, which turns radians into pixels.
    pub viewport: f64,
}

/// The two thresholds of the split/merge rule.
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    /// Screen error, in pixels, above which a node splits.
    pub tau: f64,
    /// A parent merges only below `tau / merge`; the gap is the hysteresis.
    pub merge: f64,
}

/// An immutable tree: its geometry and which nodes hold anything.
#[derive(Clone, Debug)]
pub struct Tree {
    levels: u32,
    cell: f64,
    origin: [i64; 2],
    exists: Vec<Vec<u64>>,
    error: Vec<f64>,
}

fn key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

impl Tree {
    /// Build a tree from its per-level existing-node keys and per-level error.
    ///
    /// `exists[level]` holds `(a << 32) | b` for every node of that level that
    /// holds anything, in any order; `error[level]` is that level's geometric
    /// error in metres. The root is `(levels, 0, 0)`. Levels above 31 are
    /// refused because a node key packs `a` and `b` into one `u64`.
    pub fn new(
        levels: u32,
        cell: f64,
        origin: [i64; 2],
        exists: Vec<Vec<u64>>,
        error: Vec<f64>,
    ) -> Result<Self, String> {
        if levels > 31 {
            return Err("a cut tree supports at most 31 levels".into());
        }
        if !cell.is_finite() || cell <= 0.0 {
            return Err("cell size must be finite and positive".into());
        }
        let span = 1i64 << levels;
        if !(span as f64 * cell).is_finite()
            || origin.iter().any(|offset| {
                offset.checked_add(span).is_none_or(|end| {
                    !(*offset as f64 * cell).is_finite() || !(end as f64 * cell).is_finite()
                })
            })
        {
            return Err("tree bounds exceed the supported coordinate range".into());
        }
        if exists.len() != levels as usize + 1 {
            return Err(format!(
                "expected {} existence levels, got {}",
                levels + 1,
                exists.len()
            ));
        }
        if error.len() != levels as usize + 1 {
            return Err(format!(
                "expected {} errors, got {}",
                levels + 1,
                error.len()
            ));
        }
        if error.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err("errors must be finite and non-negative".into());
        }
        let mut levels_of_keys = Vec::with_capacity(exists.len());
        for (level, keys) in exists.into_iter().enumerate() {
            let bound = 1u64 << (levels as usize - level);
            let mut keys = keys;
            for packed in &keys {
                if (*packed >> 32) >= bound || (*packed & 0xffff_ffff) >= bound {
                    return Err(format!("node key {packed} is outside level {level}"));
                }
            }
            keys.sort_unstable();
            keys.dedup();
            levels_of_keys.push(keys);
        }
        Ok(Self {
            levels,
            cell,
            origin,
            exists: levels_of_keys,
            error,
        })
    }

    /// An empty tree, for callers that discover they have nothing to draw.
    pub fn empty() -> Self {
        Tree {
            levels: 0,
            cell: 1.0,
            origin: [0, 0],
            exists: vec![Vec::new()],
            error: vec![0.0],
        }
    }

    pub fn levels(&self) -> u32 {
        self.levels
    }

    pub fn error(&self, level: u32) -> f64 {
        self.error[level as usize]
    }

    /// Whether node `(level, a, b)` holds anything.
    pub fn exists(&self, node: Node) -> bool {
        self.exists[node.level as usize]
            .binary_search(&key(node.a, node.b))
            .is_ok()
    }

    /// The node's existing children, in the Python streamer's order:
    /// `(0,0), (0,1), (1,0), (1,1)` with the first coordinate on `a`.
    pub fn children(&self, node: Node) -> Vec<Node> {
        if node.level == 0 {
            return Vec::new();
        }
        let level = node.level - 1;
        let mut children = Vec::with_capacity(4);
        for da in 0..2 {
            for db in 0..2 {
                let child = Node::new(level, 2 * node.a + da, 2 * node.b + db);
                if self.exists(child) {
                    children.push(child);
                }
            }
        }
        children
    }

    /// The node's square as `(x0, z0, side)`, in world metres.
    pub fn bounds(&self, node: Node) -> (f64, f64, f64) {
        let span = 1i64 << node.level;
        let x0 = ((self.origin[0] + node.a as i64 * span) as f64) * self.cell;
        let z0 = ((self.origin[1] + node.b as i64 * span) as f64) * self.cell;
        (x0, z0, span as f64 * self.cell)
    }

    /// Distance from the camera to the closest point of the node's square, at
    /// least a millimetre so the screen-error division stays finite.
    pub fn distance(&self, node: Node, camera: &Camera) -> f64 {
        let (x0, z0, side) = self.bounds(node);
        let dx = (x0 - camera.x).max(0.0).max(camera.x - (x0 + side));
        let dz = (z0 - camera.z).max(0.0).max(camera.z - (z0 + side));
        (dx * dx + dz * dz + camera.height * camera.height)
            .sqrt()
            .max(1e-3)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PassAt {
    x: f64,
    z: f64,
    height: f64,
    fov: f64,
    far: f64,
    viewport: f64,
    tau: f64,
}

impl PassAt {
    fn of(camera: &Camera, rules: &Rules) -> Self {
        Self {
            x: camera.x,
            z: camera.z,
            height: camera.height,
            fov: camera.fov,
            far: camera.far,
            viewport: camera.viewport,
            tau: rules.tau,
        }
    }

    fn projection_changed(&self, other: &Self) -> bool {
        self.fov != other.fov
            || self.far != other.far
            || self.viewport != other.viewport
            || self.tau != other.tau
    }
}

/// The cut and the bookkeeping of one refinement pass across frames.
///
/// `Selector` is what a streamer keeps: the current cut, the camera the last
/// pass started at, and whether a pass is in progress. A caller that wants the
/// whole answer for one camera calls `select` once; a caller that spreads the
/// work over frames (the future budgeted path) can call it every frame.
#[derive(Clone, Debug)]
pub struct Selector {
    tree: Tree,
    cut: BTreeSet<Node>,
    queue: Vec<Node>,
    pass_at: Option<PassAt>,
    pass_started: bool,
    pass_quiet: bool,
    move_distance: f64,
    last_nanos: u64,
    last_checked: usize,
    budget_exhausted: bool,
}

impl Selector {
    /// A selector over `tree`. A camera must move `move_distance` metres, or
    /// change its fov, far plane, viewport or tau, before a settled cut is
    /// checked again; the Python streamer defaults this to an eighth of a cell.
    pub fn new(tree: Tree, move_distance: f64) -> Self {
        let mut cut = BTreeSet::new();
        let root = Node::new(tree.levels, 0, 0);
        if tree.exists(root) {
            cut.insert(root);
        }
        Self {
            tree,
            cut,
            queue: Vec::new(),
            pass_at: None,
            pass_started: false,
            pass_quiet: true,
            move_distance,
            last_nanos: 0,
            last_checked: 0,
            budget_exhausted: false,
        }
    }

    pub fn tree(&self) -> &Tree {
        &self.tree
    }

    /// The current cut, in `(level, a, b)` order.
    pub fn cut(&self) -> &BTreeSet<Node> {
        &self.cut
    }

    /// Wall-clock nanoseconds the last `select` spent in the refinement loop,
    /// excluding any conversion the caller does around it.
    pub fn last_nanos(&self) -> u64 {
        self.last_nanos
    }

    /// Whether the last call left a pass unfinished. A selector with no
    /// budget always finishes its passes, but an empty tree starts one and
    /// leaves it marked, exactly as the Python selector does.
    pub fn pass_started(&self) -> bool {
        self.pass_started
    }

    /// Nodes the last call checked.
    pub fn last_checked(&self) -> usize {
        self.last_checked
    }

    /// Whether the last call stopped because its budget ran out, rather than
    /// because the pass finished or the camera had not moved.
    pub fn budget_exhausted(&self) -> bool {
        self.budget_exhausted
    }

    /// Move the camera and refine the cut to a fixed point.
    /// Callers must supply a finite camera, positive tau and merge >= 1.
    ///
    /// This is the unbudgeted answer: every pass runs until it changes
    /// nothing. Use [`Selector::select_budgeted`] to spread a pass over frames.
    pub fn select(&mut self, camera: Camera, rules: Rules) -> &BTreeSet<Node> {
        self.select_budgeted(camera, rules, None)
    }

    /// Move the camera and refine the cut, stopping after `budget_ns` of work.
    ///
    /// The first call of a selector's life is always unbudgeted, exactly as
    /// the Python streamer refines its first frame to the end. After that, a
    /// call checks at least [`MIN_CHECKS_PER_CALL`] nodes before it may stop, so
    /// a zero budget still advances the pass; the rest of the queue is carried
    /// to the next call. `None` refines every pass to a fixed point.
    pub fn select_budgeted(
        &mut self,
        camera: Camera,
        rules: Rules,
        budget_ns: Option<u64>,
    ) -> &BTreeSet<Node> {
        assert!(rules.merge >= 1.0, "merge must be at least one");
        let started = Instant::now();
        let first = self.pass_at.is_none();
        let budget = budget_ns.filter(|_| !first).map(Duration::from_nanos);
        let focal = camera.viewport / (2.0 * (camera.fov.to_radians() / 2.0).tan());
        let here = PassAt::of(&camera, &rules);
        let mut checked = 0usize;
        self.budget_exhausted = false;
        loop {
            if self.queue.is_empty() {
                if self.pass_quiet && self.pass_started {
                    self.pass_started = false;
                    break;
                }
                if !self.pass_started && !self.moved(&here) {
                    break;
                }
                self.pass_at = Some(here);
                let mut pass: Vec<Node> = self.cut.iter().copied().collect();
                pass.sort_by(|left, right| {
                    self.tree
                        .distance(*right, &camera)
                        .partial_cmp(&self.tree.distance(*left, &camera))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                self.queue = pass;
                self.pass_quiet = true;
                self.pass_started = true;
                if self.queue.is_empty() {
                    break;
                }
            }
            if let Some(budget) = budget {
                if checked >= MIN_CHECKS_PER_CALL && started.elapsed() >= budget {
                    self.budget_exhausted = true;
                    break;
                }
            }
            let node = self.queue.pop().expect("a non-empty pass queue");
            self.check(node, &camera, focal, &rules);
            checked += 1;
        }
        self.last_checked = checked;
        self.last_nanos = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        &self.cut
    }

    fn moved(&self, here: &PassAt) -> bool {
        let Some(before) = self.pass_at else {
            return true;
        };
        if before.projection_changed(here) {
            return true;
        }
        let dx = before.x - here.x;
        let dz = before.z - here.z;
        let dy = before.height - here.height;
        dx.hypot(dy).hypot(dz) >= self.move_distance
    }

    fn check(&mut self, node: Node, camera: &Camera, focal: f64, rules: &Rules) {
        if !self.cut.contains(&node) {
            return;
        }
        let distance = self.tree.distance(node, camera);
        let children = self.tree.children(node);
        if !children.is_empty()
            && distance <= camera.far
            && self.tree.error(node.level) * focal / distance > rules.tau
        {
            self.cut.remove(&node);
            self.cut.extend(children.iter().copied());
            let mut ordered = children;
            ordered.sort_by(|left, right| {
                self.tree
                    .distance(*right, camera)
                    .partial_cmp(&self.tree.distance(*left, camera))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            self.queue.extend(ordered);
            self.pass_quiet = false;
            return;
        }
        if node.level >= self.tree.levels {
            return;
        }
        let parent = Node::new(node.level + 1, node.a >> 1, node.b >> 1);
        let siblings = self.tree.children(parent);
        if siblings.iter().all(|sibling| self.cut.contains(sibling))
            && self.tree.error(parent.level) * focal / self.tree.distance(parent, camera)
                <= rules.tau / rules.merge
        {
            for sibling in &siblings {
                self.cut.remove(sibling);
            }
            self.cut.insert(parent);
            self.queue.push(parent);
            self.pass_quiet = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full tree of `levels`, each level with `error = base * 2^level`.
    fn full(levels: u32, cell: f64, base: f64) -> Tree {
        let exists = (0..=levels)
            .map(|level| {
                let nodes = 1u64 << (levels - level);
                let mut keys = Vec::new();
                for a in 0..nodes {
                    for b in 0..nodes {
                        keys.push(key(a as u32, b as u32));
                    }
                }
                keys
            })
            .collect();
        let error = (0..=levels)
            .map(|level| base * (1u64 << level) as f64)
            .collect();
        Tree::new(levels, cell, [0, 0], exists, error).unwrap()
    }

    fn covers(tree: &Tree, cut: &BTreeSet<Node>) -> bool {
        let side = 1i64 << tree.levels;
        let mut covered = vec![0u8; (side * side) as usize];
        for node in cut {
            let span = 1i64 << node.level;
            for a in 0..span {
                for b in 0..span {
                    let i = (node.a as i64 * span + a) as usize;
                    let j = (node.b as i64 * span + b) as usize;
                    covered[i * side as usize + j] += 1;
                }
            }
        }
        covered.iter().all(|count| *count == 1)
    }

    fn settles(tree: &Tree, cut: &BTreeSet<Node>, camera: &Camera, rules: &Rules) -> bool {
        let focal = camera.viewport / (2.0 * (camera.fov.to_radians() / 2.0).tan());
        for node in cut {
            let distance = tree.distance(*node, camera);
            if node.level > 0
                && tree.error(node.level) * focal / distance > rules.tau
                && !tree.children(*node).is_empty()
                && distance <= camera.far
            {
                return false;
            }
            if node.level < tree.levels {
                let parent = Node::new(node.level + 1, node.a >> 1, node.b >> 1);
                let siblings = tree.children(parent);
                if siblings.iter().all(|sibling| cut.contains(sibling))
                    && tree.error(parent.level) * focal / tree.distance(parent, camera)
                        <= rules.tau / rules.merge
                {
                    return false;
                }
            }
        }
        true
    }

    fn camera(x: f64, z: f64, height: f64) -> Camera {
        Camera {
            x,
            z,
            height,
            fov: 60.0,
            far: 1_000_000.0,
            viewport: 600.0,
        }
    }

    #[test]
    fn a_cut_tiles_every_cell() {
        let tree = full(5, 200.0, 4.0);
        let mut selector = Selector::new(tree.clone(), 0.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        selector.select(camera(1000.0, 1000.0, 2.0), rules);
        assert!(covers(&tree, selector.cut()));
        assert!(settles(
            &tree,
            selector.cut(),
            &camera(1000.0, 1000.0, 2.0),
            &rules
        ));
    }

    #[test]
    fn a_high_camera_keeps_the_root() {
        let tree = full(6, 200.0, 4.0);
        let mut selector = Selector::new(tree, 0.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        selector.select(camera(6000.0, 6000.0, 1_000_000.0), rules);
        assert_eq!(selector.cut().len(), 1);
        assert_eq!(selector.cut().iter().next().unwrap().tuple(), (6, 0, 0));
    }

    #[test]
    fn hysteresis_keeps_children_until_the_parent_is_cheap() {
        let tree = full(6, 200.0, 4.0);
        let mut selector = Selector::new(tree.clone(), 0.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        let node = Node::new(3, 2, 2);
        let (x0, z0, side) = tree.bounds(node);
        let cx = x0 + side / 2.0;
        let cz = z0 + side / 2.0;
        let focal = 600.0 / (2.0 * (60f64.to_radians() / 2.0).tan());
        // 5 px of error: under tau (6), over tau / merge (4).
        let height = tree.error(3) * focal / 5.0;
        selector.select(camera(cx, cz, 1.0), rules);
        assert!(!selector.cut().contains(&node), "{:?}", selector.cut());
        selector.select(camera(cx, cz, height), rules);
        assert!(!selector.cut().contains(&node), "{:?}", selector.cut());
        selector.select(camera(cx, cz, 1_000_000.0), rules);
        selector.select(camera(cx, cz, height), rules);
        assert!(selector.cut().contains(&node));
    }

    #[test]
    fn a_still_camera_does_not_start_a_pass() {
        let tree = full(4, 200.0, 4.0);
        let mut selector = Selector::new(tree, 25.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        selector.select(camera(1000.0, 1000.0, 2.0), rules);
        let before = selector.cut().clone();
        selector.select(camera(1001.0, 1000.0, 2.0), rules);
        assert_eq!(&before, selector.cut());
    }

    #[test]
    fn deep_and_negative_origins_work() {
        let levels = 13;
        let mut exists: Vec<Vec<u64>> = (0..=levels).map(|_| Vec::new()).collect();
        // One node per level down a path east of a negative origin, plus its
        // ancestors, so the tree is shallow and the origin is exercised.
        for level in 0..=levels {
            exists[level as usize].push(key(0, 0));
        }
        let error = (0..=levels)
            .map(|level| 1.0 * (1u64 << level) as f64)
            .collect();
        let tree = Tree::new(levels, 200.0, [-4096, -4096], exists, error).unwrap();
        let mut selector = Selector::new(tree, 0.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        selector.select(
            camera(-4096.0 * 200.0 + 100.0, -4096.0 * 200.0 + 100.0, 2.0),
            rules,
        );
        assert_eq!(selector.cut().len(), 1);
        assert_eq!(selector.cut().iter().next().unwrap().tuple(), (0, 0, 0));
    }

    #[test]
    fn an_absent_root_gives_an_empty_cut() {
        let tree = Tree::empty();
        let mut selector = Selector::new(tree, 0.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        selector.select(camera(0.0, 0.0, 2.0), rules);
        assert!(selector.cut().is_empty());
    }

    #[test]
    fn an_incomplete_level_never_splits_into_the_missing_child() {
        let levels = 4;
        let mut exists: Vec<Vec<u64>> = (0..=levels).map(|_| Vec::new()).collect();
        for level in 3..=levels {
            exists[level as usize].push(key(0, 0));
        }
        // Three of the root's four children exist; the fourth is sea.
        for (a, b) in [(0, 0), (0, 1), (1, 0)] {
            exists[3].push(key(a, b));
        }
        let error = (0..=levels)
            .map(|level| 1.0 * (1u64 << level) as f64)
            .collect();
        let tree = Tree::new(levels, 200.0, [0, 0], exists, error).unwrap();
        let mut selector = Selector::new(tree.clone(), 0.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        selector.select(camera(400.0, 400.0, 1.0), rules);
        // The root split into the three existing children and nothing else.
        assert_eq!(selector.cut().len(), 3);
        assert!(selector.cut().iter().all(|node| node.level == 3));
    }

    #[test]
    fn refuses_a_key_outside_its_level() {
        let error = vec![1.0; 3];
        let exists = vec![vec![], vec![], vec![key(1, 0)]];
        assert!(Tree::new(2, 200.0, [0, 0], exists, error).is_err());
    }

    #[test]
    fn the_first_call_ignores_the_budget() {
        let tree = full(6, 200.0, 4.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        let cam = camera(2000.0, 2000.0, 2.0);
        let mut whole = Selector::new(tree.clone(), 0.0);
        whole.select(cam, rules);
        let mut sliced = Selector::new(tree, 0.0);
        sliced.select_budgeted(cam, rules, Some(0));
        assert!(!sliced.budget_exhausted());
        assert_eq!(sliced.cut(), whole.cut());
        assert_eq!(sliced.last_checked(), whole.last_checked());
    }

    #[test]
    fn a_budgeted_pass_resumes_and_reaches_the_unbudgeted_cut() {
        let tree = full(6, 200.0, 4.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        let first = camera(2000.0, 2000.0, 2.0);
        let moved = camera(2600.0, 2400.0, 2.0);
        let mut whole = Selector::new(tree.clone(), 0.0);
        whole.select(first, rules);
        whole.select(moved, rules);
        let expected = whole.cut().clone();

        let mut sliced = Selector::new(tree.clone(), 0.0);
        sliced.select(first, rules); // the unbudgeted first pass
        let mut calls = 0;
        loop {
            sliced.select_budgeted(moved, rules, Some(0));
            calls += 1;
            assert!(covers(&tree, sliced.cut()), "call {calls} left a hole");
            if sliced.budget_exhausted() {
                assert!(sliced.last_checked() >= MIN_CHECKS_PER_CALL);
            }
            if !sliced.pass_started() && !sliced.budget_exhausted() {
                break;
            }
            assert!(calls < 10_000, "the pass never settled");
        }
        assert!(calls > 1, "a zero budget finished a whole pass in one call");
        assert_eq!(sliced.cut(), &expected);
    }

    #[test]
    fn a_budgeted_pass_checks_each_node_once() {
        let tree = full(6, 200.0, 4.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        let first = camera(2000.0, 2000.0, 2.0);
        let moved = camera(2600.0, 2400.0, 2.0);
        let mut starting = Selector::new(tree.clone(), 0.0);
        starting.select(first, rules);

        let mut whole = starting.clone();
        whole.select(moved, rules);
        let expected = whole.last_checked();

        let mut sliced = starting;
        let mut total = 0usize;
        loop {
            sliced.select_budgeted(moved, rules, Some(0));
            total += sliced.last_checked();
            if !sliced.pass_started() && !sliced.budget_exhausted() {
                break;
            }
        }
        assert_eq!(total, expected, "the budgeted calls repeated a check");
        assert_eq!(sliced.cut(), whole.cut());
    }

    #[test]
    fn a_budgeted_walk_keeps_coverage_and_settles() {
        let tree = full(5, 200.0, 4.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        let mut sliced = Selector::new(tree.clone(), 0.0);
        let mut x = 1000.0;
        let mut spread = false;
        for _ in 0..24 {
            let cam = camera(x, 1200.0, 2.0);
            sliced.select_budgeted(cam, rules, Some(1));
            assert!(covers(&tree, sliced.cut()));
            if sliced.budget_exhausted() {
                spread = true;
                assert!(sliced.last_checked() >= MIN_CHECKS_PER_CALL);
            }
            x += 40.0;
        }
        let last = camera(x, 1200.0, 2.0);
        loop {
            sliced.select_budgeted(last, rules, Some(1));
            if sliced.budget_exhausted() {
                spread = true;
            }
            if !sliced.pass_started() && !sliced.budget_exhausted() {
                break;
            }
        }
        assert!(spread, "the walk never spent a budget");
        let settled = sliced.cut().clone();
        sliced.select_budgeted(last, rules, Some(1));
        assert_eq!(sliced.cut(), &settled);
        assert!(covers(&tree, &settled));
    }

    #[test]
    fn no_budget_is_the_unbudgeted_answer() {
        let tree = full(5, 200.0, 4.0);
        let rules = Rules {
            tau: 6.0,
            merge: 1.5,
        };
        let cam = camera(1200.0, 1200.0, 2.0);
        let mut whole = Selector::new(tree.clone(), 0.0);
        whole.select(cam, rules);
        let mut none = Selector::new(tree, 0.0);
        none.select_budgeted(cam, rules, None);
        assert!(!none.budget_exhausted());
        assert_eq!(none.cut(), whole.cut());
    }
}
