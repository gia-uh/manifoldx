//! Draw coverage while selected terrain replacements are still arriving.

use std::collections::{HashMap, HashSet};

use super::cut::{Node, Tree};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub show: Vec<Node>,
    pub wanted: Vec<Node>,
    pub parked: Vec<Node>,
}

fn ancestors(node: Node, levels: u32) -> impl Iterator<Item = Node> {
    (1..=levels.saturating_sub(node.level))
        .map(move |up| Node::new(node.level + up, node.a >> up, node.b >> up))
}

pub fn plan(
    tree: &Tree,
    selected: &[Node],
    drawable: &[Node],
    drawn: &[Node],
    x: f64,
    z: f64,
    root_fallback: bool,
) -> Coverage {
    if selected.is_empty() {
        return Coverage::default();
    }
    let levels = tree.levels();
    let root = Node::new(levels, 0, 0);
    let (x0, z0, side) = tree.bounds(root);
    let mut walk = Walk {
        tree,
        root,
        use_root: root_fallback && x0 <= x && x <= x0 + side && z0 <= z && z <= z0 + side,
        selected: selected.iter().copied().collect(),
        drawable: drawable.iter().copied().collect(),
        inner: HashSet::new(),
        drawn,
        below: None,
        result: Coverage::default(),
    };
    for &node in selected {
        for parent in ancestors(node, levels) {
            if !walk.inner.insert(parent) {
                break;
            }
        }
    }
    if walk.use_root && !walk.drawable.contains(&root) {
        let below = walk.below();
        let drawn: HashSet<_> = drawn.iter().copied().collect();
        if selected
            .iter()
            .any(|node| !below.contains_key(node) && !drawn.contains(node))
        {
            walk.result.wanted.push(root);
        }
    }
    walk.cover(root);
    let mut seen = HashSet::new();
    walk.result.wanted.retain(|node| seen.insert(*node));
    walk.result
}

struct Walk<'a> {
    tree: &'a Tree,
    root: Node,
    use_root: bool,
    selected: HashSet<Node>,
    drawable: HashSet<Node>,
    inner: HashSet<Node>,
    drawn: &'a [Node],
    below: Option<HashMap<Node, Vec<Node>>>,
    result: Coverage,
}

impl Walk<'_> {
    fn below(&mut self) -> &HashMap<Node, Vec<Node>> {
        self.below.get_or_insert_with(|| {
            let mut below: HashMap<Node, Vec<Node>> = HashMap::new();
            for &node in self.drawn {
                for parent in ancestors(node, self.tree.levels()) {
                    below.entry(parent).or_default().push(node);
                }
            }
            below
        })
    }

    fn cover(&mut self, node: Node) -> bool {
        if self.selected.contains(&node) {
            if self.drawable.contains(&node) {
                self.result.show.push(node);
                return true;
            }
            self.result.wanted.push(node);
            self.below();
            if let Some(kept) = self.below.as_ref().and_then(|below| below.get(&node)) {
                self.result.show.extend(kept);
                return true;
            }
            return false;
        }
        if !self.inner.contains(&node) {
            return true;
        }

        let start = self.result.show.len();
        let children = self.tree.children(node);
        let mut short = [node; 4];
        let mut count = 0;
        for &child in &children {
            if !self.cover(child) {
                short[count] = child;
                count += 1;
            }
        }
        if count == 0 {
            return true;
        }
        if self.drawable.contains(&node) && (node != self.root || self.use_root) {
            self.result.wanted.extend(
                short[..count]
                    .iter()
                    .copied()
                    .filter(|child| self.inner.contains(child) && !self.drawable.contains(child)),
            );
            self.result.parked.extend(self.result.show.drain(start..));
            self.result.show.push(node);
            return true;
        }
        if start == self.result.show.len()
            && children.iter().any(|child| self.selected.contains(child))
        {
            self.result.wanted.push(node);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_with_holes_reversals_and_root_edges() {
        let tree = Tree::new(
            2,
            10.0,
            [-2, 3],
            vec![vec![0, 1, 1 << 32], vec![0], vec![0]],
            vec![0.0; 3],
        )
        .unwrap();
        let root = Node::new(2, 0, 0);
        let parent = Node::new(1, 0, 0);
        let a = Node::new(0, 0, 0);
        let b = Node::new(0, 0, 1);
        let c = Node::new(0, 1, 0);

        assert_eq!(
            plan(&tree, &[b, a], &[a, root], &[], 20.0, 70.0, true),
            Coverage {
                show: vec![root],
                wanted: vec![b, parent],
                parked: vec![a],
            }
        );
        assert_eq!(
            plan(&tree, &[b, a], &[a, root], &[], 20.01, 70.0, true),
            Coverage {
                show: vec![a],
                wanted: vec![b],
                parked: vec![],
            }
        );
        assert_eq!(
            plan(&tree, &[b, a], &[], &[], -20.0, 30.0, true),
            Coverage {
                show: vec![],
                wanted: vec![root, a, b, parent],
                parked: vec![],
            }
        );
        assert_eq!(
            plan(&tree, &[parent], &[], &[c, a], -20.0, 30.0, true),
            Coverage {
                show: vec![c, a],
                wanted: vec![parent],
                parked: vec![],
            }
        );
        assert_eq!(
            plan(&tree, &[a, c], &[a, c, parent], &[c, a], 0.0, 40.0, true),
            Coverage {
                show: vec![a, c],
                wanted: vec![],
                parked: vec![],
            }
        );
    }
}
