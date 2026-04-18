mod node;
mod token;
mod element;
mod builder;
mod node_cache;

use self::element::GreenElement;

pub(crate) use self::{element::GreenElementRef, node::GreenChild};

pub use self::{
    builder::{Checkpoint, GreenNodeBuilder},
    node::{Children, GreenNode, GreenNodeData},
    node_cache::NodeCache,
    token::{GreenToken, GreenTokenData},
};

/// SyntaxKind is a type tag for each token or node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyntaxKind(pub u16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assert_send_sync() {
        fn f<T: Send + Sync>() {}
        f::<GreenNode>();
        f::<GreenToken>();
        f::<GreenElement>();
    }

    #[test]
    fn test_size_of() {
        use std::mem::size_of;

        eprintln!("GreenNode          {}", size_of::<GreenNode>());
        eprintln!("GreenToken         {}", size_of::<GreenToken>());
        eprintln!("GreenElement       {}", size_of::<GreenElement>());
    }

    /// Builds a parent with one token child and one node child, reads the
    /// children back through `as_ref()`, and asserts kinds and content
    /// match. A regression in the tag-set / tag-clear arithmetic would
    /// either alias the wrong type (UB, which MIRI flags) or hand back
    /// the wrong kind, which the asserts below catch.
    #[test]
    fn green_child_tag_round_trip() {
        let kind_node = SyntaxKind(0);
        let kind_tok_a = SyntaxKind(1);
        let kind_tok_b = SyntaxKind(2);

        let tok_a = GreenToken::new(kind_tok_a, "foo");
        let tok_b = GreenToken::new(kind_tok_b, "bar");
        let inner = GreenNode::new(
            kind_node,
            [GreenElement::from(tok_a.clone())].iter().cloned(),
        );
        // Parent contains one child of each kind so both tag values are
        // exercised by the read-back below.
        let root = GreenNode::new(
            kind_node,
            [
                GreenElement::from(tok_b.clone()),
                GreenElement::from(inner.clone()),
            ]
            .iter()
            .cloned(),
        );

        let mut children = root.children();
        match children.next().unwrap() {
            crate::NodeOrToken::Token(t) => {
                assert_eq!(t.kind(), kind_tok_b);
                assert_eq!(t.text(), "bar");
            }
            other => panic!("expected token, got {other:?}"),
        }
        match children.next().unwrap() {
            crate::NodeOrToken::Node(n) => {
                assert_eq!(n.kind(), kind_node);
                assert_eq!(n.text_len(), tok_a.text_len());
            }
            other => panic!("expected node, got {other:?}"),
        }
        assert!(children.next().is_none());
    }
}
