use std::{
    borrow::{Borrow, Cow},
    fmt,
    iter::{self, FusedIterator},
    mem::{self, ManuallyDrop},
    num::NonZeroUsize,
    ops, ptr, slice,
};

use countme::Count;

use crate::{
    GreenToken, GreenTokenData, NodeOrToken, TextRange, TextSize,
    arc::{Arc, HeaderSlice, SliceLen, ThinArc},
    green::{GreenElement, GreenElementRef, SyntaxKind},
};

/// Header for a `GreenNode`'s `ThinArc` allocation.
///
/// `n_children` stores the slice length in-band so that `HeaderSlice` does
/// not need a separate `usize` field for it. `kind` (2 bytes) plus
/// `text_len` (4 bytes) plus `n_children` (2 bytes) leaves no padding; the
/// header fits in 8 bytes and saves 8 bytes of fixed overhead per node
/// compared with an out-of-band length.
///
/// Source-level field order is not load-bearing: the default `repr` is
/// allowed to reorder, and does, to slot `n_children` into the padding
/// after `kind`.
///
/// Invariant: `n_children` equals `self.data.slice.len()`. Maintained by
/// `GreenNode::new`, which computes the child count up front and passes it
/// into the header. `GreenNode::new` panics on overflow of `u16`, so trees
/// with more than 65 535 direct children of a single parent are rejected
/// at construction; this is a deliberate trade to keep the header at 8
/// bytes. Widen to `u32` and accept 4 additional bytes per node if that
/// limit becomes a problem for a real workload.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct GreenNodeHead {
    kind: SyntaxKind,
    text_len: TextSize,
    n_children: u16,
    _c: Count<GreenNode>,
}

impl SliceLen for GreenNodeHead {
    #[inline]
    fn slice_len(&self) -> usize {
        self.n_children as usize
    }
}

/// A child of a `GreenNode`, laid out as a single tagged pointer:
///
/// ```text
///   bit 0 == 0: addresses a `GreenNodeData`
///   bit 0 == 1: addresses a `GreenTokenData`
/// ```
///
/// The tag bit is carved out of the pointer's low bits, which are always
/// zero because both `GreenNodeData` and `GreenTokenData` are allocated
/// inside an `ArcInner<HeaderSlice<..>>` whose first field is an
/// `AtomicUsize` (alignment 8). Clearing the tag recovers the original
/// 8-aligned pointer.
///
/// An `enum GreenChild { Node(GreenNode), Token(GreenToken) }` is 16 bytes
/// on 64-bit: 1 byte discriminant plus 7 bytes of alignment padding plus
/// 8 bytes of `NonNull` payload. Rust cannot niche-optimise the
/// discriminant into the `NonNull`'s niche because both variants already
/// occupy it. Manual pointer tagging reclaims those 8 bytes per child,
/// which is worth the extra arithmetic: on a `rust-analyzer` workload we
/// see tens of millions of live children and the saving is hundreds of
/// megabytes of resident memory.
///
/// There is no cached `rel_offset` per child. Absolute offsets are
/// recomputed on demand from the sum of preceding siblings' `text_len`;
/// see the navigation methods in `cursor.rs`. The cursor already walks
/// siblings one at a time, so the extra cost is one add per step, not a
/// change in asymptotic complexity.
///
/// Invariant: `self.tagged` is obtained from either `GreenNode::into_raw`
/// (bit 0 clear) or `GreenToken::into_raw` (bit 0 set). Clearing bit 0
/// recovers a valid `NonNull<GreenNodeData>` or `NonNull<GreenTokenData>`,
/// respectively. The `GreenChild` holds exactly one refcount on that
/// allocation; `Drop` releases it.
#[repr(transparent)]
pub(crate) struct GreenChild {
    tagged: ptr::NonNull<()>,
}

// SAFETY: `GreenChild` owns either a `GreenNode` or a `GreenToken`; both
// are `Send + Sync`. Only the `NonNull<()>` field blocks the auto-impl.
unsafe impl Send for GreenChild {}
unsafe impl Sync for GreenChild {}

impl GreenChild {
    const TOKEN_TAG: usize = 1;

    /// Takes ownership of `node`'s refcount. `Drop` on the resulting
    /// `GreenChild` releases it.
    #[inline]
    fn from_node(node: GreenNode) -> Self {
        let raw: ptr::NonNull<GreenNodeData> = GreenNode::into_raw(node);
        debug_assert_eq!(raw.addr().get() & Self::TOKEN_TAG, 0);
        GreenChild { tagged: raw.cast() }
    }

    /// Takes ownership of `token`'s refcount. `Drop` on the resulting
    /// `GreenChild` releases it.
    #[inline]
    fn from_token(token: GreenToken) -> Self {
        let raw: ptr::NonNull<GreenTokenData> = GreenToken::into_raw(token);
        debug_assert_eq!(raw.addr().get() & Self::TOKEN_TAG, 0);
        let tagged = raw.cast::<()>().map_addr(|addr| {
            // SAFETY: ORing any bit into a `NonZeroUsize` yields a
            // `NonZeroUsize`.
            unsafe { NonZeroUsize::new_unchecked(addr.get() | Self::TOKEN_TAG) }
        });
        GreenChild { tagged }
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> GreenElementRef<'_> {
        let addr = self.tagged.addr().get();
        if addr & Self::TOKEN_TAG == 0 {
            let ptr: ptr::NonNull<GreenNodeData> = self.tagged.cast();
            // SAFETY: per the struct invariant, a clear tag bit means
            // `self.tagged` is the original `NonNull<GreenNodeData>` from
            // `from_node`. The allocation lives for at least as long as
            // `self` because we hold a refcount on it.
            NodeOrToken::Node(unsafe { ptr.as_ref() })
        } else {
            let ptr: ptr::NonNull<GreenTokenData> = self
                .tagged
                .map_addr(|_| {
                    // SAFETY: masking off a bit that was ORed in by
                    // `from_token` recovers the original non-zero address.
                    unsafe { NonZeroUsize::new_unchecked(addr & !Self::TOKEN_TAG) }
                })
                .cast();
            // SAFETY: mirror of the Node branch.
            NodeOrToken::Token(unsafe { ptr.as_ref() })
        }
    }

    #[inline]
    pub(crate) fn text_len(&self) -> TextSize {
        self.as_ref().text_len()
    }
}

impl Clone for GreenChild {
    #[inline]
    fn clone(&self) -> Self {
        match self.as_ref() {
            NodeOrToken::Node(n) => GreenChild::from_node(n.to_owned()),
            NodeOrToken::Token(t) => GreenChild::from_token(t.to_owned()),
        }
    }
}

impl Drop for GreenChild {
    #[inline]
    fn drop(&mut self) {
        let addr = self.tagged.addr().get();
        if addr & Self::TOKEN_TAG == 0 {
            // SAFETY: Reconstitutes the owned `GreenNode` passed into
            // `from_node`. Its `Drop` releases the refcount exactly once.
            let _ = unsafe { GreenNode::from_raw(self.tagged.cast()) };
        } else {
            let raw = self
                .tagged
                .map_addr(|_| {
                    // SAFETY: same bit-masking argument as `as_ref`.
                    unsafe { NonZeroUsize::new_unchecked(addr & !Self::TOKEN_TAG) }
                })
                .cast::<GreenTokenData>();
            // SAFETY: mirror of the Node branch, for `GreenToken`.
            let _ = unsafe { GreenToken::from_raw(raw) };
        }
    }
}

impl PartialEq for GreenChild {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self.as_ref(), other.as_ref()) {
            (NodeOrToken::Node(a), NodeOrToken::Node(b)) => a == b,
            (NodeOrToken::Token(a), NodeOrToken::Token(b)) => a == b,
            _ => false,
        }
    }
}
impl Eq for GreenChild {}

impl std::hash::Hash for GreenChild {
    // Content-based, to stay consistent with the content-based `PartialEq`
    // above. The kind is folded in as a leading byte so that a node with
    // the same content as a token does not collide.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self.as_ref() {
            NodeOrToken::Node(n) => {
                0u8.hash(state);
                hash_node_data(n, state);
            }
            NodeOrToken::Token(t) => {
                1u8.hash(state);
                hash_token_data(t, state);
            }
        }
    }
}

#[inline]
fn hash_node_data<H: std::hash::Hasher>(node: &GreenNodeData, state: &mut H) {
    use std::hash::Hash;
    node.kind().hash(state);
    node.text_len().hash(state);
    for child in node.slice() {
        child.hash(state);
    }
}

#[inline]
fn hash_token_data<H: std::hash::Hasher>(token: &GreenTokenData, state: &mut H) {
    use std::hash::Hash;
    token.kind().hash(state);
    token.text().hash(state);
}

impl fmt::Debug for GreenChild {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_ref() {
            NodeOrToken::Node(n) => f.debug_tuple("Node").field(n).finish(),
            NodeOrToken::Token(t) => f.debug_tuple("Token").field(t).finish(),
        }
    }
}

type Repr = HeaderSlice<GreenNodeHead, [GreenChild]>;
type ReprThin = HeaderSlice<GreenNodeHead, [GreenChild; 0]>;
#[repr(transparent)]
pub struct GreenNodeData {
    data: ReprThin,
}

impl PartialEq for GreenNodeData {
    fn eq(&self, other: &Self) -> bool {
        self.header() == other.header() && self.slice() == other.slice()
    }
}

/// Internal node in the immutable tree.
/// It has other nodes and tokens as children.
#[derive(Clone, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct GreenNode {
    ptr: ThinArc<GreenNodeHead, GreenChild>,
}

impl ToOwned for GreenNodeData {
    type Owned = GreenNode;

    #[inline]
    fn to_owned(&self) -> GreenNode {
        let green = unsafe { GreenNode::from_raw(ptr::NonNull::from(self)) };
        let green = ManuallyDrop::new(green);
        GreenNode::clone(&green)
    }
}

impl Borrow<GreenNodeData> for GreenNode {
    #[inline]
    fn borrow(&self) -> &GreenNodeData {
        self
    }
}

impl From<Cow<'_, GreenNodeData>> for GreenNode {
    #[inline]
    fn from(cow: Cow<'_, GreenNodeData>) -> Self {
        cow.into_owned()
    }
}

impl fmt::Debug for GreenNodeData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GreenNode")
            .field("kind", &self.kind())
            .field("text_len", &self.text_len())
            .field("n_children", &self.children().len())
            .finish()
    }
}

impl fmt::Debug for GreenNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data: &GreenNodeData = self;
        fmt::Debug::fmt(data, f)
    }
}

impl fmt::Display for GreenNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data: &GreenNodeData = self;
        fmt::Display::fmt(data, f)
    }
}

impl fmt::Display for GreenNodeData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for child in self.children() {
            write!(f, "{}", child)?;
        }
        Ok(())
    }
}

impl GreenNodeData {
    #[inline]
    fn header(&self) -> &GreenNodeHead {
        &self.data.header
    }

    #[inline]
    fn slice(&self) -> &[GreenChild] {
        self.data.slice()
    }

    /// Kind of this node.
    #[inline]
    pub fn kind(&self) -> SyntaxKind {
        self.header().kind
    }

    /// Returns the length of the text covered by this node.
    #[inline]
    pub fn text_len(&self) -> TextSize {
        self.header().text_len
    }

    /// Children of this node.
    #[inline]
    pub fn children(&self) -> Children<'_> {
        Children { raw: self.slice().iter() }
    }

    /// Returns `(index, rel_offset, element)` for the child whose range
    /// contains `rel_range`, if any.
    ///
    /// Linear rather than binary search: children do not store a cached
    /// `rel_offset`, so we accumulate one as we go. Typical syntax nodes
    /// have a handful of direct children, and this function is not on the
    /// cursor hot path; the per-child memory win from the tagged-pointer
    /// layout buys back the extra adds many times over.
    ///
    /// For an empty `rel_range` sitting exactly on a child boundary the
    /// returned child is the one that *ends* at that offset. This is the
    /// behaviour external callers depend on: they pass empty ranges to
    /// locate the child under a cursor positioned at a boundary, and
    /// expect to land on the preceding child rather than the following
    /// one.
    pub(crate) fn child_at_range(
        &self,
        rel_range: TextRange,
    ) -> Option<(usize, TextSize, GreenElementRef<'_>)> {
        let mut offset = TextSize::from(0);
        let mut found: Option<(usize, TextSize, GreenElementRef<'_>)> = None;
        for (idx, child) in self.slice().iter().enumerate() {
            let child_start = offset;
            let child_end = offset + child.text_len();
            offset = child_end;

            if child_start <= rel_range.start() {
                found = Some((idx, child_start, child.as_ref()));
            }
            if child_end >= rel_range.end() {
                break;
            }
        }
        let (idx, start, element) = found?;
        let range = TextRange::at(start, element.text_len());
        if range.contains_range(rel_range) { Some((idx, start, element)) } else { None }
    }

    #[must_use]
    pub fn replace_child(&self, index: usize, new_child: GreenElement) -> GreenNode {
        let mut replacement = Some(new_child);
        let children = self.children().enumerate().map(|(i, child)| {
            if i == index { replacement.take().unwrap() } else { child.to_owned() }
        });
        GreenNode::new(self.kind(), children)
    }
    #[must_use]
    pub fn insert_child(&self, index: usize, new_child: GreenElement) -> GreenNode {
        // https://github.com/rust-lang/rust/issues/34433
        self.splice_children(index..index, iter::once(new_child))
    }
    #[must_use]
    pub fn remove_child(&self, index: usize) -> GreenNode {
        self.splice_children(index..=index, iter::empty())
    }
    #[must_use]
    pub fn splice_children<R, I>(&self, range: R, replace_with: I) -> GreenNode
    where
        R: ops::RangeBounds<usize>,
        I: IntoIterator<Item = GreenElement>,
    {
        let mut children: Vec<_> = self.children().map(|it| it.to_owned()).collect();
        children.splice(range, replace_with);
        GreenNode::new(self.kind(), children)
    }
}

impl ops::Deref for GreenNode {
    type Target = GreenNodeData;

    #[inline]
    fn deref(&self) -> &GreenNodeData {
        let repr: &Repr = &self.ptr;
        unsafe {
            let repr: &ReprThin = &*(repr as *const Repr as *const ReprThin);
            mem::transmute::<&ReprThin, &GreenNodeData>(repr)
        }
    }
}

impl GreenNode {
    /// Creates new Node.
    #[inline]
    pub fn new<I>(kind: SyntaxKind, children: I) -> GreenNode
    where
        I: IntoIterator<Item = GreenElement>,
        I::IntoIter: ExactSizeIterator,
    {
        let children = children.into_iter();
        let n_children = u16::try_from(children.len())
            .expect("too many children for GreenNode: packed header caps at 65535");
        let mut text_len: TextSize = 0.into();
        let children = children.map(|el| {
            text_len += el.text_len();
            match el {
                NodeOrToken::Node(node) => GreenChild::from_node(node),
                NodeOrToken::Token(token) => GreenChild::from_token(token),
            }
        });

        let data = ThinArc::from_header_and_iter(
            GreenNodeHead { kind, text_len: 0.into(), n_children, _c: Count::new() },
            children,
        );

        // XXX: fixup `text_len` after construction, because we can't iterate
        // `children` twice.
        let data = {
            let mut data = Arc::from_thin(data);
            Arc::get_mut(&mut data).unwrap().header.text_len = text_len;
            Arc::into_thin(data)
        };

        GreenNode { ptr: data }
    }

    #[inline]
    pub(crate) fn into_raw(this: GreenNode) -> ptr::NonNull<GreenNodeData> {
        let green = ManuallyDrop::new(this);
        let green: &GreenNodeData = &green;
        ptr::NonNull::from(green)
    }

    #[inline]
    pub(crate) unsafe fn from_raw(ptr: ptr::NonNull<GreenNodeData>) -> GreenNode {
        unsafe {
            let arc = Arc::from_raw(&ptr.as_ref().data as *const ReprThin);
            let arc = mem::transmute::<Arc<ReprThin>, ThinArc<GreenNodeHead, GreenChild>>(arc);
            GreenNode { ptr: arc }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Children<'a> {
    pub(crate) raw: slice::Iter<'a, GreenChild>,
}

// NB: forward everything stable that iter::Slice specializes as of Rust 1.39.0
impl ExactSizeIterator for Children<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.raw.len()
    }
}

impl<'a> Iterator for Children<'a> {
    type Item = GreenElementRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<GreenElementRef<'a>> {
        self.raw.next().map(GreenChild::as_ref)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.raw.size_hint()
    }

    #[inline]
    fn count(self) -> usize
    where
        Self: Sized,
    {
        self.raw.count()
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.raw.nth(n).map(GreenChild::as_ref)
    }

    #[inline]
    fn last(mut self) -> Option<Self::Item>
    where
        Self: Sized,
    {
        self.next_back()
    }

    #[inline]
    fn fold<Acc, Fold>(self, init: Acc, mut f: Fold) -> Acc
    where
        Fold: FnMut(Acc, Self::Item) -> Acc,
    {
        let mut accum = init;
        for x in self {
            accum = f(accum, x);
        }
        accum
    }
}

impl DoubleEndedIterator for Children<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.raw.next_back().map(GreenChild::as_ref)
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        self.raw.nth_back(n).map(GreenChild::as_ref)
    }

    #[inline]
    fn rfold<Acc, Fold>(mut self, init: Acc, mut f: Fold) -> Acc
    where
        Fold: FnMut(Acc, Self::Item) -> Acc,
    {
        let mut accum = init;
        while let Some(x) = self.next_back() {
            accum = f(accum, x);
        }
        accum
    }
}

impl FusedIterator for Children<'_> {}

#[cfg(test)]
mod test {

    /// `GreenChild` is load-bearing for rowan's memory footprint: a
    /// regression that accidentally fattens it (for example by adding a
    /// field or switching back to an enum) would cost hundreds of
    /// megabytes at rust-analyzer scale. Pin the size with an assert.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn check_green_child_size() {
        use super::GreenChild;
        use std::mem;

        assert_eq!(mem::size_of::<GreenChild>(), mem::size_of::<usize>());
    }
}
