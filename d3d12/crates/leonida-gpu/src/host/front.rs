use super::ByCopy;

/// Folds refreshes in list order without saving the touches. The first touch
/// orders a copy even if it is a write that defers refreshes to a later part.
pub(super) struct FrontPlan<C> {
    index: ByCopy<usize>,
    copies: Vec<CopySpan<C>>,
    last: usize,
    part: u32,
}

struct CopySpan<C> {
    key: usize,
    copy: Option<C>,
    from: usize,
    to: usize,
    written_in: u32,
}

impl<C> FrontPlan<C> {
    pub(super) fn new() -> Self {
        Self { index: ByCopy::default(), copies: Vec::new(), last: usize::MAX, part: 1 }
    }

    pub(super) fn next_part(&mut self) {
        self.part += 1;
    }

    fn touch(&mut self, key: usize) -> &mut CopySpan<C> {
        if self.copies.get(self.last).is_none_or(|copy| copy.key != key) {
            let copies = &mut self.copies;
            self.last = *self.index.entry(key).or_insert_with(|| {
                copies.push(CopySpan { key, copy: None, from: usize::MAX, to: 0, written_in: 0 });
                copies.len() - 1
            });
        }
        &mut self.copies[self.last]
    }

    pub(super) fn write(&mut self, key: usize) {
        let part = self.part;
        self.touch(key).written_in = part;
    }

    pub(super) fn refresh(&mut self, key: usize, from: usize, to: usize, resolve: impl FnOnce() -> C) {
        let part = self.part;
        let span = self.touch(key);
        if span.written_in != part {
            span.copy.get_or_insert_with(resolve);
            // Empty ranges still contribute their endpoints to a copy's span.
            (span.from, span.to) = (span.from.min(from), span.to.max(to));
        }
    }

    pub(super) fn into_spans(self) -> impl Iterator<Item = (C, usize, usize)> {
        self.copies.into_iter().filter(|s| s.from < s.to).filter_map(|s| Some((s.copy?, s.from, s.to)))
    }
}
