use std::ops::{ControlFlow, Range};

use super::geom::{Rect, Resolution};
use super::t2::{OrderComponent, OrderEntry, PacketId, sort_key};
use crate::codestream::Progression;

pub(crate) type Wanted = [Vec<Vec<bool>>];

const DONE: ControlFlow<()> = ControlFlow::Break(());
const NEXT: ControlFlow<()> = ControlFlow::Continue(());

struct Precincts {
    columns: Range<u64>,
    rows: Range<u64>,
    window_columns: Range<u64>,
    window_rows: Range<u64>,
    log_width: u32,
    log_height: u32,
    level: u32,
    // a tile that starts inside a precinct has it at the tile's first position
    starts_inside_column: bool,
    starts_inside_row: bool,
}

impl Precincts {
    fn new(res: &Resolution, level: u32) -> Self {
        let (x0, y0) = (res.px0 as u64, res.py0 as u64);
        Self {
            columns: x0..x0 + res.precincts_wide as u64,
            rows: y0..y0 + res.precincts_high as u64,
            window_columns: 0..0,
            window_rows: 0..0,
            log_width: res.ppx + level,
            log_height: res.ppy + level,
            level,
            starts_inside_column: res.rect.x0 as u64 & ((1 << res.ppx) - 1) != 0,
            starts_inside_row: res.rect.y0 as u64 & ((1 << res.ppy) - 1) != 0,
        }
    }

    fn wide(&self) -> u64 {
        self.columns.end - self.columns.start
    }

    fn count(&self) -> u64 {
        self.wide() * (self.rows.end - self.rows.start)
    }

    fn widen_window(&mut self, wanted: &[bool]) {
        let wide = self.wide() as usize;
        for (row, line) in wanted.chunks(wide.max(1)).enumerate() {
            let Some(first) = line.iter().position(|w| *w) else {
                continue;
            };
            let last = line.iter().rposition(|w| *w).unwrap_or(first);
            let columns = self.columns.start + first as u64..self.columns.start + last as u64 + 1;
            let row = self.rows.start + row as u64;
            if self.window_rows.is_empty() {
                (self.window_columns, self.window_rows) = (columns, row..row + 1);
                continue;
            }
            self.window_columns.start = self.window_columns.start.min(columns.start);
            self.window_columns.end = self.window_columns.end.max(columns.end);
            self.window_rows.start = self.window_rows.start.min(row);
            self.window_rows.end = self.window_rows.end.max(row + 1);
        }
    }

    fn precincts_to_window(&self, precinct: u64) -> u64 {
        if precinct >= self.count() {
            return 0;
        }
        let wide = self.wide();
        let (row, column) = (precinct / wide, precinct % wide);
        let x0 = self.window_columns.start.saturating_sub(self.columns.start);
        let x1 = self.window_columns.end.saturating_sub(self.columns.start);
        let y0 = self.window_rows.start.saturating_sub(self.rows.start);
        let y1 = self.window_rows.end.saturating_sub(self.rows.start);
        if row >= y1 || x0 >= x1 {
            self.count() - precinct
        } else if row < y0 {
            (y0 - row) * wide - column + x0
        } else if column < x0 {
            x0 - column
        } else if column < x1 {
            0
        } else if row + 1 >= y1 {
            self.count() - precinct
        } else {
            wide - column + x0
        }
    }

    fn row_starts(&self, y: u64, start: u64) -> bool {
        y & ((1 << self.log_height) - 1) == 0 || y == start && self.starts_inside_row
    }

    fn column_starts(&self, x: u64, start: u64) -> bool {
        x & ((1 << self.log_width) - 1) == 0 || x == start && self.starts_inside_column
    }

    fn precinct_at(&self, (y, x): (u64, u64)) -> u64 {
        let row = (y.div_ceil(1 << self.level) >> (self.log_height - self.level)) - self.rows.start;
        let column =
            (x.div_ceil(1 << self.level) >> (self.log_width - self.level)) - self.columns.start;
        row * self.wide() + column
    }

    fn position(&self, precinct: u64, (start_y, start_x): (u64, u64)) -> (u64, u64) {
        let (row, column) = (precinct / self.wide(), precinct % self.wide());
        let y = (self.rows.start + row) << self.log_height;
        let x = (self.columns.start + column) << self.log_width;
        (y.max(start_y), x.max(start_x))
    }
}

fn cells_before(limit: u64, cells: &Range<u64>, log_size: u32, start: u64, inside: bool) -> u64 {
    let first = if inside {
        start
    } else {
        cells.start << log_size
    };
    if limit <= first {
        return 0;
    }
    let before = limit.div_ceil(1 << log_size).saturating_sub(cells.start);
    before.max(1).min(cells.end - cells.start)
}

pub(crate) struct PacketIter {
    progression: Progression,
    resolutions: Vec<Precincts>,
    kept: usize,
    components: u64,
    layers: u16,
    // the grid of the highest resolution, where the loops over positions start and end
    start: (u64, u64),
    end: (u64, u64),
    skips: bool,
    last: Option<PacketId>,
    limit: u64,
    listed: u64,
    pub(crate) packets: Vec<PacketId>,
    pub(crate) skipped: Vec<usize>,
    pending: u64,
}

impl PacketIter {
    // the conditions of grok's genPrecinctInfoOPT, and the same precinct sizes in every component
    pub(crate) fn new(
        tile: Rect,
        comps: &[OrderComponent],
        &(progression, first_resolution, end_resolution, first_component, end_component, layers): &OrderEntry,
        wanted: &Wanted,
        skips: bool,
        limit: usize,
    ) -> Option<Self> {
        let first = comps.first()?;
        let count = first.resolutions.len();
        if first_resolution != 0
            || (end_resolution as usize) < count
            || first_component != 0
            || end_component < comps.len()
            || layers == 0
        {
            return None;
        }
        let shape = |res: &Resolution| {
            (
                res.r,
                res.ppx,
                res.ppy,
                res.precincts_wide,
                res.precincts_high,
            )
        };
        let is_plain = |(r, res): (usize, &Resolution)| {
            let level = (count - 1 - r) as u32;
            res.r as usize == r
                && (res.hshift, res.vshift) == (level, level)
                && (res.ax, res.ay) == (0, 0)
                && res.ppx + level < 40
                && res.ppy + level < 40
                && res.precinct_count() > 0
                && res.precinct_count() < u32::MAX
        };
        let is_uniform = comps.iter().all(|comp| {
            (comp.dx, comp.dy) == (1, 1)
                && comp.resolutions.len() == count
                && comp.resolutions.iter().enumerate().all(is_plain)
                && comp
                    .resolutions
                    .iter()
                    .map(shape)
                    .eq(first.resolutions.iter().map(shape))
        });
        if !is_uniform || count == 0 || count > 32 {
            return None;
        }
        let mut resolutions: Vec<Precincts> = first
            .resolutions
            .iter()
            .enumerate()
            .map(|(r, res)| Precincts::new(res, (count - 1 - r) as u32))
            .collect();
        let highest = &resolutions[count - 1];
        let coarsest = (1u64 << (count - 1)) - 1;
        let by_position = !matches!(progression, Progression::Lrcp | Progression::Rlcp);
        if by_position && (tile.x0 as u64 & coarsest != 0 || tile.y0 as u64 & coarsest != 0) {
            return None;
        }
        let covers =
            |p: &Precincts| p.log_width >= highest.log_width && p.log_height >= highest.log_height;
        if matches!(progression, Progression::Pcrl | Progression::Cprl)
            && !resolutions.iter().all(covers)
        {
            return None;
        }
        let start = (
            highest.rows.start << highest.log_height,
            highest.columns.start << highest.log_width,
        );
        let end = (
            highest.rows.end << highest.log_height,
            highest.columns.end << highest.log_width,
        );
        for component in wanted {
            for (precincts, wanted) in resolutions.iter_mut().zip(component) {
                precincts.widen_window(wanted);
            }
        }
        let kept = resolutions
            .iter()
            .rposition(|p| !p.window_rows.is_empty())
            .map_or(0, |r| r + 1);
        let mut iter = Self {
            progression,
            resolutions,
            kept,
            components: comps.len() as u64,
            layers,
            start,
            end,
            skips,
            last: None,
            limit: limit as u64,
            listed: 0,
            packets: Vec::new(),
            skipped: Vec::new(),
            pending: 0,
        };
        iter.last = iter.last_wanted(wanted);
        if iter.last.is_some() {
            let _ = match progression {
                Progression::Lrcp => iter.lrcp(),
                Progression::Rlcp => iter.rlcp(),
                Progression::Rpcl => iter.rpcl(),
                Progression::Pcrl => iter.pcrl(),
                Progression::Cprl => iter.cprl(),
            };
        }
        Some(iter)
    }

    fn last_wanted(&self, wanted: &Wanted) -> Option<PacketId> {
        let mut last: Option<(u128, PacketId)> = None;
        for (c, component) in wanted.iter().enumerate() {
            for (r, wanted) in component.iter().enumerate() {
                let Some(p) = wanted.iter().rposition(|w| *w) else {
                    continue;
                };
                let (y, x) = self.resolutions[r].position(p as u64, self.start);
                let (r32, c32, y, x) = (r as u32, c as u32, y as u32, x as u32);
                let key = sort_key(match self.progression {
                    Progression::Lrcp | Progression::Rlcp => [r32, c32, p as u32, 0],
                    Progression::Rpcl => [r32, y, x, c32],
                    Progression::Pcrl => [y, x, c32, r32],
                    Progression::Cprl => [c32, y, x, r32],
                });
                let id = PacketId {
                    p: p as u32,
                    layer: self.layers - 1,
                    c: c as u16,
                    r: r as u8,
                };
                if last.is_none_or(|(k, _)| key > k) {
                    last = Some((key, id));
                }
            }
        }
        last.map(|(_, id)| id)
    }

    fn skip(&mut self, packets: u64) {
        self.pending += packets;
        self.listed += packets;
    }

    fn list(&mut self, r: usize, c: u64, p: u64, layer: u16) -> ControlFlow<()> {
        if self.listed >= self.limit {
            return DONE;
        }
        let id = PacketId {
            p: p as u32,
            layer,
            c: c as u16,
            r: r as u8,
        };
        self.packets.push(id);
        self.skipped
            .push(std::mem::take(&mut self.pending) as usize);
        self.listed += 1;
        match Some(id) == self.last {
            true => DONE,
            false => NEXT,
        }
    }

    fn list_layers(&mut self, r: usize, c: u64, p: u64) -> ControlFlow<()> {
        if self.skips && r >= self.kept {
            self.skip(self.layers as u64);
            return NEXT;
        }
        (0..self.layers).try_for_each(|layer| self.list(r, c, p, layer))
    }

    fn list_resolution(&mut self, r: usize, layer: u16) -> ControlFlow<()> {
        let count = self.resolutions[r].count();
        // resolutions dropped by a reduced decode are interleaved with the kept ones
        if self.skips && r >= self.kept {
            self.skip(count * self.components);
            return NEXT;
        }
        for c in 0..self.components {
            let mut p = 0;
            while p < count {
                if self.skips {
                    let skipped = self.resolutions[r].precincts_to_window(p);
                    self.skip(skipped);
                    p += skipped;
                    if p >= count {
                        break;
                    }
                }
                self.list(r, c, p, layer)?;
                p += 1;
            }
        }
        NEXT
    }

    fn lrcp(&mut self) -> ControlFlow<()> {
        for layer in 0..self.layers {
            for r in 0..self.resolutions.len() {
                self.list_resolution(r, layer)?;
            }
        }
        NEXT
    }

    fn rlcp(&mut self) -> ControlFlow<()> {
        for r in 0..self.kept {
            for layer in 0..self.layers {
                self.list_resolution(r, layer)?;
            }
        }
        NEXT
    }

    fn rpcl(&mut self) -> ControlFlow<()> {
        let packets = self.components * self.layers as u64;
        for r in 0..self.kept {
            let mut p = 0;
            while p < self.resolutions[r].count() {
                if self.skips {
                    let skipped = self.resolutions[r].precincts_to_window(p);
                    self.skip(skipped * packets);
                    p += skipped;
                    if p >= self.resolutions[r].count() {
                        break;
                    }
                }
                (0..self.components).try_for_each(|c| self.list_layers(r, c, p))?;
                p += 1;
            }
        }
        NEXT
    }

    fn packets_in_rows(&self, rows: Range<u64>) -> u64 {
        let precincts: u64 = self
            .resolutions
            .iter()
            .map(|p| {
                let before =
                    |y| cells_before(y, &p.rows, p.log_height, self.start.0, p.starts_inside_row);
                (before(rows.end) - before(rows.start)) * p.wide()
            })
            .sum();
        precincts * self.layers as u64
    }

    fn packets_in_columns(&self, y: u64, columns: Range<u64>) -> u64 {
        let precincts: u64 = self
            .resolutions
            .iter()
            .filter(|p| p.row_starts(y, self.start.0))
            .map(|p| {
                let before = |x| {
                    cells_before(
                        x,
                        &p.columns,
                        p.log_width,
                        self.start.1,
                        p.starts_inside_column,
                    )
                };
                before(columns.end) - before(columns.start)
            })
            .sum();
        precincts * self.layers as u64
    }

    fn window_rows(&self) -> Range<u64> {
        let windows = self
            .resolutions
            .iter()
            .filter(|p| !p.window_rows.is_empty());
        let rows = windows
            .map(|p| p.window_rows.start << p.log_height..p.window_rows.end << p.log_height)
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end));
        self.within(rows, self.start.0..self.end.0)
    }

    fn window_columns(&self, y: u64) -> Range<u64> {
        let windows = self
            .resolutions
            .iter()
            .filter(|p| !p.window_rows.is_empty());
        let columns = windows
            .filter(|p| p.row_starts(y, self.start.0))
            .map(|p| p.window_columns.start << p.log_width..p.window_columns.end << p.log_width)
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end));
        self.within(columns, self.start.1..self.end.1)
    }

    fn within(&self, window: Option<Range<u64>>, tile: Range<u64>) -> Range<u64> {
        let window = window.unwrap_or(tile.end..tile.end);
        window.start.clamp(tile.start, tile.end)..window.end.clamp(tile.start, tile.end)
    }

    fn list_rows(&mut self, components: Range<u64>) -> ControlFlow<()> {
        let count = components.end - components.start;
        let highest = &self.resolutions[self.resolutions.len() - 1];
        let (height, width) = (1u64 << highest.log_height, 1u64 << highest.log_width);
        let rows = match self.skips {
            true => self.window_rows(),
            false => self.start.0..self.end.0,
        };
        if self.skips {
            self.skip(self.packets_in_rows(self.start.0..rows.start) * count);
        }
        for y in rows.clone().step_by(height as usize) {
            let columns = match self.skips {
                true => self.window_columns(y),
                false => self.start.1..self.end.1,
            };
            if self.skips {
                self.skip(self.packets_in_columns(y, self.start.1..columns.start) * count);
            }
            for x in columns.clone().step_by(width as usize) {
                for c in components.clone() {
                    for r in 0..self.resolutions.len() {
                        let p = &self.resolutions[r];
                        if p.row_starts(y, self.start.0) && p.column_starts(x, self.start.1) {
                            self.list_layers(r, c, p.precinct_at((y, x)))?;
                        }
                    }
                }
            }
            if self.skips {
                self.skip(self.packets_in_columns(y, columns.end..self.end.1) * count);
            }
        }
        if self.skips {
            self.skip(self.packets_in_rows(rows.end..self.end.0) * count);
        }
        NEXT
    }

    fn pcrl(&mut self) -> ControlFlow<()> {
        self.list_rows(0..self.components)
    }

    fn cprl(&mut self) -> ControlFlow<()> {
        (0..self.components).try_for_each(|c| self.list_rows(c..c + 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::geom::{CodingShape, decomposition, shaped_resolutions};
    use crate::decode::region;
    use crate::decode::t2::packet_order;

    struct Random(u64);

    impl Random {
        fn below(&mut self, end: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((self.0 >> 33) % end as u64) as u32
        }

        fn span(&mut self, start: u32, end: u32) -> (u32, u32) {
            let a = start + self.below(end - start);
            (a, a + 1 + self.below(end - a))
        }
    }

    const CASES_PER_PROGRESSION: usize = 3000;
    const LEAST_ITERATED: usize = 1000;

    fn check(progression: Progression) {
        let mut random = Random(progression as u64 + 1);
        let (mut iterated, mut stepped_over) = (0, 0);
        for case in 0..CASES_PER_PROGRESSION {
            let levels = random.below(5);
            let coarsest = 1 << levels;
            let mut origin = || match random.below(4) {
                0 => 0,
                1 => random.below(200),
                _ => random.below(20) * coarsest,
            };
            let (x0, y0) = (origin(), origin());
            let tile = Rect {
                x0,
                y0,
                x1: x0 + 1 + random.below(400),
                y1: y0 + 1 + random.below(400),
            };
            let precincts: Vec<(u8, u8)> = (0..=levels)
                .map(|_| (3 + random.below(4) as u8, 3 + random.below(4) as u8))
                .collect();
            let tree = decomposition(levels, &[], &[], &[]);
            let shape = CodingShape {
                anchor: (0, 0),
                levels: &tree,
                precincts: &precincts,
                xcb: 3,
                ycb: 3,
            };
            let resolutions = shaped_resolutions(tile, &shape);
            let comps: Vec<OrderComponent> = (0..1 + random.below(3))
                .map(|_| OrderComponent {
                    resolutions: &resolutions,
                    dx: 1,
                    dy: 1,
                })
                .collect();
            let (ax0, ax1) = random.span(tile.x0, tile.x1);
            let (ay0, ay1) = random.span(tile.y0, tile.y1);
            let area = Rect {
                x0: ax0,
                y0: ay0,
                x1: ax1,
                y1: ay1,
            };
            let keep = resolutions.len() - random.below(levels + 1) as usize;
            let cut = region::plan(&resolutions, keep, (1, 1), area, 2);
            let component: Vec<Vec<bool>> = resolutions
                .iter()
                .enumerate()
                .map(|(r, res)| {
                    let needed = |p| {
                        let cut = cut.as_ref().filter(|_| r < keep);
                        cut.is_some_and(|(_, cut)| region::precinct_needed(res, &cut[r], p))
                    };
                    (0..res.precinct_count()).map(needed).collect()
                })
                .collect();
            let wanted = vec![component; comps.len()];
            let layers = 1 + random.below(3) as u16;
            let entry = (progression, 0, levels + 1, 0, comps.len(), layers);
            let is_wanted = |id: &PacketId| wanted[id.c as usize][id.r as usize][id.p as usize];
            let every = packet_order(tile, &comps, &[entry], usize::MAX);
            let end = every.iter().rposition(is_wanted).map_or(0, |last| last + 1);

            let listed = |skips| PacketIter::new(tile, &comps, &entry, &wanted, skips, usize::MAX);
            let (Some(read), Some(skipping)) = (listed(false), listed(true)) else {
                continue;
            };
            iterated += 1;
            assert_eq!(read.packets, every[..end], "{progression:?} case {case}");
            let mut number = 0;
            let mut left = every[..end].iter().filter(|id| is_wanted(id));
            for (id, skipped) in skipping.packets.iter().zip(&skipping.skipped) {
                number += skipped;
                stepped_over += skipped;
                assert_eq!(
                    *id, every[number],
                    "{progression:?} case {case} packet {number}"
                );
                number += 1;
                if is_wanted(id) {
                    assert_eq!(Some(id), left.next(), "{progression:?} case {case}");
                }
            }
            assert_eq!(left.next(), None, "{progression:?} case {case}");
            assert_eq!(number, end, "{progression:?} case {case}");
        }
        assert!(
            iterated > LEAST_ITERATED,
            "{progression:?} iterated {iterated}"
        );
        assert!(
            stepped_over > iterated,
            "{progression:?} skipped {stepped_over}"
        );
    }

    #[test]
    fn lrcp_packets_come_in_the_order_of_the_whole_list() {
        check(Progression::Lrcp);
    }

    #[test]
    fn rlcp_packets_come_in_the_order_of_the_whole_list() {
        check(Progression::Rlcp);
    }

    #[test]
    fn rpcl_packets_come_in_the_order_of_the_whole_list() {
        check(Progression::Rpcl);
    }

    #[test]
    fn pcrl_packets_come_in_the_order_of_the_whole_list() {
        check(Progression::Pcrl);
    }

    #[test]
    fn cprl_packets_come_in_the_order_of_the_whole_list() {
        check(Progression::Cprl);
    }
}
