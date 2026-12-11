//! A coarse grid over the open backdrops' sample regions: a primitive tests
//! the backdrops of the cells it meets, not all of them, so a window with
//! many frosted views (a list or a grid) stays proportional to what is
//! around the primitive rather than to every backdrop on screen.

use gpui::{Bounds, Pixels};

use super::rect_f32;

/// The smallest cell side, in points: a small backdrop shares a cell with
/// its neighbours.
const MIN_CELL: f32 = 64.0;

/// The most cells a grid has: a larger window coalesces its cells instead
/// of growing.
const MAX_CELLS: u32 = 1 << 12;

/// A region in more cells than this covers much of the grid: it goes in
/// `large` (tested by every query) instead of being repeated in every cell.
const LARGE_CELLS: u32 = 32;

/// A backdrop's region in a uniform grid of the window.
pub(super) struct Grid {
    /// The cell side, in points.
    cell: f32,
    /// The grid's top left (the union of the regions).
    origin: (f32, f32),
    columns: u32,
    rows: u32,
    /// The backdrops' indexes per cell (row major).
    cells: Vec<Vec<u32>>,
    /// The backdrops too large to repeat in every cell they cover.
    large: Vec<u32>,
}

impl Grid {
    /// A grid over `regions`, all inside `union`.
    pub(super) fn new(
        union: Bounds<Pixels>,
        regions: impl Iterator<Item = Bounds<Pixels>>,
    ) -> Option<Grid> {
        let (x, y, w, h) = rect_f32(&union);
        if !(w > 0.0 && h > 0.0) {
            return None;
        }
        // Coalesce cells until the grid fits, so a huge window is coarse
        // rather than has millions of cells.
        let mut cell = MIN_CELL;
        let (columns, rows) = loop {
            let columns = ((w / cell).ceil() as u32).max(1);
            let rows = ((h / cell).ceil() as u32).max(1);
            if columns.saturating_mul(rows) <= MAX_CELLS || cell >= w.max(h) {
                break (columns, rows);
            }
            cell *= 2.0;
        };
        let mut cells = vec![Vec::new(); (columns as usize) * (rows as usize)];
        let mut large = Vec::new();
        for (index, region) in regions.enumerate() {
            let (x0, y0, x1, y1) = cell_range(region, (x, y), cell, columns, rows);
            if (x1 - x0 + 1).saturating_mul(y1 - y0 + 1) > LARGE_CELLS {
                large.push(index as u32);
                continue;
            }
            for row in y0..=y1 {
                for column in x0..=x1 {
                    cells[(row * columns + column) as usize].push(index as u32);
                }
            }
        }
        Some(Grid {
            cell,
            origin: (x, y),
            columns,
            rows,
            cells,
            large,
        })
    }

    /// How many cells `bounds` meets.
    pub(super) fn cell_count(&self, bounds: &Bounds<Pixels>) -> u32 {
        let (x0, y0, x1, y1) = self.cell_range(bounds);
        (x1 - x0 + 1).saturating_mul(y1 - y0 + 1)
    }

    /// Calls `f` with the indexes of the cells `bounds` meets, and of every
    /// large region. An index in more than one cell is passed more than
    /// once: the caller tells the repeats apart (a query stamp).
    pub(super) fn for_each(&self, bounds: &Bounds<Pixels>, mut f: impl FnMut(u32)) {
        let (x0, y0, x1, y1) = self.cell_range(bounds);
        for row in y0..=y1 {
            for column in x0..=x1 {
                for &index in &self.cells[(row * self.columns + column) as usize] {
                    f(index);
                }
            }
        }
        for &index in &self.large {
            f(index);
        }
    }

    fn cell_range(&self, bounds: &Bounds<Pixels>) -> (u32, u32, u32, u32) {
        cell_range(*bounds, self.origin, self.cell, self.columns, self.rows)
    }
}

/// The first and last column and row `bounds` meets in a grid.
fn cell_range(
    bounds: Bounds<Pixels>,
    origin: (f32, f32),
    cell: f32,
    columns: u32,
    rows: u32,
) -> (u32, u32, u32, u32) {
    let (x, y, w, h) = rect_f32(&bounds);
    let column = |value: f32| {
        (((value - origin.0) / cell).floor().max(0.0) as u32).min(columns.saturating_sub(1))
    };
    let row = |value: f32| {
        (((value - origin.1) / cell).floor().max(0.0) as u32).min(rows.saturating_sub(1))
    };
    (
        column(x),
        row(y),
        column(x + w.max(0.0)),
        row(y + h.max(0.0)),
    )
}

#[cfg(test)]
mod tests {
    use gpui::{Bounds, Pixels, point, px, size};

    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }

    #[test]
    fn a_query_meets_only_the_cells_it_is_in() {
        let grid = Grid::new(
            rect(0.0, 0.0, 800.0, 40.0),
            [rect(0.0, 0.0, 10.0, 10.0), rect(600.0, 0.0, 10.0, 10.0)].into_iter(),
        )
        .unwrap();
        let mut seen = Vec::new();
        grid.for_each(&rect(2.0, 2.0, 2.0, 2.0), |index| seen.push(index));
        assert_eq!(seen, vec![0]);
        let mut seen = Vec::new();
        grid.for_each(&rect(602.0, 2.0, 2.0, 2.0), |index| seen.push(index));
        assert_eq!(seen, vec![1]);
    }

    #[test]
    fn a_region_over_many_cells_is_tested_everywhere() {
        let grid = Grid::new(
            rect(0.0, 0.0, 4000.0, 4000.0),
            [rect(0.0, 0.0, 4000.0, 4000.0), rect(10.0, 10.0, 10.0, 10.0)].into_iter(),
        )
        .unwrap();
        let mut seen = Vec::new();
        grid.for_each(&rect(3990.0, 3990.0, 5.0, 5.0), |index| seen.push(index));
        assert_eq!(seen, vec![0]);
    }
}
