//! `backdropFilter`: what is behind a view, sampled and filtered offscreen.
//!
//! GPUI paints straight to the window: it has no offscreen target, and its
//! `render_to_image` exists only in tests. So a view whose style has
//! `backdropFilter` cannot read the pixels painted under it. This module
//! records what the surface paints instead: each primitive drawn through
//! [`PaintWindow`] (the door [`DrawCx::paint`] hands out) is logged with the
//! clip it was drawn under, one shared log per frame, and only if it meets
//! the sample region of some backdrop of this frame. A window with many
//! frosted views (a list, a grid) puts those regions in a coarse grid, so a
//! primitive tests the backdrops around it rather than all of them.
//!
//! When the traversal reaches a view with `backdropFilter`, [`finish`] takes
//! the log up to that point (exactly what was painted under the view),
//! replays it into a small transparent `tiny-skia` pixmap at a reduced
//! sample scale, applies the style's filters in their order (blur, color
//! matrices, drop shadows: the app's own `backdropFilter`, never a radius of
//! this backend's), bakes in the element's opacity and color filters, and
//! uploads it as a GPUI image. [`draw`], called by
//! [`crate::decor::draw_background`] before the view's background, paints
//! that image back, clipped to the view's rounded border box.
//!
//! The image is cached in [`ViewState::backdrop`] with a key of the sample
//! region, the filters, the element's opacity and color matrix and a hash
//! of the logged primitives: a frame that changes nothing under the view
//! reuses it. Scrolling or animating what is behind the view changes the
//! logged primitives, so the image is made again; scrolling the view itself
//! moves its sample region and does the same.
//!
//! Some content GPUI paints cannot be replayed here (an emoji bitmap, a
//! GPUI element hosted by `crate::native`, a `paint_svg` sprite, another
//! surface's content). The image starts from the window color, so painting
//! it over such content would erase it. A backdrop whose view box meets
//! any such content is therefore not drawn in that frame: the view shows
//! what is really behind it, unblurred, and [`finish`] logs it at debug
//! level. The rest of the limits: a backdrop that is not axis-aligned
//! (rotated, skewed, projected) is not drawn; a quad's gradient background
//! (NSH draws its own gradients as images) also skips the backdrop, and a
//! dashed quad border is replayed solid; content in another surface (or the
//! host's, in a transparent window) is not behind the surface and is not
//! sampled.

mod filters;
mod grid;
mod paint;
mod replay;

use std::{
    rc::Rc,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use filters::{apply_filters, apply_matrix, scale_alpha};
use gpui::{
    Bounds, BoxShadow, FillRule, FontId, GlyphId, Hsla, Pixels, Point, RenderImage, point, px, size,
};
use grid::Grid;
use nsh_core::{Color, Filter, NodeId, ViewStyle};
pub(crate) use paint::PaintWindow;
use replay::rasterize;
use rustc_hash::FxHashMap;
use tiny_skia as sk;

use crate::{
    decor::shape,
    geom::Mat4,
    image::Texture,
    render::DrawCx,
    surface::Surface,
    view::{NshView, ViewState},
};

/// The largest sample pixmap: larger backdrops (or regions) are sampled at a
/// lower resolution first, and not drawn at all once [`MAX_DOWNSAMPLE`] is
/// reached (with a debug log), rather than spend a frame on pixels no one
/// sees.
const MAX_PIXELS: u32 = 1_000_000;

/// The most a sample can be reduced before the region is skipped.
const MAX_DOWNSAMPLE: u32 = 16;

/// The backdrops a frame needs before a spatial grid is worth building.
const GRID_MIN_ACTIVES: usize = 8;

/// The bytes of decoded images kept for one frame's replays: a list that
/// shows the same picture (icons, avatars) then converts it once, not once
/// per view and per backdrop.
const MAX_IMAGE_CACHE: usize = 16 * 1024 * 1024;

/// The largest sample pixmap kept for reuse. A bigger one is made again on
/// the next miss (the texture stays): a view's cache then holds the image
/// it draws, not a second copy of its pixels.
const MAX_KEPT_PIXMAP: usize = 1 << 20;

/// An open recording's `end` (not finished yet).
const OPEN: usize = usize::MAX;

/// Counts the frames that look for backdrops: an image is drawn only in
/// the frame that finished it, so a view this frame could not sample
/// (turned away, too large, a failed allocation) shows no stale image.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether `backdropFilter` is drawn at run time: `NSH_BACKDROP=0` (or
/// `off`, `false`, `no`) turns it off in a build that has the feature.
fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("NSH_BACKDROP") {
        Ok(value) => !matches!(
            value.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        Err(_) => true,
    })
}

/// True if the style asks for a backdrop: its filters are not empty.
fn has_filters(style: &ViewStyle) -> bool {
    style
        .effects
        .as_deref()
        .is_some_and(|e| !e.backdrop_filters.is_empty())
}

/// A style change (`MountItem::ViewStyle`). The surface remembers that it
/// has to look for backdrops each frame; a view that drops its backdrop
/// filters drops the image it cached.
pub(crate) fn style_changed(surface: &Surface, view: &NshView, old: &ViewStyle, new: &ViewStyle) {
    if has_filters(new) {
        surface.has_backdrops.set(true);
    } else if has_filters(old) {
        view.state_mut().backdrop = None;
    }
}

/// A cached blurred backdrop.
#[derive(Default)]
pub(crate) struct Cache {
    /// What it was made from (`None`: nothing made yet).
    key: Option<Key>,
    /// The image painted, and the region of the window it covers
    /// (points).
    texture: Option<Texture>,
    region: Bounds<Pixels>,
    /// The pixmap it was made in, to reuse when the region keeps its
    /// size (only while it is small enough to be worth keeping).
    pixmap: Option<sk::Pixmap>,
    /// The [`Recorder::frame`] it was finished in: an image is only drawn
    /// in the frame that made or reused it, never stale.
    frame: u64,
    /// True while the view was last skipped because content under it
    /// cannot be sampled ([`Recorder::unsampled`]): its debug log is written
    /// once per such run, not every frame.
    skipped: bool,
}

/// A cached backdrop's inputs.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    /// The sample region, in sample pixels.
    px: [i32; 4],
    /// Sample pixels per point.
    sample: f32,
    /// The view's transform scale (blur radii scale with it).
    scale: f32,
    /// The style's filters.
    filters: u64,
    /// The element's (and its ancestors') opacity and color matrix.
    opacity: f32,
    matrix: u64,
    /// The window color the sample starts from.
    base: u32,
    /// The glyph outlines in use (`canvas::fonts_epoch`).
    fonts: u64,
    /// The primitives logged under the view.
    content: u64,
}

/// The clip a primitive was drawn under (window coordinates).
#[derive(Clone)]
pub(crate) struct Clip {
    /// The rectangle clip.
    pub(crate) bounds: Bounds<Pixels>,
    /// The exact clip, when rounded or not axis-aligned.
    pub(crate) polygon: Option<Rc<[shape::Pt]>>,
    /// Its shape hashed once (window coordinates): the same points go into
    /// every primitive's content hash, and a rounded clip can have many
    /// primitives.
    hash: u64,
}

impl Clip {
    /// The clip `bounds` cut to `polygon`.
    pub(crate) fn new(bounds: Bounds<Pixels>, polygon: Option<Rc<[shape::Pt]>>) -> Clip {
        let mut hash = hash_bounds(HASH_START, &bounds);
        if let Some(polygon) = &polygon {
            for &(x, y) in polygon.iter() {
                hash = hash_f32(hash, x);
                hash = hash_f32(hash, y);
            }
        }
        Clip {
            bounds,
            polygon,
            hash,
        }
    }

    fn key(&self, origin: (f32, f32), sample: f32) -> ClipKey {
        let (x, y, w, h) = rect_f32(&self.bounds);
        ClipKey {
            rect: [
                ((x - origin.0) * sample).floor() as i32,
                ((y - origin.1) * sample).floor() as i32,
                ((x + w - origin.0) * sample).ceil() as i32,
                ((y + h - origin.1) * sample).ceil() as i32,
            ],
            polygon: self
                .polygon
                .as_ref()
                .map_or(0, |p| Rc::as_ptr(p) as *const u8 as usize),
        }
    }

    /// The hash of its shape, folded into a cached image's content hash.
    fn content_hash(&self) -> u64 {
        self.hash
    }
}

/// The identity of a clip's mask in one replay.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ClipKey {
    /// Left, top, right, bottom in sample pixels.
    rect: [i32; 4],
    /// The polygon's address (0: none). Every op's polygons stay alive in
    /// the frame's log for the whole replay, so their addresses are unique
    /// there; masks are not kept across replays.
    polygon: usize,
}

/// A primitive drawn under a clip.
struct Logged {
    /// Where it is (window points): what decides whether a backdrop wants
    /// it.
    bounds: Bounds<Pixels>,
    clip: Clip,
    kind: Kind,
}

enum Kind {
    Quad {
        bounds: Bounds<Pixels>,
        radii: [f32; 4],
        background: Option<Hsla>,
        border_widths: [f32; 4],
        border_color: Hsla,
    },
    Path {
        contours: Vec<Vec<shape::Pt>>,
        rule: FillRule,
        color: Hsla,
    },
    Image {
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corners: [f32; 4],
        image: Arc<RenderImage>,
        frame: usize,
    },
    Glyph {
        origin: Point<Pixels>,
        font: FontId,
        glyph: GlyphId,
        size: Pixels,
        color: Hsla,
    },
    Shadow {
        bounds: Bounds<Pixels>,
        radii: [f32; 4],
        shadow: BoxShadow,
        inset: bool,
    },
}

/// One backdrop of this frame.
#[derive(Clone, Copy)]
struct Active {
    /// The view it belongs to (`finish` finds it).
    id: NodeId,
    /// The view's box, in window points: where its image shows. Content
    /// this module cannot sample that meets it skips the backdrop.
    view: Bounds<Pixels>,
    /// The region sampled, in window points (how big the image is).
    region: Bounds<Pixels>,
    /// The same region in sample pixels.
    px: [i32; 4],
    /// Sample pixels per point.
    sample: f32,
    /// The view's transform scale (how much a point of the style is in the
    /// window: filters scale with the view).
    view_scale: f32,
    /// `ops.len()` when it finished.
    end: usize,
    /// The primitives logged under it.
    hash: u64,
    /// True once content this module cannot replay was painted over the
    /// view's box ([`Recorder::unsampled`]): its image would erase that
    /// content, so it is not drawn this frame.
    unsampled: bool,
}

/// The primitives of this frame and the backdrops waiting for them.
pub(crate) struct Recorder {
    active: Vec<Active>,
    ops: Vec<Logged>,
    /// Decoded images the replays of this frame use, by
    /// `(RenderImage::id, frame)`.
    images: ImageCache,
    /// Every open backdrop's region in one box: most primitives miss it and
    /// skip the per-backdrop test.
    union: Option<Bounds<Pixels>>,
    /// The open backdrops in a coarse grid, when there are enough of them
    /// for the per-backdrop test to matter (large windows, many cards).
    grid: Option<Grid>,
    /// Each backdrop's index by view id: `finish` finds it in constant time.
    ids: FxHashMap<NodeId, usize>,
    /// `queried[index]` is the last query that tested that backdrop, so an
    /// index in several grid cells is tested once.
    queried: Vec<u64>,
    /// The query counter ([`Recorder::queried`]).
    queries: u64,
    /// The window color the sample starts from.
    base: Color,
    /// The window's scale factor.
    scale: f32,
    /// Milliseconds spent making images this frame, for a debug log.
    spent: f64,
    /// Images made this frame.
    updates: u32,
    /// This frame's token ([`FRAME`]): the images finished in it.
    frame: u64,
}

/// GPUI images as tiny-skia pixmaps, decoded once per frame: a picture
/// drawn by several views (or under several backdrops) is converted once.
#[derive(Default)]
struct ImageCache {
    sources: FxHashMap<(u64, usize), sk::Pixmap>,
    bytes: usize,
}

impl ImageCache {
    /// The pixels of `image`'s frame, converted (BGRA, straight, to
    /// tiny-skia's premultiplied RGBA).
    fn source(&mut self, image: &Arc<RenderImage>, frame: usize) -> Option<&sk::Pixmap> {
        let key = (image.id.0 as u64, frame);
        if !self.sources.contains_key(&key) {
            let size = image.size(frame);
            let (width, height) = (size.width.0.max(0) as u32, size.height.0.max(0) as u32);
            let source =
                crate::canvas::premultiplied(width, height, image.as_bytes(frame).unwrap_or(&[]))
                    .ok()?;
            let bytes = source.data().len();
            if self.bytes + bytes > MAX_IMAGE_CACHE {
                // One frame of replaying more images than this keeps the
                // newest ones only: the pictures not kept are converted
                // again if a later replay meets them.
                self.sources.clear();
                self.bytes = 0;
            }
            self.bytes += bytes;
            self.sources.insert(key, source);
        }
        self.sources.get(&key)
    }

    fn clear(&mut self) {
        self.sources.clear();
        self.bytes = 0;
    }
}

impl Default for Recorder {
    fn default() -> Self {
        Recorder {
            active: Vec::new(),
            ops: Vec::new(),
            images: ImageCache::default(),
            union: None,
            grid: None,
            ids: FxHashMap::default(),
            queried: Vec::new(),
            queries: 0,
            base: Color(0),
            scale: 1.0,
            spent: 0.0,
            updates: 0,
            frame: 0,
        }
    }
}

impl Recorder {
    /// True when no backdrop of this frame is still recording: the paint
    /// hooks then do nothing.
    pub(crate) fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    fn reset(&mut self, base: Color, scale: f32) {
        self.active.clear();
        self.ops.clear();
        self.images.clear();
        self.union = None;
        self.grid = None;
        self.ids.clear();
        self.queried.clear();
        self.queries = 0;
        self.base = base;
        self.scale = scale;
        self.spent = 0.0;
        self.updates = 0;
    }

    /// Folds a primitive into `index`'s hash if the query has not tested it
    /// and its region meets `bounds`.
    fn meets(
        &mut self,
        index: usize,
        query: u64,
        bounds: &Bounds<Pixels>,
        contribution: u64,
        clip_hash: u64,
    ) -> bool {
        if self.queried.len() <= index {
            self.queried.resize(index + 1, 0);
        }
        if self.queried[index] == query {
            return false;
        }
        self.queried[index] = query;
        let active = &mut self.active[index];
        if active.end != OPEN || !active.region.intersects(bounds) {
            return false;
        }
        // The hash covers what is drawn (the clip included) and only what
        // a backdrop's region reaches.
        active.hash = hash_u64(active.hash, contribution);
        active.hash = hash_u64(active.hash, clip_hash);
        true
    }

    /// Marks the backdrops whose view box `bounds` meets as unable to
    /// sample what is about to be painted there (an emoji bitmap, a
    /// `paint_svg` sprite, a hosted GPUI element): their images start from
    /// the window color and would erase it, so they are not drawn.
    pub(crate) fn unsampled(&mut self, bounds: Bounds<Pixels>) {
        if self.active.is_empty() || bounds.is_empty() {
            return;
        }
        if self.union.is_some_and(|union| !union.intersects(&bounds)) {
            return;
        }
        let query = self.next_query();
        let grid = self.grid.take();
        match &grid {
            Some(grid) if grid.cell_count(&bounds) * 2 < self.active.len() as u32 => {
                grid.for_each(&bounds, &mut |index| {
                    self.mark_unsampled(index as usize, query, &bounds);
                });
            }
            _ => {
                for index in 0..self.active.len() {
                    self.mark_unsampled(index, query, &bounds);
                }
            }
        }
        self.grid = grid;
    }

    /// The next query's stamp: nonzero, so a fresh `queried` (all zero)
    /// never matches it.
    fn next_query(&mut self) -> u64 {
        self.queries = self.queries.wrapping_add(1);
        if self.queries == 0 {
            self.queries = 1;
        }
        self.queries
    }

    /// Marks `index` if the query has not tested it and its view meets
    /// `bounds`.
    fn mark_unsampled(&mut self, index: usize, query: u64, bounds: &Bounds<Pixels>) {
        if self.queried.len() <= index {
            self.queried.resize(index + 1, 0);
        }
        if self.queried[index] == query {
            return;
        }
        self.queried[index] = query;
        let active = &mut self.active[index];
        if active.end == OPEN && active.view.intersects(bounds) {
            active.unsampled = true;
        }
    }

    /// Logs a filled path: `contours` are in window points.
    pub(crate) fn path(
        &mut self,
        contours: &[Vec<shape::Pt>],
        rule: FillRule,
        color: Hsla,
        clip: &Clip,
    ) {
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for contour in contours {
            for &(x, y) in contour {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        if x0 > x1 {
            return;
        }
        let bounds = Bounds::new(point(px(x0), px(y0)), size(px(x1 - x0), px(y1 - y0)));
        // Copy the contours only for a backdrop that reaches them.
        if self.active.is_empty() || self.union.is_some_and(|union| !union.intersects(&bounds)) {
            return;
        }
        self.push(
            Kind::Path {
                contours: contours.to_vec(),
                rule,
                color,
            },
            bounds,
            clip,
        );
    }

    /// Logs `kind` if it meets a backdrop of this frame.
    fn push(&mut self, kind: Kind, bounds: Bounds<Pixels>, clip: &Clip) {
        if self.active.is_empty() || bounds.is_empty() {
            return;
        }
        if self.union.is_some_and(|union| !union.intersects(&bounds)) {
            return;
        }
        let contribution = kind.hash(HASH_START);
        let clip_hash = clip.content_hash();
        let mut meets = false;
        let query = self.next_query();
        let grid = self.grid.take();
        match &grid {
            Some(grid) if grid.cell_count(&bounds) * 2 < self.active.len() as u32 => {
                grid.for_each(&bounds, &mut |index| {
                    meets |= self.meets(index as usize, query, &bounds, contribution, clip_hash);
                });
            }
            _ => {
                for index in 0..self.active.len() {
                    meets |= self.meets(index, query, &bounds, contribution, clip_hash);
                }
            }
        }
        self.grid = grid;
        if meets {
            self.ops.push(Logged {
                bounds,
                clip: clip.clone(),
                kind,
            });
        }
    }
}

impl Kind {
    /// What the primitive's own fields contribute to a backdrop's hash
    /// (the clip is folded in by [`Recorder::push`]).
    fn hash(&self, mut hash: u64) -> u64 {
        match self {
            Kind::Quad {
                bounds,
                radii,
                background,
                border_widths,
                border_color,
            } => {
                hash = hash_bounds(hash, bounds);
                for r in radii {
                    hash = hash_f32(hash, *r);
                }
                if let Some(c) = background {
                    hash = hash_hsla(hash, *c);
                }
                for w in border_widths {
                    hash = hash_f32(hash, *w);
                }
                hash_hsla(hash, *border_color)
            }
            Kind::Path {
                contours,
                rule,
                color,
            } => {
                hash = hash_u64(
                    hash,
                    match rule {
                        FillRule::EvenOdd => 1,
                        FillRule::NonZero => 2,
                    },
                );
                hash = hash_hsla(hash, *color);
                hash = hash_u64(hash, contours.len() as u64);
                for contour in contours {
                    hash = hash_u64(hash, contour.len() as u64);
                    for &(x, y) in contour {
                        hash = hash_f32(hash, x);
                        hash = hash_f32(hash, y);
                    }
                }
                hash
            }
            Kind::Image {
                bounds,
                image_bounds,
                corners,
                image,
                frame,
            } => {
                hash = hash_bounds(hash, bounds);
                hash = hash_bounds(hash, image_bounds);
                for c in corners {
                    hash = hash_f32(hash, *c);
                }
                hash = hash_u64(hash, image.id.0 as u64);
                hash_u64(hash, *frame as u64)
            }
            Kind::Glyph {
                origin,
                font,
                glyph,
                size,
                color,
            } => {
                hash = hash_f32(hash, f32::from(origin.x));
                hash = hash_f32(hash, f32::from(origin.y));
                hash = hash_u64(hash, font.0 as u64);
                hash = hash_u64(hash, glyph.0 as u64);
                hash = hash_f32(hash, f32::from(*size));
                hash_hsla(hash, *color)
            }
            Kind::Shadow {
                bounds,
                radii,
                shadow,
                inset,
            } => {
                hash = hash_bounds(hash, bounds);
                for r in radii {
                    hash = hash_f32(hash, *r);
                }
                hash = hash_hsla(hash, shadow.color);
                hash = hash_f32(hash, f32::from(shadow.offset.x));
                hash = hash_f32(hash, f32::from(shadow.offset.y));
                hash = hash_f32(hash, f32::from(shadow.blur_radius));
                hash = hash_f32(hash, f32::from(shadow.spread_radius));
                hash_u64(hash, *inset as u64)
            }
        }
    }
}

/// Samples the tree's backdrops for this frame: their regions are known
/// before any of them is painted, so the primitives under them can be
/// logged on the way.
pub(crate) fn begin(
    cx: &mut DrawCx<'_>,
    root: &NshView,
    origin: (f32, f32),
    background: Option<Color>,
    has: bool,
) {
    if !enabled() || !has {
        // No app has asked for a backdrop: no scan, no allocation, and no
        // frame counter (the caches are none).
        return;
    }
    cx.recorder.frame = FRAME.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    // Images made for a previous frame that were replaced drop out of
    // GPUI's atlases here.
    crate::image::release_textures(cx);
    let base = background.unwrap_or(Color(0));
    cx.recorder.reset(base, cx.scale);
    let world = crate::render::root_matrix(root, origin);
    scan(cx, root, world);
    let (union, ids, count, grid) = {
        let active = &cx.recorder.active;
        let union = active
            .iter()
            .map(|active| active.region)
            .reduce(union_bounds);
        let ids = active
            .iter()
            .enumerate()
            .map(|(index, active)| (active.id, index))
            .collect();
        let grid = if active.len() > GRID_MIN_ACTIVES {
            union.and_then(|union| Grid::new(union, active.iter().map(|active| active.region)))
        } else {
            None
        };
        (union, ids, active.len(), grid)
    };
    cx.recorder.union = union;
    cx.recorder.ids = ids;
    cx.recorder.queried.clear();
    cx.recorder.queried.resize(count, 0);
    cx.recorder.queries = 0;
    cx.recorder.grid = grid;
}

/// The box holding both `a` and `b`.
fn union_bounds(a: Bounds<Pixels>, b: Bounds<Pixels>) -> Bounds<Pixels> {
    let (ax, ay, aw, ah) = rect_f32(&a);
    let (bx, by, bw, bh) = rect_f32(&b);
    let (x, y) = (ax.min(bx), ay.min(by));
    Bounds::new(
        point(px(x), px(y)),
        size(
            px((ax + aw).max(bx + bw) - x),
            px((ay + ah).max(by + bh) - y),
        ),
    )
}

fn scan(cx: &mut DrawCx<'_>, view: &NshView, world: Mat4) {
    {
        let state = view.state();
        if state.style.hidden || state.concealed || state.opacity() <= 0.0 {
            return;
        }
        if crate::decor::backface_away(&state, &world) {
            return;
        }
        if has_filters(&state.style)
            && let Some(sample) = sample_of(&state, &world, cx.scale)
        {
            cx.recorder.active.push(Active {
                id: state.id,
                view: sample.view,
                region: sample.region,
                px: sample.px,
                sample: sample.sample,
                view_scale: sample.scale,
                end: OPEN,
                hash: HASH_START,
                unsampled: false,
            });
        }
    }
    view.with_children(|children| {
        for child in children {
            let local = view.state().child_matrix(&child.state());
            scan(cx, child, Mat4::mul(&local, &world));
        }
    });
}

/// Where a view is sampled from.
struct Sample {
    /// The view's box, in window points (where its image shows).
    view: Bounds<Pixels>,
    /// The view's transform scale (blur radii scale with it).
    scale: f32,
    /// The region sampled, in window points.
    region: Bounds<Pixels>,
    /// The region in sample pixels.
    px: [i32; 4],
    /// Sample pixels per point.
    sample: f32,
}

/// Where `view` is sampled from: its transform scale, the view's box, the
/// region (window points), the region in sample pixels and the sample
/// pixels per point. `None` where it is turned away from the viewer, or too
/// large to sample.
fn sample_of(state: &ViewState, world: &Mat4, window_scale: f32) -> Option<Sample> {
    if !world.is_affine() {
        return None;
    }
    let [a, b, c, d, _, _] = world.affine();
    if b.abs() > 1e-6 || c.abs() > 1e-6 || a == 0.0 || d == 0.0 {
        return None;
    }
    let view_scale = (a * a + b * b).sqrt().max((c * c + d * d).sqrt()).abs();
    let filters = state.style.effects.as_deref()?.backdrop_filters.as_slice();
    let spread = spread(filters, view_scale);
    let (w, h) = (state.frame.size.width.0, state.frame.size.height.0);
    let (x, y, w, h) = world.bounds(0.0, 0.0, w, h)?;
    if !(w > 0.0 && h > 0.0) || !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite()
    {
        return None;
    }
    let view = Bounds::new(point(px(x), px(y)), size(px(w), px(h)));
    let region = Bounds::new(
        point(px(x - spread), px(y - spread)),
        size(px(w + 2.0 * spread), px(h + 2.0 * spread)),
    );
    // A Gaussian of deviation r shows nothing past 3r; sample at enough
    // pixels per point for the smallest blur, reducing resolution where
    // the blur is wide (a blur hides the detail anyway).
    let sigma = filters
        .iter()
        .filter_map(|f| match f {
            Filter::Blur(r) => Some(r.0 * view_scale * window_scale),
            _ => None,
        })
        .map(|s| s * s)
        .sum::<f32>()
        .sqrt();
    let mut downsample = 1u32;
    while downsample < 8 && sigma / downsample as f32 > 2.0 {
        downsample *= 2;
    }
    let (x, y, w, h) = rect_f32(&region);
    loop {
        let sample = window_scale / downsample as f32;
        let px = [
            (x * sample).floor() as i32,
            (y * sample).floor() as i32,
            ((x + w) * sample).ceil() as i32,
            ((y + h) * sample).ceil() as i32,
        ];
        let (pw, ph) = ((px[2] - px[0]).max(0) as u64, (px[3] - px[1]).max(0) as u64);
        if pw == 0 || ph == 0 {
            return None;
        }
        if pw * ph <= MAX_PIXELS as u64 {
            return Some(Sample {
                view,
                scale: view_scale,
                region,
                px,
                sample,
            });
        }
        if downsample >= MAX_DOWNSAMPLE {
            log::debug!("backdrop: a {pw}×{ph} sample is too large: not drawn");
            return None;
        }
        downsample *= 2;
    }
}

/// How far past the view its backdrop reaches: three deviations of every
/// blur, and a drop shadow's offset and blur.
fn spread(filters: &[Filter], view_scale: f32) -> f32 {
    filters
        .iter()
        .map(|f| match *f {
            Filter::Blur(r) => 3.0 * r.0 * view_scale,
            Filter::DropShadow {
                offset_x,
                offset_y,
                blur,
                ..
            } => {
                // CSS's shadow blur is twice the Gaussian's deviation.
                offset_x.0.abs().max(offset_y.0.abs()) + 1.5 * blur.0 * view_scale
            }
            _ => 0.0,
        })
        .sum()
}

/// The traversal reached `view`, which the style gives a backdrop: make
/// its image from what was painted under it.
pub(crate) fn finish(cx: &mut DrawCx<'_>, view: &NshView) {
    if cx.recorder.active.is_empty() {
        return;
    }
    let id = view.id();
    let Some(&at) = cx.recorder.ids.get(&id) else {
        return;
    };
    if cx.recorder.active[at].end != OPEN {
        return;
    }
    let end = cx.recorder.ops.len();
    cx.recorder.active[at].end = end;
    let mut active = cx.recorder.active[at];
    active.end = end;
    if cx.culled() {
        return;
    }
    // The view's own background covers the image completely when it paints
    // opaque: after its color filters and opacity ([`DrawCx::color`], which
    // is what `draw_background` fills with) its alpha is 1. Nothing to
    // sample then.
    if cx.color(view.state().background()).a >= 1.0 {
        return;
    }
    if active.unsampled {
        // Content under the view (an emoji bitmap, a hosted element, a
        // `paint_svg` sprite) cannot be replayed: the image starts from the
        // window color and would erase it. Leave the view showing what is
        // really behind it, and keep the image for when it can be drawn.
        let mut state = view.state_mut();
        let cache = state
            .backdrop
            .get_or_insert_with(|| Box::new(Cache::default()));
        if !cache.skipped {
            log::debug!("backdrop: not drawn: content it cannot sample is under the view");
            cache.skipped = true;
        }
        return;
    }
    // The element's own group only: ancestors' opacity and color filters
    // are already in what was painted behind it (the sample), while the
    // element's own apply to the filtered backdrop too.
    let (filters_hash, opacity, matrix, any_filters) = {
        let state = view.state();
        let filters = state
            .style
            .effects
            .as_deref()
            .map_or(&[][..], |e| e.backdrop_filters.as_slice());
        (
            hash_filters(filters),
            state.opacity(),
            crate::decor::color_matrix(&state),
            !filters.is_empty(),
        )
    };
    if !any_filters {
        return;
    }
    let base = cx.recorder.base;
    let key = Key {
        px: active.px,
        sample: active.sample,
        scale: active.view_scale,
        filters: filters_hash,
        opacity,
        matrix: hash_matrix(matrix.as_ref()),
        base: base.0,
        fonts: crate::canvas::fonts_epoch(),
        content: active.hash,
    };
    let image_bounds = image_bounds(&active);
    let hit = {
        let state = view.state();
        state.backdrop.as_deref().is_some_and(|cache| {
            cache.key == Some(key) && cache.texture.is_some() && cache.region == image_bounds
        })
    };
    if hit {
        if let Some(cache) = view.state_mut().backdrop.as_mut() {
            cache.frame = cx.recorder.frame;
            cache.skipped = false;
        }
        return;
    }
    let filters = view
        .state()
        .style
        .effects
        .as_deref()
        .map(|e| e.backdrop_filters.clone())
        .unwrap_or_default();
    let system = cx.app.text_system().clone();
    let started = Instant::now();
    let recorded = &mut cx.recorder;
    let ops = &recorded.ops[..active.end];
    let images = &mut recorded.images;
    let mut state = view.state_mut();
    let cache = state
        .backdrop
        .get_or_insert_with(|| Box::new(Cache::default()));
    let reuse = cache.pixmap.take().filter(|p| {
        p.width() == (active.px[2] - active.px[0]) as u32
            && p.height() == (active.px[3] - active.px[1]) as u32
    });
    let Some(mut pixmap) = rasterize(ops, &active, base, &system, reuse, images) else {
        return;
    };
    apply_filters(&mut pixmap, &filters, active.view_scale, active.sample);
    if let Some(matrix) = &matrix {
        apply_matrix(&mut pixmap, matrix);
    }
    scale_alpha(&mut pixmap, opacity);
    let Some(image) = upload(&pixmap) else {
        return;
    };
    cache.key = Some(key);
    cache.texture = Some(Texture::new(image));
    cache.region = image_bounds;
    cache.pixmap = (pixmap.data().len() <= MAX_KEPT_PIXMAP).then_some(pixmap);
    cache.frame = cx.recorder.frame;
    cache.skipped = false;
    cx.recorder.spent += started.elapsed().as_secs_f64() * 1e3;
    cx.recorder.updates += 1;
}

/// Paints a view's cached backdrop under its background: the image covers
/// the region sampled, shown through the view's rounded box.
///
/// GPUI clips an image to a content-mask rectangle and rounded corners,
/// not to a convex polygon: like every image (see [`DrawCx::clip_rounded`]),
/// a backdrop nested in more than one rounded clip follows the innermost
/// one; the clip's rectangle still cuts it.
pub(crate) fn draw(cx: &mut DrawCx<'_>, state: &ViewState) {
    let Some(cache) = state.backdrop.as_deref() else {
        return;
    };
    let Some(texture) = cache.texture.as_ref() else {
        return;
    };
    if cache.frame != cx.recorder.frame {
        return;
    }
    let (w, h) = (state.frame.size.width.0, state.frame.size.height.0);
    if w <= 0.0 || h <= 0.0 || cx.culled() {
        return;
    }
    let k = cx.transform_scale();
    let (bounds, corners) = cx.clip_rounded(
        cx.rect(0.0, 0.0, w, h),
        crate::render::corners(state.radii(), k),
    );
    if bounds.size.width <= px(0.0) || bounds.size.height <= px(0.0) {
        return;
    }
    let region = cache.region;
    let image = texture.image().clone();
    cx.paint(|window, _| {
        if let Err(e) = window.paint_image(bounds, region, corners, image, 0, false) {
            log::debug!("backdrop: cannot paint: {e}");
        }
    });
}

/// The frame's paint is over: forget what did not finish, and report what
/// it cost.
pub(crate) fn end(cx: &mut DrawCx<'_>) {
    if cx.recorder.updates > 0 {
        log::debug!(
            target: "nsh::perf",
            "backdrop: {} image(s), {:.2} ms",
            cx.recorder.updates,
            cx.recorder.spent
        );
    }
    cx.recorder.active.clear();
    cx.recorder.ops.clear();
    cx.recorder.images.clear();
    cx.recorder.grid = None;
    cx.recorder.ids.clear();
    cx.recorder.queried.clear();
    cx.recorder.queries = 0;
    cx.recorder.spent = 0.0;
    cx.recorder.updates = 0;
}

/// The region the image covers, in window points.
fn image_bounds(active: &Active) -> Bounds<Pixels> {
    Bounds::new(
        point(
            px(active.px[0] as f32 / active.sample),
            px(active.px[1] as f32 / active.sample),
        ),
        size(
            px((active.px[2] - active.px[0]) as f32 / active.sample),
            px((active.px[3] - active.px[1]) as f32 / active.sample),
        ),
    )
}

/// The pixels as straight BGRA (GPUI's images), `None` where transparent.
fn upload(pixmap: &sk::Pixmap) -> Option<Arc<RenderImage>> {
    let width = pixmap.width() as usize;
    let height = pixmap.height() as usize;
    let mut buf = Vec::with_capacity(width * height * 4);
    let mut any = false;
    for p in pixmap.pixels() {
        if p.alpha() == 0 {
            buf.extend_from_slice(&[0; 4]);
            continue;
        }
        any = true;
        let c = p.demultiply();
        buf.extend_from_slice(&[c.blue(), c.green(), c.red(), p.alpha()]);
    }
    if !any {
        return None;
    }
    let image = image::RgbaImage::from_raw(width as u32, height as u32, buf)?;
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(image)])))
}

// --- Small helpers -----------------------------------------------------------

/// The hashes of the style's filters, in order.
fn hash_filters(filters: &[Filter]) -> u64 {
    let mut hash = HASH_START;
    for filter in filters {
        match *filter {
            Filter::Blur(r) => {
                hash = hash_u64(hash, 1);
                hash = hash_f32(hash, r.0);
            }
            Filter::Brightness(v) => {
                hash = hash_u64(hash, 2);
                hash = hash_f32(hash, v);
            }
            Filter::Contrast(v) => {
                hash = hash_u64(hash, 3);
                hash = hash_f32(hash, v);
            }
            Filter::Grayscale(v) => {
                hash = hash_u64(hash, 4);
                hash = hash_f32(hash, v);
            }
            Filter::HueRotate(v) => {
                hash = hash_u64(hash, 5);
                hash = hash_f32(hash, v.0);
            }
            Filter::Invert(v) => {
                hash = hash_u64(hash, 6);
                hash = hash_f32(hash, v);
            }
            Filter::Opacity(v) => {
                hash = hash_u64(hash, 7);
                hash = hash_f32(hash, v);
            }
            Filter::Saturate(v) => {
                hash = hash_u64(hash, 8);
                hash = hash_f32(hash, v);
            }
            Filter::Sepia(v) => {
                hash = hash_u64(hash, 9);
                hash = hash_f32(hash, v);
            }
            Filter::DropShadow {
                offset_x,
                offset_y,
                blur,
                color,
            } => {
                hash = hash_u64(hash, 10);
                hash = hash_f32(hash, offset_x.0);
                hash = hash_f32(hash, offset_y.0);
                hash = hash_f32(hash, blur.0);
                hash = hash_u64(hash, color.0 as u64);
            }
        }
    }
    hash
}

fn hash_matrix(matrix: Option<&[f32; 20]>) -> u64 {
    let mut hash = HASH_START;
    if let Some(matrix) = matrix {
        for value in matrix {
            hash = hash_f32(hash, *value);
        }
    }
    hash
}

const HASH_START: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_u64(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(0x0000_0100_0000_01b3)
}

fn hash_f32(hash: u64, value: f32) -> u64 {
    hash_u64(hash, value.to_bits() as u64)
}

fn hash_hsla(hash: u64, color: Hsla) -> u64 {
    let mut hash = hash_f32(hash, color.h);
    hash = hash_f32(hash, color.s);
    hash = hash_f32(hash, color.l);
    hash_f32(hash, color.a)
}

fn hash_bounds(hash: u64, bounds: &Bounds<Pixels>) -> u64 {
    let (x, y, w, h) = rect_f32(bounds);
    let mut hash = hash_f32(hash, x);
    hash = hash_f32(hash, y);
    hash = hash_f32(hash, w);
    hash_f32(hash, h)
}

fn rect_f32(bounds: &Bounds<Pixels>) -> (f32, f32, f32, f32) {
    (
        f32::from(bounds.origin.x),
        f32::from(bounds.origin.y),
        f32::from(bounds.size.width),
        f32::from(bounds.size.height),
    )
}

#[cfg(test)]
mod tests {
    use gpui::TextSystem;

    use super::{filters::blur_rgba, *};

    fn system() -> TextSystem {
        TextSystem::new(Arc::new(gpui::NoopTextSystem::new()))
    }

    fn active(rect: [i32; 4], sample: f32) -> Active {
        let region = Bounds::new(
            point(px(rect[0] as f32 / sample), px(rect[1] as f32 / sample)),
            size(
                px((rect[2] - rect[0]) as f32 / sample),
                px((rect[3] - rect[1]) as f32 / sample),
            ),
        );
        Active {
            id: 1,
            view: region,
            region,
            px: rect,
            sample,
            view_scale: 1.0,
            end: 0,
            hash: HASH_START,
            unsampled: false,
        }
    }

    fn clip() -> Clip {
        Clip::new(
            Bounds::new(point(px(-100.0), px(-100.0)), size(px(1000.0), px(1000.0))),
            None,
        )
    }

    fn quad(x: f32, y: f32, w: f32, h: f32, color: Hsla) -> Logged {
        let bounds = Bounds::new(point(px(x), px(y)), size(px(w), px(h)));
        Logged {
            bounds,
            clip: clip(),
            kind: Kind::Quad {
                bounds,
                radii: [0.0; 4],
                background: Some(color),
                border_widths: [0.0; 4],
                border_color: gpui::transparent_black(),
            },
        }
    }

    fn image_op(bytes: Vec<u8>, w: u32, h: u32, bounds: Bounds<Pixels>) -> Logged {
        let image = image::RgbaImage::from_raw(w, h, bytes).unwrap();
        Logged {
            bounds,
            clip: clip(),
            kind: Kind::Image {
                bounds,
                image_bounds: bounds,
                corners: [0.0; 4],
                image: Arc::new(RenderImage::new(vec![image::Frame::new(image)])),
                frame: 0,
            },
        }
    }

    fn rgb(pixmap: &sk::Pixmap, x: u32, y: u32) -> [u8; 4] {
        let c = pixmap.pixel(x, y).unwrap().demultiply();
        [c.red(), c.green(), c.blue(), c.alpha()]
    }

    fn replay(ops: &[Logged], active: &Active, base: Color) -> Option<sk::Pixmap> {
        rasterize(
            ops,
            active,
            base,
            &system(),
            None,
            &mut ImageCache::default(),
        )
    }

    #[test]
    fn a_quad_is_replayed_over_the_window_color() {
        let ops = [quad(2.0, 2.0, 4.0, 4.0, gpui::red())];
        let pixmap = replay(&ops, &active([0, 0, 10, 10], 1.0), Color(0xffff_ffff)).unwrap();
        let inside = rgb(&pixmap, 3, 3);
        assert!(
            inside[0] > 200 && inside[1] < 40 && inside[2] < 40,
            "{inside:?}"
        );
        // The window color shows where the quad is not.
        let outside = rgb(&pixmap, 0, 0);
        assert!(
            outside[0] > 200 && outside[1] > 200 && outside[2] > 200,
            "{outside:?}"
        );
    }

    #[test]
    fn an_image_is_scaled_into_its_bounds() {
        // Two pixels: red left, green right (BGRA, as GPUI's images).
        let bytes = vec![0, 0, 255, 255, 0, 255, 0, 255];
        let bounds = Bounds::new(point(px(0.0), px(0.0)), size(px(8.0), px(8.0)));
        let ops = [image_op(bytes, 2, 1, bounds)];
        let pixmap = replay(&ops, &active([0, 0, 8, 8], 1.0), Color(0)).unwrap();
        let left = rgb(&pixmap, 1, 4);
        let right = rgb(&pixmap, 6, 4);
        assert!(left[0] > 200 && left[1] < 40, "left: {left:?}");
        assert!(right[1] > 200 && right[0] < 40, "right: {right:?}");
    }

    #[test]
    fn an_image_is_converted_once_a_frame() {
        // Two pixels: red left, green right (BGRA, as GPUI's images).
        let bytes = vec![0, 0, 255, 255, 0, 255, 0, 255];
        let pixels = image::RgbaImage::from_raw(2, 1, bytes).unwrap();
        let render = Arc::new(RenderImage::new(vec![image::Frame::new(pixels)]));
        let mut cache = ImageCache::default();
        let first = cache.source(&render, 0).unwrap() as *const sk::Pixmap;
        let second = cache.source(&render, 0).unwrap() as *const sk::Pixmap;
        assert!(std::ptr::eq(first, second));
        assert_eq!(cache.sources.len(), 1);
        cache.clear();
        assert!(cache.sources.is_empty());
    }

    #[test]
    fn a_part_of_an_image_keeps_its_place() {
        // The right half of a red/green image, as a clipped image paints.
        let bytes = vec![0, 0, 255, 255, 0, 255, 0, 255];
        let image_bounds = Bounds::new(point(px(0.0), px(0.0)), size(px(8.0), px(8.0)));
        let bounds = Bounds::new(point(px(4.0), px(0.0)), size(px(4.0), px(8.0)));
        let mut op = image_op(bytes, 2, 1, image_bounds);
        if let Kind::Image {
            bounds: recorded, ..
        } = &mut op.kind
        {
            *recorded = bounds;
        }
        let pixmap = replay(&[op], &active([0, 0, 8, 8], 1.0), Color(0)).unwrap();
        // The left half (outside the image's shown part) is transparent.
        assert_eq!(rgb(&pixmap, 1, 4)[3], 0);
        // The shown half shows the image's right half.
        let right = rgb(&pixmap, 5, 4);
        assert!(right[1] > 200 && right[0] < 40, "right: {right:?}");
    }

    #[test]
    fn a_rounded_clip_cuts_the_sample() {
        let mut clip = clip();
        // A square clip over the left half, as a polygon.
        clip.polygon = Some(vec![(0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (0.0, 10.0)].into());
        let bounds = Bounds::new(point(px(0.0), px(0.0)), size(px(10.0), px(10.0)));
        let op = Logged {
            bounds,
            clip,
            kind: Kind::Quad {
                bounds,
                radii: [0.0; 4],
                background: Some(gpui::red()),
                border_widths: [0.0; 4],
                border_color: gpui::transparent_black(),
            },
        };
        let pixmap = replay(&[op], &active([0, 0, 10, 10], 1.0), Color(0)).unwrap();
        assert!(rgb(&pixmap, 1, 5)[3] > 200);
        assert_eq!(rgb(&pixmap, 7, 5)[3], 0);
    }

    #[test]
    fn blurring_spreads_an_edge() {
        let mut pixmap = sk::Pixmap::new(10, 4).unwrap();
        for y in 0..4 {
            for x in 0..10 {
                let c = if x < 5 {
                    sk::ColorU8::from_rgba(255, 0, 0, 255)
                } else {
                    sk::ColorU8::from_rgba(0, 255, 0, 255)
                };
                pixmap.pixels_mut()[y * 10 + x] = c.premultiply();
            }
        }
        blur_rgba(&mut pixmap, 2.0);
        let edge = rgb(&pixmap, 5, 2);
        assert!(edge[0] > 20 && edge[1] > 20, "edge not mixed: {edge:?}");
        let left = rgb(&pixmap, 0, 2);
        assert!(left[0] > left[1], "left edge not red: {left:?}");
    }

    #[test]
    fn a_path_hashes_its_shape() {
        let path = |contours: Vec<Vec<shape::Pt>>| Kind::Path {
            contours,
            rule: FillRule::NonZero,
            color: gpui::red(),
        };
        let first = path(vec![vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]]).hash(HASH_START);
        let same = path(vec![vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]]).hash(HASH_START);
        let moved = path(vec![vec![(0.0, 0.0), (3.0, 0.0), (2.0, 2.0)]]).hash(HASH_START);
        let split = path(vec![
            vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)],
            vec![(4.0, 4.0), (5.0, 4.0), (5.0, 5.0)],
        ])
        .hash(HASH_START);
        assert_eq!(first, same);
        assert_ne!(first, moved);
        // Two contours do not hash like one with the same points run together.
        assert_ne!(first, split);
    }

    #[test]
    fn a_primitive_outside_the_union_is_not_logged() {
        let mut active = active([0, 0, 10, 10], 1.0);
        active.end = OPEN;
        let union = active.region;
        let mut recorder = Recorder {
            active: vec![active],
            union: Some(union),
            ..Default::default()
        };
        let quad_at = |x: f32| {
            let bounds = Bounds::new(point(px(x), px(x)), size(px(2.0), px(2.0)));
            (
                Kind::Quad {
                    bounds,
                    radii: [0.0; 4],
                    background: Some(gpui::red()),
                    border_widths: [0.0; 4],
                    border_color: gpui::transparent_black(),
                },
                bounds,
            )
        };
        let (far, far_bounds) = quad_at(100.0);
        recorder.push(far, far_bounds, &clip());
        assert!(recorder.ops.is_empty());
        let (near, near_bounds) = quad_at(2.0);
        recorder.push(near, near_bounds, &clip());
        assert_eq!(recorder.ops.len(), 1);
    }

    #[test]
    fn unsampled_marks_only_the_views_it_meets() {
        let mut first = active([0, 0, 10, 10], 1.0);
        first.end = OPEN;
        let mut second = active([100, 100, 10, 10], 1.0);
        second.end = OPEN;
        let mut recorder = Recorder {
            active: vec![first, second],
            ..Default::default()
        };
        recorder.unsampled(Bounds::new(point(px(2.0), px(2.0)), size(px(2.0), px(2.0))));
        assert!(recorder.active[0].unsampled);
        assert!(!recorder.active[1].unsampled);
    }

    #[test]
    fn the_sample_region_grows_by_three_deviations() {
        assert_eq!(spread(&[Filter::Blur(nsh_core::Points(4.0))], 1.0), 12.0);
        assert_eq!(
            spread(
                &[Filter::DropShadow {
                    offset_x: nsh_core::Points(2.0),
                    offset_y: nsh_core::Points(-3.0),
                    blur: nsh_core::Points(1.0),
                    color: Color::BLACK,
                }],
                2.0
            ),
            // The offset (3) plus three deviations of blur / 2, scaled by 2.
            6.0
        );
    }
}
