//! `backdropFilter`: what is behind a view, sampled and filtered offscreen.
//!
//! GPUI paints straight to the window: it has no offscreen target, and its
//! `render_to_image` exists only in tests. So a view whose style has
//! `backdropFilter` cannot read the pixels painted under it. This module
//! records what the surface paints instead: each primitive drawn through
//! [`PaintWindow`] (the door [`DrawCx::paint`] hands out) is logged with the
//! clip it was drawn under, one shared log per frame, and only if it meets
//! the sample region of some backdrop of this frame.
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
//! reuses it, while scrolling, moving or animating content re-linearizes
//! nothing, since the hash covers the primitives that meet the region.
//!
//! Known limits, documented with the backend: a backdrop that is not
//! axis-aligned (rotated, skewed, projected) is not drawn; glyphs' color
//! emoji, GPUI elements hosted by `crate::native` and `paint_svg` masks are
//! not sampled; a quad's gradient background (NSH draws its own gradients as
//! images) is not sampled and a dashed quad border is replayed solid;
//! another surface's content (or the host's, in a transparent window) is not
//! behind the surface and is not sampled.

use std::{
    ops::{Deref, DerefMut},
    rc::Rc,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use gpui::{
    Bounds, BoxShadow, Corners, FillRule, FontId, GlyphId, Hsla, PaintQuad, Pixels, Point,
    RenderImage, TextSystem, Window, point, px, size,
};
use nsh_core::{Color, Filter, NodeId, ViewStyle};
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

/// The largest sample pixmap: larger backdrops (or regions) drop resolution
/// first, then their blur (with a debug log), rather than spend a frame on
/// pixels no one sees.
const MAX_PIXELS: u32 = 1_000_000;

/// The most a sample can be reduced before the region is skipped.
const MAX_DOWNSAMPLE: u32 = 16;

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
    /// What it was made from (`None`: not reusable, e.g. content this
    /// module cannot hash).
    key: Option<Key>,
    /// The image painted, and the region of the window it covers
    /// (points).
    texture: Option<Texture>,
    region: Bounds<Pixels>,
    /// The pixmap it was made in, to reuse when the region keeps its
    /// size.
    pixmap: Option<sk::Pixmap>,
    /// The [`Recorder::frame`] it was finished in: an image is only drawn
    /// in the frame that made or reused it, never stale.
    frame: u64,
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
struct Active {
    /// The view it belongs to (`finish` finds it).
    id: NodeId,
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
    /// False once it logged a path (whose shape this module does not hash
    /// cheaply): it is drawn, but never reused.
    cacheable: bool,
}

/// The primitives of this frame and the backdrops waiting for them.
pub(crate) struct Recorder {
    active: Vec<Active>,
    ops: Vec<Logged>,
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

impl Default for Recorder {
    fn default() -> Self {
        Recorder {
            active: Vec::new(),
            ops: Vec::new(),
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
        self.base = base;
        self.scale = scale;
        self.spent = 0.0;
        self.updates = 0;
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
        let contribution = kind.hash(HASH_START);
        let mut meets = false;
        // The hash covers what is drawn (the clip included) and only what
        // a backdrop's region reaches.
        for active in &mut self.active {
            if active.end != OPEN || !active.region.intersects(&bounds) {
                continue;
            }
            meets = true;
            active.hash = hash_u64(active.hash, contribution);
            active.hash = hash_u64(active.hash, clip.content_hash());
            if matches!(kind, Kind::Path { .. }) {
                active.cacheable = false;
            }
        }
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
            Kind::Path { .. } => hash,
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
            && let Some((scale, region, px, sample)) = sample_of(&state, &world, cx.scale)
        {
            cx.recorder.active.push(Active {
                id: state.id,
                region,
                px,
                sample,
                view_scale: scale,
                end: OPEN,
                hash: HASH_START,
                cacheable: true,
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

/// Where `view` is sampled from: its transform scale, the region (window
/// points) and in sample pixels, and the sample pixels per point. `None`
/// where it is turned away from the viewer, or too large to sample.
fn sample_of(
    state: &ViewState,
    world: &Mat4,
    window_scale: f32,
) -> Option<(f32, Bounds<Pixels>, [i32; 4], f32)> {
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
            return Some((view_scale, region, px, sample));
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
    let Some(at) = cx.recorder.active.iter().position(|a| a.id == id) else {
        return;
    };
    let mut active = cx.recorder.active.swap_remove(at);
    active.end = cx.recorder.ops.len();
    if cx.culled() {
        return;
    }
    // The element's own group only: ancestors' opacity and color filters
    // are already in what was painted behind it (the sample), while the
    // element's own apply to the filtered backdrop too.
    let (filters, opacity, matrix) = {
        let state = view.state();
        let filters = state
            .style
            .effects
            .as_deref()
            .map(|e| e.backdrop_filters.clone())
            .unwrap_or_default();
        (filters, state.opacity(), crate::decor::color_matrix(&state))
    };
    if filters.is_empty() {
        return;
    }
    let base = cx.recorder.base;
    let system = cx.app.text_system().clone();
    let fonts = crate::canvas::fonts_epoch();
    let key = Key {
        px: active.px,
        sample: active.sample,
        scale: active.view_scale,
        filters: hash_filters(&filters),
        opacity,
        matrix: hash_matrix(matrix.as_ref()),
        base: base.0,
        fonts,
        content: active.hash,
    };
    let image_bounds = image_bounds(&active);
    let mut cache = view
        .state_mut()
        .backdrop
        .take()
        .map(|cache| *cache)
        .unwrap_or_default();
    let hit = active.cacheable
        && cache.key == Some(key)
        && cache.texture.is_some()
        && cache.region == image_bounds;
    if hit {
        cache.frame = cx.recorder.frame;
        view.state_mut().backdrop = Some(Box::new(cache));
        return;
    }
    let started = Instant::now();
    let ops = &cx.recorder.ops[..active.end];
    let reuse = cache.pixmap.take().filter(|p| {
        p.width() == (active.px[2] - active.px[0]) as u32
            && p.height() == (active.px[3] - active.px[1]) as u32
    });
    let Some(mut pixmap) = rasterize(ops, &active, base, &system, reuse) else {
        view.state_mut().backdrop = Some(Box::new(cache));
        return;
    };
    apply_filters(&mut pixmap, &filters, active.view_scale, active.sample);
    if let Some(matrix) = &matrix {
        apply_matrix(&mut pixmap, matrix);
    }
    scale_alpha(&mut pixmap, opacity);
    let Some(image) = upload(&pixmap) else {
        view.state_mut().backdrop = Some(Box::new(cache));
        return;
    };
    cache.key = active.cacheable.then_some(key);
    cache.texture = Some(Texture::new(image));
    cache.region = image_bounds;
    cache.pixmap = Some(pixmap);
    cache.frame = cx.recorder.frame;
    view.state_mut().backdrop = Some(Box::new(cache));
    cx.recorder.spent += started.elapsed().as_secs_f64() * 1e3;
    cx.recorder.updates += 1;
}

/// Paints a view's cached backdrop under its background: the image covers
/// the region sampled, shown through the view's rounded box.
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

// --- Painting door -----------------------------------------------------------

/// The window GPUI paints into, as `DrawCx::paint` hands it to a drawer: it
/// logs the primitives a backdrop needs, then paints them as GPUI does.
///
/// Everything it does not override falls through to [`Window`] (`paint_path`,
/// `paint_svg`, glyph emoji, `with_element_namespace`, text system, ...).
/// A paint primitive a backdrop must sample is added here, with [`Window`]'s
/// own signature, and nowhere else.
pub(crate) struct PaintWindow<'a> {
    window: &'a mut Window,
    recorder: &'a mut Recorder,
    clip: Clip,
}

impl<'a> PaintWindow<'a> {
    pub(crate) fn new(window: &'a mut Window, recorder: &'a mut Recorder, clip: Clip) -> Self {
        PaintWindow {
            window,
            recorder,
            clip,
        }
    }

    pub(crate) fn paint_quad(&mut self, quad: PaintQuad) {
        if !self.recorder.is_empty() {
            let background = quad.background.as_solid();
            let bounds = quad.bounds;
            let kind = Kind::Quad {
                bounds,
                radii: corners_array(quad.corner_radii),
                background,
                border_widths: edges_array(quad.border_widths),
                border_color: quad.border_color,
            };
            self.recorder.push(kind, bounds, &self.clip);
        }
        self.window.paint_quad(quad)
    }

    pub(crate) fn paint_image(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> anyhow::Result<()> {
        if !self.recorder.is_empty() {
            let visible = bounds.intersect(&image_bounds);
            let kind = Kind::Image {
                bounds,
                image_bounds,
                corners: corners_array(corner_radii),
                image: data.clone(),
                frame: frame_index,
            };
            self.recorder.push(kind, visible, &self.clip);
        }
        self.window.paint_image(
            bounds,
            image_bounds,
            corner_radii,
            data,
            frame_index,
            grayscale,
        )
    }

    pub(crate) fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> anyhow::Result<()> {
        if !self.recorder.is_empty() {
            let s = f32::from(font_size);
            // The origin is the glyph's baseline: its ink reaches about a
            // size above it and a little below.
            let bounds = Bounds::new(
                point(origin.x - px(0.5 * s), origin.y - px(s)),
                size(px(2.0 * s), px(1.5 * s)),
            );
            let kind = Kind::Glyph {
                origin,
                font: font_id,
                glyph: glyph_id,
                size: font_size,
                color,
            };
            self.recorder.push(kind, bounds, &self.clip);
        }
        self.window
            .paint_glyph(origin, font_id, glyph_id, font_size, color)
    }

    pub(crate) fn paint_drop_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        for shadow in shadows.iter().filter(|s| !s.inset) {
            self.log_shadow(bounds, corner_radii, shadow, false);
        }
        self.window
            .paint_drop_shadows(bounds, corner_radii, shadows)
    }

    pub(crate) fn paint_inset_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        for shadow in shadows.iter().filter(|s| s.inset) {
            self.log_shadow(bounds, corner_radii, shadow, true);
        }
        self.window
            .paint_inset_shadows(bounds, corner_radii, shadows)
    }

    fn log_shadow(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadow: &BoxShadow,
        inset: bool,
    ) {
        if self.recorder.is_empty() {
            return;
        }
        let mut reach = bounds
            + Point {
                x: shadow.offset.x,
                y: shadow.offset.y,
            };
        if !inset {
            reach = reach.dilate(px(
                f32::from(shadow.blur_radius) * 3.0 + f32::from(shadow.spread_radius)
            ));
        }
        let kind = Kind::Shadow {
            bounds,
            radii: corners_array(corner_radii),
            shadow: shadow.clone(),
            inset,
        };
        self.recorder.push(kind, reach, &self.clip);
    }
}

impl Deref for PaintWindow<'_> {
    type Target = Window;

    fn deref(&self) -> &Window {
        self.window
    }
}

impl DerefMut for PaintWindow<'_> {
    fn deref_mut(&mut self) -> &mut Window {
        self.window
    }
}

// --- Replay ------------------------------------------------------------------

/// Replays the logged primitives into a small pixmap the size of the
/// sample region: the window color, then each primitive under its clip,
/// then the style's filters.
fn rasterize(
    ops: &[Logged],
    active: &Active,
    base: Color,
    system: &TextSystem,
    reuse: Option<sk::Pixmap>,
) -> Option<sk::Pixmap> {
    let (x0, y0) = (active.px[0], active.px[1]);
    let (w, h) = (
        (active.px[2] - active.px[0]).max(1) as u32,
        (active.px[3] - active.px[1]).max(1) as u32,
    );
    let mut pixmap = match reuse {
        Some(mut p) if p.width() == w && p.height() == h => {
            p.data_mut().fill(0);
            p
        }
        _ => sk::Pixmap::new(w, h)?,
    };
    let sample = active.sample;
    let origin = (x0 as f32 / sample, y0 as f32 / sample);
    if let Some(color) = solid_color(base) {
        pixmap.fill(color);
    }
    let mut masks: FxHashMap<ClipKey, Option<sk::Mask>> = FxHashMap::default();
    for op in ops {
        if !op.bounds.intersects(&active.region) || !op.clip.bounds.intersects(&active.region) {
            continue;
        }
        let key = op.clip.key(origin, sample);
        let mask = masks
            .entry(key)
            .or_insert_with(|| mask_for(&op.clip, key, w, h, origin, sample));
        let mask = mask.as_ref();
        match &op.kind {
            Kind::Quad {
                bounds,
                radii,
                background,
                border_widths,
                border_color,
            } => draw_quad(
                &mut pixmap,
                bounds,
                radii,
                background,
                border_widths,
                border_color,
                origin,
                sample,
                mask,
            ),
            Kind::Path {
                contours,
                rule,
                color,
            } => draw_path(&mut pixmap, contours, *rule, *color, origin, sample, mask),
            Kind::Image {
                bounds,
                image_bounds,
                corners,
                image,
                frame,
            } => draw_image(
                &mut pixmap,
                bounds,
                image_bounds,
                corners,
                image,
                *frame,
                origin,
                sample,
                mask,
            ),
            Kind::Glyph {
                origin: at,
                font,
                glyph,
                size,
                color,
            } => draw_glyph(
                &mut pixmap,
                at,
                *font,
                *glyph,
                *size,
                *color,
                origin,
                sample,
                mask,
                system,
            ),
            Kind::Shadow {
                bounds,
                radii,
                shadow,
                inset,
            } => draw_shadow(
                &mut pixmap,
                bounds,
                radii,
                shadow,
                *inset,
                origin,
                sample,
                mask,
            ),
        }
    }
    Some(pixmap)
}

#[allow(clippy::too_many_arguments)]
fn draw_quad(
    pixmap: &mut sk::Pixmap,
    bounds: &Bounds<Pixels>,
    radii: &[f32; 4],
    background: &Option<Hsla>,
    border_widths: &[f32; 4],
    border_color: &Hsla,
    origin: (f32, f32),
    sample: f32,
    mask: Option<&sk::Mask>,
) {
    let (x, y, w, h) = mapped(bounds, origin, sample);
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let radii = radii.map(|r| r * sample);
    if let Some(color) = background
        && let Some(color) = solid_color_hsla(*color)
    {
        let contour = shape::rounded(crate::geom::rect(x, y, w, h), shape::circular(radii), 1.0);
        fill_contours(pixmap, &[contour], FillRule::EvenOdd, color, mask);
    }
    if border_widths.iter().any(|w| *w > 0.0)
        && let Some(color) = solid_color_hsla(*border_color)
    {
        let widths = border_widths.map(|w| w * sample);
        let ring = shape::ring(w, h, radii, widths, 1.0);
        let ring: Vec<Vec<shape::Pt>> = ring
            .into_iter()
            .map(|c| c.into_iter().map(|(px, py)| (px + x, py + y)).collect())
            .collect();
        fill_contours(pixmap, &ring, FillRule::EvenOdd, color, mask);
    }
}

fn draw_path(
    pixmap: &mut sk::Pixmap,
    contours: &[Vec<shape::Pt>],
    rule: FillRule,
    color: Hsla,
    origin: (f32, f32),
    sample: f32,
    mask: Option<&sk::Mask>,
) {
    let Some(color) = solid_color_hsla(color) else {
        return;
    };
    let mapped: Vec<Vec<shape::Pt>> = contours
        .iter()
        .map(|c| {
            c.iter()
                .map(|&(x, y)| ((x - origin.0) * sample, (y - origin.1) * sample))
                .collect()
        })
        .collect();
    let path = match path_of(&mapped) {
        Some(p) => p,
        None => return,
    };
    let rule = match rule {
        FillRule::EvenOdd => sk::FillRule::EvenOdd,
        FillRule::NonZero => sk::FillRule::Winding,
    };
    let mut paint = sk::Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, rule, sk::Transform::identity(), mask);
}

#[allow(clippy::too_many_arguments)]
fn draw_image(
    pixmap: &mut sk::Pixmap,
    bounds: &Bounds<Pixels>,
    image_bounds: &Bounds<Pixels>,
    corners: &[f32; 4],
    image: &Arc<RenderImage>,
    frame: usize,
    origin: (f32, f32),
    sample: f32,
    mask: Option<&sk::Mask>,
) {
    let Some(source) = crate::canvas::premultiplied(
        image.size(frame).width.0.max(0) as u32,
        image.size(frame).height.0.max(0) as u32,
        image.as_bytes(frame).unwrap_or(&[]),
    )
    .ok() else {
        return;
    };
    let (sw, sh) = (source.width() as f32, source.height() as f32);
    if sw == 0.0 || sh == 0.0 {
        return;
    }
    let (ix, iy, iw, ih) = mapped(image_bounds, origin, sample);
    let (vx, vy, vw, vh) = mapped(&bounds.intersect(image_bounds), origin, sample);
    if iw <= 0.0 || ih <= 0.0 || vw <= 0.0 || vh <= 0.0 {
        return;
    }
    // The pattern's transform maps the image to the destination (the
    // rasterizer applies it the other way around): a source pixel of the
    // `sw` × `sh` image lands at its place in `image_bounds`.
    let transform = sk::Transform::from_translate(ix, iy).pre_scale(iw / sw, ih / sh);
    let pattern = sk::Pattern::new(
        source.as_ref(),
        sk::SpreadMode::Pad,
        sk::FilterQuality::Bilinear,
        1.0,
        transform,
    );
    let paint = sk::Paint {
        shader: pattern,
        anti_alias: true,
        ..Default::default()
    };
    let visible = shape::rounded(
        crate::geom::rect(vx, vy, vw, vh),
        shape::circular(corners.map(|c| c * sample)),
        1.0,
    );
    let Some(path) = path_of(&[visible]) else {
        return;
    };
    pixmap.fill_path(
        &path,
        &paint,
        sk::FillRule::Winding,
        sk::Transform::identity(),
        mask,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph(
    pixmap: &mut sk::Pixmap,
    at: &Point<Pixels>,
    font: FontId,
    glyph: GlyphId,
    size: Pixels,
    color: Hsla,
    region: (f32, f32),
    sample: f32,
    mask: Option<&sk::Mask>,
    system: &TextSystem,
) {
    let Some(color) = solid_color_hsla(color) else {
        return;
    };
    let Some((outline, upem)) = crate::canvas::glyph_outline(system, font, glyph.0 as u16) else {
        return;
    };
    let k = f32::from(size) * sample / upem.max(1) as f32;
    let tx = (f32::from(at.x) - region.0) * sample;
    let ty = (f32::from(at.y) - region.1) * sample;
    let transform = sk::Transform::from_translate(tx, ty).pre_scale(k, -k);
    let mut paint = sk::Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(&outline, &paint, sk::FillRule::Winding, transform, mask);
}

#[allow(clippy::too_many_arguments)]
fn draw_shadow(
    pixmap: &mut sk::Pixmap,
    bounds: &Bounds<Pixels>,
    radii: &[f32; 4],
    shadow: &BoxShadow,
    inset: bool,
    origin: (f32, f32),
    sample: f32,
    mask: Option<&sk::Mask>,
) {
    let Some(color) = solid_color_hsla(shadow.color) else {
        return;
    };
    let (x, y, w, h) = mapped(bounds, origin, sample);
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let spread = f32::from(shadow.spread_radius) * sample;
    let dx = f32::from(shadow.offset.x) * sample;
    let dy = f32::from(shadow.offset.y) * sample;
    let sigma = f32::from(shadow.blur_radius) * sample;
    let (pw, ph) = (pixmap.width(), pixmap.height());
    let Some(mut shadow_mask) = sk::Mask::new(pw, ph) else {
        return;
    };
    if inset {
        // An inset shadow is the ring between the box and a hole moved by
        // the offset and shrunk by the spread, blurred and tinted.
        let outer = shape::rounded(
            crate::geom::rect(x, y, w, h),
            shape::circular(radii.map(|r| r * sample)),
            1.0,
        );
        let mut contours = vec![outer];
        let (hw, hh) = ((w - 2.0 * spread).max(0.0), (h - 2.0 * spread).max(0.0));
        if hw > 0.0 && hh > 0.0 {
            contours.push(shape::rounded(
                crate::geom::rect(x + dx + spread, y + dy + spread, hw, hh),
                shape::circular(radii.map(|r| (r * sample - spread).max(0.0))),
                1.0,
            ));
        }
        let Some(path) = path_of(&contours) else {
            return;
        };
        shadow_mask.fill_path(
            &path,
            sk::FillRule::EvenOdd,
            true,
            sk::Transform::identity(),
        );
    } else {
        // The box's shape, grown by the spread and moved by the offset.
        let grown = radii.map(|r| {
            if r > 0.0 {
                (r * sample + spread).max(0.0)
            } else {
                0.0
            }
        });
        let shape = shape::rounded(
            crate::geom::rect(
                x + dx - spread,
                y + dy - spread,
                w + 2.0 * spread,
                h + 2.0 * spread,
            ),
            shape::circular(grown),
            1.0,
        );
        let Some(path) = path_of(&[shape]) else {
            return;
        };
        shadow_mask.fill_path(
            &path,
            sk::FillRule::Winding,
            true,
            sk::Transform::identity(),
        );
    }
    // The shadow is that shape, blurred and tinted.
    let mut alpha = shadow_mask.data().to_vec();
    if sigma > 0.0 {
        crate::canvas::blur(&mut alpha, pw as usize, ph as usize, sigma as f64);
    }
    let mut shadow_pixmap = match sk::Pixmap::new(pw, ph) {
        Some(p) => p,
        None => return,
    };
    let (r, g, b, a) = (
        (color.red() * 255.0).round() as u8,
        (color.green() * 255.0).round() as u8,
        (color.blue() * 255.0).round() as u8,
        (color.alpha() * 255.0).round() as u8,
    );
    for (p, alpha) in shadow_pixmap.pixels_mut().iter_mut().zip(alpha) {
        if alpha == 0 {
            continue;
        }
        let a = (u16::from(alpha) * u16::from(a) / 255) as u8;
        *p = sk::ColorU8::from_rgba(r, g, b, a).premultiply();
    }
    let paint = sk::PixmapPaint {
        blend_mode: sk::BlendMode::SourceOver,
        ..Default::default()
    };
    pixmap.draw_pixmap(
        0,
        0,
        shadow_pixmap.as_ref(),
        &paint,
        sk::Transform::identity(),
        mask,
    );
}

// --- Masks, paths, colors ----------------------------------------------------

/// The mask of a clip (window coordinates) in the sample pixmap: its
/// rectangle, cut by its polygon when rounded.
fn mask_for(
    clip: &Clip,
    key: ClipKey,
    w: u32,
    h: u32,
    origin: (f32, f32),
    sample: f32,
) -> Option<sk::Mask> {
    let (x, y, r, b) = (
        key.rect[0] as f32,
        key.rect[1] as f32,
        key.rect[2] as f32,
        key.rect[3] as f32,
    );
    if x <= 0.0 && y <= 0.0 && r >= w as f32 && b >= h as f32 && clip.polygon.is_none() {
        return None;
    }
    let mut mask = sk::Mask::new(w, h)?;
    // A clip with nothing in the sample: the primitive draws nothing there.
    let Some(rect) = sk::Rect::from_ltrb(x.max(0.0), y.max(0.0), r.min(w as f32), b.min(h as f32))
    else {
        return Some(mask);
    };
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return Some(mask);
    }
    let rect_path = sk::PathBuilder::from_rect(rect);
    if let Some(polygon) = &clip.polygon {
        let mapped: Vec<shape::Pt> = polygon
            .iter()
            .map(|&(px, py)| ((px - origin.0) * sample, (py - origin.1) * sample))
            .collect();
        let Some(path) = path_of(&[mapped]) else {
            return Some(mask);
        };
        mask.fill_path(
            &path,
            sk::FillRule::Winding,
            true,
            sk::Transform::identity(),
        );
        mask.intersect_path(
            &rect_path,
            sk::FillRule::Winding,
            true,
            sk::Transform::identity(),
        );
    } else {
        mask.fill_path(
            &rect_path,
            sk::FillRule::Winding,
            true,
            sk::Transform::identity(),
        );
    }
    Some(mask)
}

fn fill_contours(
    pixmap: &mut sk::Pixmap,
    contours: &[Vec<shape::Pt>],
    rule: FillRule,
    color: sk::Color,
    mask: Option<&sk::Mask>,
) {
    let Some(path) = path_of(contours) else {
        return;
    };
    let rule = match rule {
        FillRule::EvenOdd => sk::FillRule::EvenOdd,
        FillRule::NonZero => sk::FillRule::Winding,
    };
    let mut paint = sk::Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, rule, sk::Transform::identity(), mask);
}

fn path_of(contours: &[Vec<shape::Pt>]) -> Option<sk::Path> {
    let mut builder = sk::PathBuilder::new();
    let mut any = false;
    for contour in contours {
        if contour.len() < 3 {
            continue;
        }
        builder.move_to(contour[0].0, contour[0].1);
        for &(x, y) in &contour[1..] {
            builder.line_to(x, y);
        }
        builder.close();
        any = true;
    }
    any.then(|| builder.finish()).flatten()
}

fn solid_color(color: Color) -> Option<sk::Color> {
    let (r, g, b, a) = color.to_f64();
    if a <= 0.0 {
        return None;
    }
    sk::Color::from_rgba(r as f32, g as f32, b as f32, a as f32)
}

fn solid_color_hsla(color: Hsla) -> Option<sk::Color> {
    if color.a <= 0.0 {
        return None;
    }
    let c = color.to_rgb();
    sk::Color::from_rgba(c.r, c.g, c.b, c.a)
}

// --- Filters -----------------------------------------------------------------

/// Applies `filters` in their order: the blur radii, color matrices and
/// drop shadows the style asks for, and nothing else.
fn apply_filters(pixmap: &mut sk::Pixmap, filters: &[Filter], view_scale: f32, sample: f32) {
    for filter in filters {
        match *filter {
            Filter::Blur(radius) => blur_rgba(pixmap, radius.0.max(0.0) * view_scale * sample),
            Filter::DropShadow {
                offset_x,
                offset_y,
                blur,
                color,
            } => {
                let (r, g, b, a) = color.to_f64();
                if let Some(color) = sk::Color::from_rgba(r as f32, g as f32, b as f32, a as f32) {
                    drop_shadow(
                        pixmap,
                        (
                            offset_x.0 * view_scale * sample,
                            offset_y.0 * view_scale * sample,
                        ),
                        blur.0.max(0.0) * 0.5 * view_scale * sample,
                        color,
                    );
                }
            }
            other => {
                if let Some(matrix) = other.color_matrix() {
                    apply_matrix(pixmap, &matrix);
                }
            }
        }
    }
}

/// A drop shadow of what is in `pixmap` now: its alpha, blurred and
/// tinted, drawn under it at `offset`.
fn drop_shadow(pixmap: &mut sk::Pixmap, offset: (f32, f32), sigma: f32, color: sk::Color) {
    let (w, h) = (pixmap.width(), pixmap.height());
    let mut alpha: Vec<u8> = pixmap.pixels().iter().map(|p| p.alpha()).collect();
    if sigma > 0.0 {
        crate::canvas::blur(&mut alpha, w as usize, h as usize, sigma as f64);
    }
    let (r, g, b, a) = (
        (color.red() * 255.0).round() as u8,
        (color.green() * 255.0).round() as u8,
        (color.blue() * 255.0).round() as u8,
        (color.alpha() * 255.0).round() as u8,
    );
    let mut shadow = match sk::Pixmap::new(w, h) {
        Some(p) => p,
        None => return,
    };
    for (dst, alpha) in shadow.pixels_mut().iter_mut().zip(&alpha) {
        if *alpha == 0 {
            continue;
        }
        let a = (u16::from(*alpha) * u16::from(a) / 255) as u8;
        *dst = sk::ColorU8::from_rgba(r, g, b, a).premultiply();
    }
    let paint = sk::PixmapPaint {
        blend_mode: sk::BlendMode::DestinationOver,
        ..Default::default()
    };
    pixmap.draw_pixmap(
        offset.0.round() as i32,
        offset.1.round() as i32,
        shadow.as_ref(),
        &paint,
        sk::Transform::identity(),
        None,
    );
}

/// Multiplies a straight 0..1 sRGB color by `matrix` (the style's filter
/// composed with its ancestors').
fn apply_matrix(pixmap: &mut sk::Pixmap, matrix: &[f32; 20]) {
    for pixel in pixmap.pixels_mut() {
        let c = pixel.demultiply();
        let out = crate::decor::apply_color_matrix(
            matrix,
            [
                c.red() as f32 / 255.0,
                c.green() as f32 / 255.0,
                c.blue() as f32 / 255.0,
                c.alpha() as f32 / 255.0,
            ],
        );
        *pixel = sk::ColorU8::from_rgba(
            (out[0] * 255.0).round() as u8,
            (out[1] * 255.0).round() as u8,
            (out[2] * 255.0).round() as u8,
            (out[3] * 255.0).round() as u8,
        )
        .premultiply();
    }
}

/// Multiplies a premultiplied image's alpha (all channels) by `opacity`.
fn scale_alpha(pixmap: &mut sk::Pixmap, opacity: f32) {
    let opacity = opacity.clamp(0.0, 1.0);
    if opacity >= 0.999 {
        return;
    }
    for pixel in pixmap.pixels_mut() {
        let c = pixel.demultiply();
        let a = (f32::from(c.alpha()) * opacity).round() as u8;
        *pixel = sk::ColorU8::from_rgba(c.red(), c.green(), c.blue(), a).premultiply();
    }
}

/// Blurs the premultiplied RGBA of `pixmap` with three box passes each way
/// (close to a Gaussian of deviation `sigma` sample pixels).
fn blur_rgba(pixmap: &mut sk::Pixmap, sigma: f32) {
    if sigma <= 0.0 {
        return;
    }
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    if w == 0 || h == 0 {
        return;
    }
    let data = pixmap.data_mut();
    let mut tmp = vec![0u8; data.len()];
    for size in crate::canvas::box_sizes(sigma as f64) {
        let r = size / 2;
        if r == 0 {
            continue;
        }
        box_pass(data, &mut tmp, w, h, r, true);
        box_pass(&tmp, data, w, h, r, false);
    }
}

/// One box blur of radius `r` over interleaved RGBA, along rows or columns.
fn box_pass(src: &[u8], dst: &mut [u8], w: usize, h: usize, r: usize, horizontal: bool) {
    let (lines, len, step, stride) = if horizontal {
        (h, w, 4, w * 4)
    } else {
        (w, h, w * 4, 4)
    };
    if len == 0 {
        return;
    }
    let width = (2 * r + 1) as u32;
    for line in 0..lines {
        let start = line * stride;
        for channel in 0..4 {
            let at = |i: usize| u32::from(src[start + i * step + channel]);
            let mut sum: u32 = (0..=r.min(len - 1)).map(at).sum();
            for i in 0..len {
                dst[start + i * step + channel] = ((sum + width / 2) / width) as u8;
                if i + r + 1 < len {
                    sum += at(i + r + 1);
                }
                if i >= r {
                    sum -= at(i - r);
                }
            }
        }
    }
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

/// `bounds` in sample pixels, relative to `origin` (window points).
fn mapped(bounds: &Bounds<Pixels>, origin: (f32, f32), sample: f32) -> (f32, f32, f32, f32) {
    let (x, y, w, h) = rect_f32(bounds);
    (
        (x - origin.0) * sample,
        (y - origin.1) * sample,
        w * sample,
        h * sample,
    )
}

fn corners_array(corners: Corners<Pixels>) -> [f32; 4] {
    [
        f32::from(corners.top_left),
        f32::from(corners.top_right),
        f32::from(corners.bottom_right),
        f32::from(corners.bottom_left),
    ]
}

fn edges_array(edges: gpui::Edges<Pixels>) -> [f32; 4] {
    [
        f32::from(edges.top),
        f32::from(edges.right),
        f32::from(edges.bottom),
        f32::from(edges.left),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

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
            region,
            px: rect,
            sample,
            view_scale: 1.0,
            end: 0,
            hash: HASH_START,
            cacheable: true,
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

    #[test]
    fn a_quad_is_replayed_over_the_window_color() {
        let ops = [quad(2.0, 2.0, 4.0, 4.0, gpui::red())];
        let pixmap = rasterize(
            &ops,
            &active([0, 0, 10, 10], 1.0),
            Color(0xffff_ffff),
            &system(),
            None,
        )
        .unwrap();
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
        let pixmap =
            rasterize(&ops, &active([0, 0, 8, 8], 1.0), Color(0), &system(), None).unwrap();
        let left = rgb(&pixmap, 1, 4);
        let right = rgb(&pixmap, 6, 4);
        assert!(left[0] > 200 && left[1] < 40, "left: {left:?}");
        assert!(right[1] > 200 && right[0] < 40, "right: {right:?}");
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
        let pixmap =
            rasterize(&[op], &active([0, 0, 8, 8], 1.0), Color(0), &system(), None).unwrap();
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
        let pixmap = rasterize(
            &[op],
            &active([0, 0, 10, 10], 1.0),
            Color(0),
            &system(),
            None,
        )
        .unwrap();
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
