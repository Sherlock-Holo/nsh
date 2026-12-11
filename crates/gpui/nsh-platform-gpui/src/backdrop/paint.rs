//! The window a backdrop's drawer paints into: it logs what a backdrop can
//! replay, marks what it cannot, then paints as GPUI does.

use std::{
    ops::{Deref, DerefMut},
    rc::Rc,
    sync::Arc,
};

use gpui::{
    App, Bounds, BoxShadow, Corners, FontId, GlyphId, Hsla, PaintQuad, Pixels, Point, RenderImage,
    SharedString, TransformationMatrix, Window, point, px, size,
};

use super::{Clip, Kind, Recorder};
use crate::decor::shape;

/// The window GPUI paints into, as `DrawCx::paint` hands it to a drawer: it
/// logs the primitives a backdrop needs, then paints them as GPUI does.
///
/// Everything it does not override falls through to [`Window`]
/// (`paint_path`, `with_element_namespace`, text system, ...). A paint
/// primitive a backdrop must sample is added here, with [`Window`]'s own
/// signature, and nowhere else. The two that cannot be replayed (emoji
/// bitmaps and `paint_svg` sprites) are not logged: they mark the backdrops
/// whose view they meet as unable to sample them ([`Recorder::unsampled`]),
/// so their image is not drawn over them. A `paint_path` caller marks
/// itself: [`crate::text`]'s wavy decoration, the only one under a surface,
/// does.
pub(crate) struct PaintWindow<'a> {
    window: &'a mut Window,
    recorder: &'a mut Recorder,
    /// The clip (window coordinates) a logged primitive is drawn under,
    /// built only when something is logged: an app with no backdrop pays
    /// nothing for it.
    clip_bounds: Bounds<Pixels>,
    clip_polygon: Option<Rc<[shape::Pt]>>,
    clip: Option<Clip>,
}

impl<'a> PaintWindow<'a> {
    pub(crate) fn new(
        window: &'a mut Window,
        recorder: &'a mut Recorder,
        clip_bounds: Bounds<Pixels>,
        clip_polygon: Option<Rc<[shape::Pt]>>,
    ) -> Self {
        PaintWindow {
            window,
            recorder,
            clip_bounds,
            clip_polygon,
            clip: None,
        }
    }

    /// Logs `kind` under the current clip, if a backdrop still wants it.
    fn log(&mut self, kind: Kind, bounds: Bounds<Pixels>) {
        if self.recorder.is_empty() {
            return;
        }
        let clip_bounds = self.clip_bounds;
        let clip_polygon = &self.clip_polygon;
        let clip = self
            .clip
            .get_or_insert_with(|| Clip::new(clip_bounds, clip_polygon.clone()));
        self.recorder.push(kind, bounds, clip);
    }

    /// Marks the backdrops whose view `bounds` meets as unable to sample
    /// what is about to be painted there.
    fn mark_unsampled(&mut self, bounds: Bounds<Pixels>) {
        if !self.recorder.is_empty() {
            self.recorder.unsampled(bounds);
        }
    }

    pub(crate) fn paint_quad(&mut self, quad: PaintQuad) {
        if !self.recorder.is_empty() {
            let background = quad.background.as_solid();
            let bounds = quad.bounds;
            // A gradient's colors cannot be replayed (NSH draws its own as
            // images): leave the view it is behind unblurred rather than
            // erase it.
            if background.is_none() && !quad.background.is_transparent() {
                self.recorder.unsampled(bounds);
            }
            let kind = Kind::Quad {
                bounds,
                radii: corners_array(quad.corner_radii),
                background,
                border_widths: edges_array(quad.border_widths),
                border_color: quad.border_color,
            };
            self.log(kind, bounds);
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
            self.log(kind, visible);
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
            let kind = Kind::Glyph {
                origin,
                font: font_id,
                glyph: glyph_id,
                size: font_size,
                color,
            };
            self.log(kind, glyph_bounds(origin, font_size));
        }
        self.window
            .paint_glyph(origin, font_id, glyph_id, font_size, color)
    }

    /// An emoji is a bitmap this backend cannot outline for the replay:
    /// marking it keeps an image from erasing it.
    pub(crate) fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> anyhow::Result<()> {
        self.mark_unsampled(glyph_bounds(origin, font_size));
        self.window
            .paint_emoji(origin, font_id, glyph_id, font_size)
    }

    /// A `paint_svg` sprite is drawn by GPUI's own renderer: marking it
    /// keeps an image from erasing it.
    pub(crate) fn paint_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        data: Option<&[u8]>,
        transformation: TransformationMatrix,
        color: Hsla,
        cx: &App,
    ) -> anyhow::Result<()> {
        self.mark_unsampled(bounds);
        self.window
            .paint_svg(bounds, path, data, transformation, color, cx)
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
        self.log(kind, reach);
    }
}

/// The box a glyph's ink is in, given its baseline origin: about a size
/// above it, a little below, and two sizes wide. Only used to tell whether
/// a backdrop meets it.
fn glyph_bounds(origin: Point<Pixels>, font_size: Pixels) -> Bounds<Pixels> {
    let s = f32::from(font_size);
    Bounds::new(
        point(origin.x - px(0.5 * s), origin.y - px(s)),
        size(px(2.0 * s), px(1.5 * s)),
    )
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
