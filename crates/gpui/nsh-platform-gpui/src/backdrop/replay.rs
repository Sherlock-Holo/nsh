//! Replaying a frame's logged primitives into the sample pixmap.

use std::sync::Arc;

use gpui::{
    Bounds, BoxShadow, FillRule, FontId, GlyphId, Hsla, Pixels, Point, RenderImage, TextSystem,
};
use nsh_core::Color;
use rustc_hash::FxHashMap;
use tiny_skia as sk;

use super::{Active, Clip, ClipKey, ImageCache, Kind, Logged, rect_f32};
use crate::decor::shape;

/// Replays the logged primitives into a small pixmap the size of the
/// sample region: the window color, then each primitive under its clip,
/// then the style's filters.
pub(super) fn rasterize(
    ops: &[Logged],
    active: &Active,
    base: Color,
    system: &TextSystem,
    reuse: Option<sk::Pixmap>,
    images: &mut ImageCache,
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
                images,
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
    images: &mut ImageCache,
) {
    let Some(source) = images.source(image, frame) else {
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
