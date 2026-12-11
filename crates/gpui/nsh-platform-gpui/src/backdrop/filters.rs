//! The style's filters, applied to the sample's pixels in their order.

use nsh_core::Filter;
use tiny_skia as sk;

/// Applies `filters` in their order: the blur radii, color matrices and
/// drop shadows the style asks for, and nothing else.
pub(super) fn apply_filters(
    pixmap: &mut sk::Pixmap,
    filters: &[Filter],
    view_scale: f32,
    sample: f32,
) {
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
pub(super) fn apply_matrix(pixmap: &mut sk::Pixmap, matrix: &[f32; 20]) {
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
pub(super) fn scale_alpha(pixmap: &mut sk::Pixmap, opacity: f32) {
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
pub(super) fn blur_rgba(pixmap: &mut sk::Pixmap, sigma: f32) {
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
