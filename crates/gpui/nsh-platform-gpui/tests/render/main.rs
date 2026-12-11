//! Views drawn by GPUI's renderer offscreen and read back as pixels
//! (feature `shot`: GPUI's headless renderer, Metal on macOS, wgpu on
//! Linux; skipped where the machine has none). A test binary of its own,
//! run on the main thread (no test harness): nsh's main-thread queue
//! belongs to the first app a process makes, and the macOS platform that
//! gives the text system is made on the main thread.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use futures_util::future::{Either, select};
use gpui::{AppContext as _, HeadlessAppContext, px, size};
use nsh_platform_gpui::{App, AppOptions, AppView, Bundle, Root};

/// A PNG of `w` × `h` pixels, its left half red and its right half green,
/// as a data URI.
fn halves(w: u32, h: u32) -> String {
    let image = image::RgbaImage::from_fn(w, h, |x, _| {
        if x < w / 2 {
            image::Rgba([255, 0, 0, 255])
        } else {
            image::Rgba([0, 255, 0, 255])
        }
    });
    let mut png = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    use base64::Engine as _;
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    )
}

/// An SVG of 40 × 20 points, its left half `fill`, its right half empty.
fn half_icon(fill: &str) -> String {
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20" viewBox="0 0 40 20"><rect width="20" height="20" fill="{fill}"/></svg>"#
    );
    use base64::Engine as _;
    format!(
        "data:image/svg+xml;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(svg)
    )
}

/// Turned a quarter clockwise, each picture's left half is on top:
/// a photo turned itself (resampled), a tinted icon in a turned box and a
/// one-color icon (both turned by the GPU), and a photo in a turned,
/// rounded and clipping card (resampled, cut to the card's corners).
fn app() -> String {
    format!(
        r##"
import {{ mount, Image, View }} from "nsh";

const PHOTO = "{photo}";
const ICON = "{icon}";
const RED_ICON = "{red_icon}";

function App() {{
  return (
    <View style={{{{ flex: 1, backgroundColor: "#ffffff" }}}}>
      <Image src={{PHOTO}} style={{{{ position: "absolute", left: 20, top: 30, width: 40, height: 20, transform: [{{ rotate: "90deg" }}] }}}} />
      <View style={{{{ position: "absolute", left: 100, top: 30, width: 40, height: 20, transform: [{{ rotate: "90deg" }}] }}}}>
        <Image src={{ICON}} style={{{{ width: 40, height: 20, tintColor: "#0000ff" }}}} />
      </View>
      <Image src={{RED_ICON}} style={{{{ position: "absolute", left: 180, top: 30, width: 40, height: 20, transform: [{{ rotate: "90deg" }}] }}}} />
      <View style={{{{ position: "absolute", left: 20, top: 100, width: 60, height: 60, borderRadius: 30, overflow: "hidden", transform: [{{ rotate: "90deg" }}] }}}}>
        <Image src={{PHOTO}} style={{{{ width: 60, height: 60 }}}} />
      </View>
    </View>
  );
}}
mount(App);
"##,
        photo = halves(40, 20),
        icon = half_icon("#000000"),
        red_icon = half_icon("#ff0000"),
    )
}

/// Squares 40 × 40 turned by 0°, 30° and 180° (a row each), each with a
/// "T": a text view, one underlined, one with a text shadow, and a canvas's
/// `fillText` (longbridge/nsh#3255: the glyphs stayed upright, and at 180°
/// a text view's were not drawn).
fn turned_text_app() -> String {
    r##"
import { mount, Canvas, Text, View } from "nsh";

function Box(p: { left: number; top: number; angle: number; text?: object; canvas?: boolean }) {
  return (
    <View
      style={{ position: "absolute", left: p.left, top: p.top, width: 40, height: 40, alignItems: "center", justifyContent: "center", backgroundColor: "#38bdf8", transform: `rotate(${p.angle}deg)` }}
    >
      {p.canvas ? (
        <Canvas
          style={{ width: 40, height: 40 }}
          draw={(cx) => {
            cx.fillStyle = "#000000";
            cx.font = "bold 28px sans-serif";
            cx.textAlign = "center";
            cx.textBaseline = "middle";
            cx.fillText("T", 20, 20);
          }}
        />
      ) : (
        <Text style={{ color: "#000000", fontSize: 28, fontWeight: "bold", ...p.text }}>T</Text>
      )}
    </View>
  );
}

function App() {
  return (
    <View style={{ flex: 1, backgroundColor: "#ffffff" }}>
      {[0, 30, 180].flatMap((angle, row) => [
        <Box left={10} top={10 + row * 60} angle={angle} />,
        <Box left={65} top={10 + row * 60} angle={angle} text={{ textDecorationLine: "underline" }} />,
        <Box left={120} top={10 + row * 60} angle={angle} text={{ textShadow: "3px 3px rgb(255,255,255)" }} />,
        <Box left={175} top={10 + row * 60} angle={angle} canvas />,
      ])}
    </View>
  );
}
mount(App);
"##
    .into()
}

/// Dark pixels in the top and bottom halves of the 40 × 40 square at
/// `(x, y)` (window points).
fn ink(shot: &image::RgbaImage, scale: f32, (x, y): (f32, f32)) -> (u32, u32) {
    let (x0, y0, side) = (
        (x * scale) as u32,
        (y * scale) as u32,
        (40.0 * scale) as u32,
    );
    let (mut top, mut bottom) = (0, 0);
    for py in y0..y0 + side {
        for px in x0..x0 + side {
            let p = shot.get_pixel(px, py).0;
            if u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) < 150 {
                if py < y0 + side / 2 {
                    top += 1;
                } else {
                    bottom += 1;
                }
            }
        }
    }
    (top, bottom)
}

/// Text turns with its view: a "T" upright has its ink at the top, turned
/// by 180° at the bottom, in text views and canvases alike.
fn turned_text(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &turned_text_app());
    // (left, top, upright, what).
    let squares = [
        ((10.0, 10.0), true, "an upright text view"),
        ((175.0, 10.0), true, "an upright canvas"),
        // (Not the underlined one: its underline, turned, is at the top.)
        ((10.0, 130.0), false, "a text view turned by 180°"),
        ((175.0, 130.0), false, "a canvas turned by 180°"),
    ];
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let min = (20.0 * scale * scale) as u32;
        let wrong: Vec<String> = squares
            .iter()
            .filter_map(|&(at, upright, what)| {
                let (top, bottom) = ink(&shot, scale, at);
                let (head, foot) = if upright {
                    (top, bottom)
                } else {
                    (bottom, top)
                };
                // The bar of a "T" has more ink than its stem.
                (head < min || 2 * head < 3 * foot).then(|| {
                    format!("{what}: {top} dark pixels in the top half, {bottom} in the bottom")
                })
            })
            .collect();
        // The system's fonts (the glyphs' outlines) are found by a worker.
        if wrong.is_empty() || start.elapsed() > Duration::from_secs(15) {
            if let Some(output) = output {
                let path = output.join("turned-text.png");
                shot.save(&path).unwrap();
                println!("render: turned text screenshot: {}", path.display());
            }
            assert!(wrong.is_empty(), "{}", wrong.join("; "));
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The pixel at window point `(x, y)` of a screenshot `scale` pixels a
/// point.
fn pixel(shot: &image::RgbaImage, scale: f32, (x, y): (f32, f32)) -> [u8; 3] {
    let p = shot.get_pixel((x * scale) as u32, (y * scale) as u32).0;
    [p[0], p[1], p[2]]
}

fn near(a: [u8; 3], b: [u8; 3]) -> bool {
    a.iter().zip(&b).all(|(a, b)| a.abs_diff(*b) <= 24)
}

const WHITE: [u8; 3] = [255, 255, 255];
const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const BLUE: [u8; 3] = [0, 0, 255];

/// What each point should show: (point, color, what it shows).
const EXPECTED: &[((f32, f32), [u8; 3], &str)] = &[
    // The photo (center 40, 40): 20 wide, 40 tall.
    (
        (40.0, 25.0),
        RED,
        "the photo's left half, turned to the top",
    ),
    (
        (40.0, 55.0),
        GREEN,
        "the photo's right half, turned to the bottom",
    ),
    (
        (25.0, 40.0),
        WHITE,
        "left of the turned photo (its upright left half)",
    ),
    // The tinted icon (center 120, 40).
    (
        (120.0, 25.0),
        BLUE,
        "the tinted icon's half, turned to the top",
    ),
    ((120.0, 55.0), WHITE, "the tinted icon's empty half"),
    ((105.0, 40.0), WHITE, "left of the turned tinted icon"),
    // The one-color icon (center 200, 40).
    ((200.0, 25.0), RED, "the red icon's half, turned to the top"),
    ((185.0, 40.0), WHITE, "left of the turned red icon"),
    // The round card (center 50, 130, radius 30).
    (
        (50.0, 110.0),
        RED,
        "the card's photo, its left half turned to the top",
    ),
    (
        (50.0, 150.0),
        GREEN,
        "the card's photo, its right half at the bottom",
    ),
    ((23.0, 103.0), WHITE, "outside the card's round corner"),
];

/// A scroll view 200 × 160 at (20, 10) over 200 × 160 of content, the
/// photo 100 × 80 at its top left, zoomed to 2× around its middle: the
/// viewport shows the content from (50, 40), the photo's right half at
/// twice its size in its top left quarter. `text` adds 60 lines of text
/// under the photo, `steps` zooms by another step every 16 ms.
fn zoom_app(text: bool, steps: bool) -> String {
    let lines = if text {
        r#"<Each of={LINES}>{(i) => <Text style={{ fontSize: 9 }}>Line {i} of zoomed text</Text>}</Each>"#
    } else {
        ""
    };
    let steps = if steps {
        r#"let i = 0;
setInterval(() => {
  i += 1;
  scroll.zoomTo({ scale: 1 + (i % 60) / 20, animated: false });
}, 16);"#
    } else {
        ""
    };
    format!(
        r##"
import {{ mount, Image, Scroll, type ScrollRef, Text, View }} from "nsh";

const PHOTO = "{photo}";
const LINES = Array.from({{ length: 60 }}, (_, i) => i);
let scroll!: ScrollRef;

function App() {{
  return (
    <View style={{{{ flex: 1, backgroundColor: "#ffffff" }}}}>
      <Scroll ref={{scroll}} maximumZoomScale={{4}} zoomScale={{2}} style={{{{ position: "absolute", left: 20, top: 10, width: 200, height: 160 }}}}>
        <View style={{{{ width: 200, height: 160 }}}}>
          <Image src={{PHOTO}} style={{{{ width: 100, height: 80 }}}} />
          {lines}
        </View>
      </Scroll>
    </View>
  );
}}
mount(App);
{steps}
"##,
        photo = halves(100, 80),
    )
}

/// What the zoomed scroll view shows (window points).
const ZOOMED: &[((f32, f32), [u8; 3], &str)] = &[
    (
        (25.0, 15.0),
        GREEN,
        "the photo's right half at the viewport's top left (red unzoomed)",
    ),
    (
        (60.0, 40.0),
        GREEN,
        "content (70, 55), the photo's right half (red unzoomed)",
    ),
    ((115.0, 85.0), GREEN, "near the photo's zoomed bottom right"),
    ((125.0, 40.0), WHITE, "right of the zoomed photo"),
    ((60.0, 100.0), WHITE, "below the zoomed photo"),
    ((230.0, 100.0), WHITE, "outside the scroll view"),
];

/// A frosted-glass bar over two colors: red left, green right, a rounded
/// translucent bar across them, with `backdropFilter` or without (the
/// before state).
fn backdrop_app(filter: bool) -> String {
    let filter = if filter {
        r#", backdropFilter: "blur(10px)""#
    } else {
        ""
    };
    format!(
        r##"
import {{ mount, View }} from "nsh";

function App() {{
  return (
    <View style={{{{ flex: 1, backgroundColor: "#ffffff" }}}}>
      <View style={{{{ position: "absolute", left: 20, top: 20, width: 100, height: 80, backgroundColor: "#ff0000" }}}} />
      <View style={{{{ position: "absolute", left: 120, top: 20, width: 100, height: 80, backgroundColor: "#00ff00" }}}} />
      <View style={{{{ position: "absolute", left: 30, top: 40, width: 180, height: 40, borderRadius: 20, backgroundColor: "rgba(0, 0, 0, 0.25)" {filter} }}}} />
    </View>
  );
}}
mount(App);
"##
    )
}

/// A frosted bar over text: the glyphs behind it are sampled too (blurred
/// ink still darkens the bar, where a backdrop built without them would
/// show its tint alone).
fn backdrop_text_app() -> String {
    r##"
import { mount, Text, View } from "nsh";

function App() {
  return (
    <View style={{ flex: 1, backgroundColor: "#ffffff" }}>
      <Text style={{ position: "absolute", left: 20, top: 20, width: 200, color: "#000000", fontSize: 28 }}>MMMMMMMM</Text>
      <View style={{ position: "absolute", left: 20, top: 20, width: 200, height: 40, backgroundColor: "rgba(255, 255, 255, 0.5)", backdropFilter: "blur(2px)" }} />
    </View>
  );
}
mount(App);
"##
    .into()
}

/// The darkest pixel inside the bar (window points), in sum of channels.
fn darkest(shot: &image::RgbaImage, scale: f32, (x, y): (f32, f32), (w, h): (f32, f32)) -> u32 {
    let (x0, y0) = ((x * scale) as u32, (y * scale) as u32);
    let (x1, y1) = (((x + w) * scale) as u32, ((y + h) * scale) as u32);
    let mut dark = u32::MAX;
    for py in y0..y1.min(shot.height()) {
        for px in x0..x1.min(shot.width()) {
            let p = shot.get_pixel(px, py).0;
            dark = dark.min(u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]));
        }
    }
    dark
}

/// Text behind a frosted bar is sampled: the bar is not its tint alone.
fn backdrop_text(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &backdrop_text_app());
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        // The bar is white at 50% over white where no ink is: 765. Glyphs
        // blurred by 2 points still leave darker pixels (the screenshot
        // shows the first line blurred under the bar, the second sharp
        // below it).
        let dark = darkest(&shot, scale, (25.0, 22.0), (190.0, 36.0));
        if dark < 650 {
            if let Some(output) = output {
                let path = output.join("backdrop-text.png");
                shot.save(&path).unwrap();
                println!("render: backdrop text screenshot: {}", path.display());
            }
            break;
        }
        if start.elapsed() > Duration::from_secs(15) {
            if let Some(output) = output {
                let path = output.join("backdrop-text-failed.png");
                shot.save(&path).unwrap();
                panic!(
                    "text behind the bar was not sampled (darkest {dark}; screenshot: {})",
                    path.display()
                );
            }
            panic!("text behind the bar was not sampled (darkest {dark})");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Two bars over different colors: each samples its own backdrop, from
/// the one log the frame records.
fn backdrop_two_app() -> String {
    r##"
import { mount, View } from "nsh";

function App() {
  return (
    <View style={{ flex: 1, backgroundColor: "#ffffff" }}>
      <View style={{ position: "absolute", left: 20, top: 20, width: 100, height: 100, backgroundColor: "#ff0000" }} />
      <View style={{ position: "absolute", left: 120, top: 20, width: 100, height: 100, backgroundColor: "#00ff00" }} />
      <View style={{ position: "absolute", left: 30, top: 40, width: 70, height: 40, borderRadius: 12, backgroundColor: "rgba(0, 0, 0, 0.3)", backdropFilter: "blur(4px)" }} />
      <View style={{ position: "absolute", left: 140, top: 40, width: 70, height: 40, borderRadius: 12, backgroundColor: "rgba(0, 0, 0, 0.3)", backdropFilter: "blur(4px)" }} />
    </View>
  );
}
mount(App);
"##
    .into()
}

fn backdrop_two(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &backdrop_two_app());
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let left = pixel(&shot, scale, (65.0, 60.0));
        let right = pixel(&shot, scale, (175.0, 60.0));
        if left[0] > 150 && left[1] < 40 && right[1] > 150 && right[0] < 40 {
            if let Some(output) = output {
                let path = output.join("backdrop-two.png");
                shot.save(&path).unwrap();
                println!("render: backdrop two screenshot: {}", path.display());
            }
            break;
        }
        if start.elapsed() > Duration::from_secs(15) {
            panic!("two bars do not sample their own backdrops: {left:?} {right:?}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The bar blurs what is behind it: the red/green edge inside it mixes,
/// the bar's rounded corner cuts the sample, and outside the bar nothing
/// changes. The same bar without `backdropFilter` keeps the edge sharp.
fn backdrop(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &backdrop_app(true));
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let at = |x: f32, y: f32| pixel(&shot, scale, (x, y));
        let edge = at(120.0, 60.0);
        let spread = at(110.0, 60.0);
        let corner = at(31.0, 41.0);
        let outside = at(25.0, 60.0);
        let above = at(60.0, 35.0);
        let mut wrong = Vec::new();
        if !(edge[0] > 30 && edge[1] > 30) {
            wrong.push(format!("the edge inside the bar is not mixed: {edge:?}"));
        }
        if !(spread[0] > 30 && spread[1] > 10) {
            wrong.push(format!("the blur does not spread 10 points: {spread:?}"));
        }
        if !(corner[0] > 200 && corner[1] < 40) {
            wrong.push(format!("the rounded corner shows the tint: {corner:?}"));
        }
        if !near(outside, RED) || !near(above, RED) {
            wrong.push(format!(
                "outside the bar changed: beside {outside:?}, above {above:?}"
            ));
        }
        if wrong.is_empty() {
            if let Some(output) = output {
                let path = output.join("backdrop.png");
                shot.save(&path).unwrap();
                println!("render: backdrop screenshot: {}", path.display());
            }
            break;
        }
        if start.elapsed() > Duration::from_secs(15) {
            if let Some(output) = output {
                let path = output.join("backdrop-failed.png");
                shot.save(&path).unwrap();
                panic!("{} (screenshot: {})", wrong.join("; "), path.display());
            }
            panic!("{}", wrong.join("; "));
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // The same bar without a backdrop: the tint is there, the edge sharp.
    let window = open(cx, &backdrop_app(false));
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let left = pixel(&shot, scale, (118.0, 60.0));
        let right = pixel(&shot, scale, (122.0, 60.0));
        let wrong = if left[0] > 150 && left[1] < 40 && right[1] > 150 && right[0] < 40 {
            None
        } else {
            Some(format!(
                "without backdropFilter the edge is not sharp: {left:?} {right:?}"
            ))
        };
        match wrong {
            None => {
                if let Some(output) = output {
                    let path = output.join("backdrop-control.png");
                    shot.save(&path).unwrap();
                    println!("render: backdrop control screenshot: {}", path.display());
                }
                break;
            }
            Some(wrong) if start.elapsed() > Duration::from_secs(15) => panic!("{wrong}"),
            Some(_) => std::thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// Bands scrolled under a fixed frosted bar: the sample follows the
/// content (the image is not stale), within a second.
fn backdrop_scroll_app() -> String {
    r##"
import { mount, Scroll, View, type ScrollRef } from "nsh";

let scroll!: ScrollRef;
const BANDS = Array.from({ length: 30 }, (_, i) => i);

function App() {
  return (
    <View style={{ flex: 1, backgroundColor: "#ffffff" }}>
      <Scroll ref={scroll} style={{ position: "absolute", left: 20, top: 20, width: 200, height: 140 }}>
        <View style={{ width: 200, height: 1200 }}>
          {BANDS.map((i) => (
            <View key={i} style={{ height: 40, backgroundColor: i % 2 ? "#ff0000" : "#0000ff" }} />
          ))}
        </View>
      </Scroll>
      <View style={{ position: "absolute", left: 20, top: 100, width: 200, height: 40, backgroundColor: "rgba(255, 255, 255, 0.2)", backdropFilter: "blur(8px)" }} />
    </View>
  );
}
mount(App);

setTimeout(() => {
  let y = 0;
  setInterval(() => {
    y = (y + 20) % 400;
    scroll.scrollTo({ y, animated: false });
  }, 32);
}, 1200);
"##
    .into()
}

/// The bar's sample changes as the bands scroll under it: the blur is
/// made again, not left cached.
fn backdrop_scroll(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &backdrop_scroll_app());
    let start = Instant::now();
    // The first frames are before the content is mounted: wait for the
    // bands under the bar to hold still a few frames, then watch them move.
    let mut before: Option<[u8; 3]> = None;
    let mut last = [0u8; 3];
    let mut stable = 0;
    let after = loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let now = pixel(&shot, scale, (120.0, 120.0));
        if now == last {
            stable += 1;
        } else {
            stable = 0;
            last = now;
        }
        if let Some(first) = before {
            let moved = first
                .iter()
                .zip(&now)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            if moved > 30 {
                if let Some(output) = output {
                    let path = output.join("backdrop-scroll.png");
                    shot.save(&path).unwrap();
                    println!("render: backdrop scroll screenshot: {}", path.display());
                }
                break now;
            }
        } else if stable >= 3 && now != [255, 255, 255] {
            before = Some(now);
        }
        if start.elapsed() > Duration::from_secs(5) {
            panic!(
                "the backdrop did not follow the scrolling bands: {:?} stayed",
                before
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    println!(
        "render: backdrop scrolled from {:?} to {:?}",
        before.unwrap(),
        after
    );
}

/// A rotated one-color SVG behind the glass: GPUI draws it with
/// `paint_svg`, which a backdrop cannot replay. The bar is therefore not
/// drawn at all (the red/green edge under it stays sharp) rather than
/// painted over the icon.
fn backdrop_unsampled_app() -> String {
    format!(
        r##"
import {{ mount, Image, View }} from "nsh";

const ICON = "{icon}";

function App() {{
  return (
    <View style={{{{ flex: 1, backgroundColor: "#ffffff" }}}}>
      <View style={{{{ position: "absolute", left: 20, top: 20, width: 100, height: 80, backgroundColor: "#ff0000" }}}} />
      <View style={{{{ position: "absolute", left: 120, top: 20, width: 100, height: 80, backgroundColor: "#00ff00" }}}} />
      <Image src={{ICON}} style={{{{ position: "absolute", left: 150, top: 30, width: 40, height: 20, transform: [{{ rotate: "90deg" }}] }}}} />
      <View style={{{{ position: "absolute", left: 30, top: 40, width: 180, height: 40, borderRadius: 20, backgroundColor: "rgba(0, 0, 0, 0.25)", backdropFilter: "blur(10px)" }}}} />
    </View>
  );
}}
mount(App);
"##,
        icon = half_icon("#000000"),
    )
}

/// The bar over a `paint_svg` icon is not drawn: the edge of the red and
/// green under it stays sharp, where a drawn backdrop would blur it.
fn backdrop_unsampled(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &backdrop_unsampled_app());
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let left = pixel(&shot, scale, (118.0, 60.0));
        let right = pixel(&shot, scale, (122.0, 60.0));
        let sharp = left[0] > 150 && left[1] < 40 && right[1] > 150 && right[0] < 40;
        if sharp {
            if let Some(output) = output {
                let path = output.join("backdrop-unsampled.png");
                shot.save(&path).unwrap();
                println!("render: backdrop unsampled screenshot: {}", path.display());
            }
            break;
        }
        if start.elapsed() > Duration::from_secs(15) {
            if let Some(output) = output {
                let path = output.join("backdrop-unsampled-failed.png");
                shot.save(&path).unwrap();
                panic!(
                    "the backdrop was drawn over content it cannot sample (edge {left:?} {right:?}; screenshot: {})",
                    path.display()
                );
            }
            panic!("the backdrop was drawn over content it cannot sample ({left:?} {right:?})");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Forty frosted cards in a grid, each over its own square: enough open
/// backdrops that the per-primitive test needs a spatial index.
fn backdrop_many_app() -> String {
    r##"
import { mount, View } from "nsh";

const CELLS = Array.from({ length: 40 }, (_, i) => i);

function App() {
  const at = (i: number) => ({ position: "absolute", left: 4 + (i % 10) * 23, top: 4 + Math.floor(i / 10) * 32, width: 22, height: 30 });
  return (
    <View style={{ flex: 1, backgroundColor: "#ffffff" }}>
      {CELLS.map((i) => (
        <View key={`c${i}`} style={{ ...at(i), backgroundColor: i % 2 ? "#ff0000" : "#0000ff" }} />
      ))}
      {CELLS.map((i) => (
        <View key={`g${i}`} style={{ ...at(i), borderRadius: 4, backgroundColor: "rgba(255, 255, 255, 0.3)", backdropFilter: "blur(2px)" }} />
      ))}
    </View>
  );
}
mount(App);
"##
    .into()
}

/// Each of the forty cards samples the square under it (the grid path is
/// used with this many open backdrops).
fn backdrop_many(cx: &mut HeadlessAppContext, output: Option<&Path>) {
    let window = open(cx, &backdrop_many_app());
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        // The first card (blue under it), then the second (red under it).
        let blue = pixel(&shot, scale, (10.0, 15.0));
        let red = pixel(&shot, scale, (33.0, 15.0));
        if blue[2] > 180 && blue[0] < 100 && red[0] > 180 && red[2] < 100 {
            if let Some(output) = output {
                let path = output.join("backdrop-many.png");
                shot.save(&path).unwrap();
                println!("render: backdrop many screenshot: {}", path.display());
            }
            break;
        }
        if start.elapsed() > Duration::from_secs(15) {
            if let Some(output) = output {
                let path = output.join("backdrop-many-failed.png");
                shot.save(&path).unwrap();
                panic!(
                    "forty cards do not sample their squares: {red:?} {blue:?} (screenshot: {})",
                    path.display()
                );
            }
            panic!("forty cards do not sample their squares: {red:?} {blue:?}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A logger that keeps the `backdrop:` lines (`nsh::perf`).
struct BackdropLog {
    lines: Mutex<Vec<String>>,
}

static BACKDROP_LOG: BackdropLog = BackdropLog {
    lines: Mutex::new(Vec::new()),
};

impl log::Log for BackdropLog {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target() == "nsh::perf"
    }

    fn log(&self, record: &log::Record<'_>) {
        if record.target() != "nsh::perf" {
            return;
        }
        let line = record.args().to_string();
        if line.starts_with("backdrop:") {
            self.lines.lock().unwrap().push(line);
        }
    }

    fn flush(&self) {}
}

/// A still bar makes its image once: the frames after it reuse it, so no
/// `backdrop:` line (written when an image is made) appears at rest.
fn backdrop_cache(cx: &mut HeadlessAppContext) {
    if log::set_logger(&BACKDROP_LOG).is_err() {
        println!("render: a logger is already installed; backdrop cache check skipped");
        return;
    }
    log::set_max_level(log::LevelFilter::Debug);
    let window = open(cx, &backdrop_app(true));
    // Wait for the first image, then let startup-only changes settle.
    let start = Instant::now();
    while BACKDROP_LOG.lines.lock().unwrap().is_empty() {
        draw(cx, window);
        if start.elapsed() > Duration::from_secs(10) {
            panic!("the backdrop was never made");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let settle = Instant::now();
    while settle.elapsed() < Duration::from_millis(500) {
        draw(cx, window);
        std::thread::sleep(Duration::from_millis(10));
    }
    BACKDROP_LOG.lines.lock().unwrap().clear();
    for _ in 0..30 {
        draw(cx, window);
        std::thread::sleep(Duration::from_millis(4));
    }
    let remade = BACKDROP_LOG.lines.lock().unwrap().len();
    // Later fixtures and the benchmark need no debug lines formatted, and
    // the tests after this one are not about the log.
    log::set_max_level(log::LevelFilter::Off);
    BACKDROP_LOG.lines.lock().unwrap().clear();
    assert_eq!(
        remade, 0,
        "the cached backdrop was made again {remade} time(s) at rest"
    );
}

fn main() {
    if !cfg!(feature = "js") {
        eprintln!("no JS engine here: skipped");
        return;
    }
    let probe = gpui_platform::current_headless_renderer();
    if !matches!(probe, Ok(Some(_))) {
        eprintln!("no headless renderer here: skipped");
        return;
    }
    drop(probe);
    let text = gpui_platform::current_platform(true).text_system();
    let mut cx = HeadlessAppContext::with_platform(
        text,
        std::sync::Arc::new(()),
        gpui_platform::current_headless_renderer,
    );
    // The engine and the image decoders run on threads of their own.
    cx.allow_parking();
    let output = std::env::var_os("NSH_RENDER_OUTPUT_DIR").map(PathBuf::from);
    if let Some(output) = &output {
        std::fs::create_dir_all(output).unwrap();
    }
    if cfg!(feature = "svg") {
        shows(
            &mut cx,
            &app(),
            EXPECTED,
            "turned-images",
            output.as_deref(),
        );
        println!("render: turned images and icons turn with their views: ok");
    }
    turned_text(&mut cx, output.as_deref());
    println!("render: text turns with its view: ok");
    if cfg!(feature = "backdrop") {
        backdrop(&mut cx, output.as_deref());
        println!("render: backdropFilter blurs what is behind: ok");
        backdrop_text(&mut cx, output.as_deref());
        println!("render: a backdrop samples the glyphs behind it: ok");
        backdrop_two(&mut cx, output.as_deref());
        println!("render: two backdrops sample their own content: ok");
        backdrop_many(&mut cx, output.as_deref());
        println!("render: many backdrops sample their own content: ok");
        // Before the scrolling fixture: its timer keeps redrawing its
        // window, which would make images while this one is watched.
        backdrop_cache(&mut cx);
        println!("render: a still backdrop is not made again: ok");
        backdrop_scroll(&mut cx, output.as_deref());
        println!("render: a backdrop follows scrolling content: ok");
        if cfg!(feature = "svg") {
            backdrop_unsampled(&mut cx, output.as_deref());
            println!("render: a backdrop skips content it cannot sample: ok");
        }
    }
    shows(
        &mut cx,
        &zoom_app(false, false),
        ZOOMED,
        "zoomed-scroll",
        output.as_deref(),
    );
    println!("render: zoomed scroll views draw their content scaled: ok");
    if let Some(output) = &output {
        embedding_screenshots(&mut cx, output);
    }
    if std::env::var_os("NSH_RENDER_BENCH").is_some() {
        backdrop_frames(&mut cx);
        // `NSH_RENDER_BENCH=backdrop` measures only the backdrop fixtures.
        if std::env::var("NSH_RENDER_BENCH").as_deref() != Ok("backdrop") {
            zoom_frames(&mut cx);
            long_input_frames(&mut cx);
        }
    }
}

/// Render fixtures neither read nor write the host's persisted state.
struct RenderStorage;

impl nsh_engine::StorageBackend for RenderStorage {
    fn load(&self) -> Result<BTreeMap<String, String>, String> {
        Ok(BTreeMap::new())
    }

    fn write(&self, _: nsh_engine::StorageChange) -> Result<(), String> {
        Err("render fixtures do not persist storage".into())
    }
}

fn render_options() -> AppOptions {
    AppOptions {
        cache: nsh_engine::CacheOptions::off(),
        storage: Some(Arc::new(RenderStorage)),
        data_dir: Some(std::env::temp_dir().join(format!("nsh-render-{}", std::process::id()))),
        ..Default::default()
    }
}

struct LaidOut(Mutex<Option<futures_channel::oneshot::Sender<()>>>);

/// Ordinary NSH text inherits the host's foreground; the last line opts out.
#[nsh_core::element::component]
fn EmbeddedTheme() -> impl nsh_core::element::IntoElement {
    use nsh_core::prelude::*;

    let ready = nsh_core::element::engine_context::<LaidOut>().unwrap();
    view()
        .size_full()
        .p(Points(20.0))
        .gap(Points(12.0))
        .child(
            text("Embedded section")
                .text_size(Points(20.0))
                .font_weight(FontWeight::SEMIBOLD),
        )
        .child(text("Text follows the host theme."))
        .child(
            text("An explicit muted color stays muted.")
                .text_sm()
                .text_color(rgb(0x778899)),
        )
        .on_layout(move |_: &Bounds<Points>| {
            if let Some(ready) = ready.0.lock().unwrap().take() {
                // This acknowledgement follows the commit on GPUI's own queue.
                drop(nsh_core::element::run_on_main_thread(move || {
                    let _ = ready.send(());
                }));
            }
        })
}

/// Save actual NSH embeddings in both host appearances.
fn embedding_screenshots(cx: &mut HeadlessAppContext, output: &Path) {
    use nsh_core::platform::Appearance;

    let theme = r##"{ "cssVars": {
        "light": { "background": "#f8fafc", "foreground": "#172033" },
        "dark": { "background": "#141821", "foreground": "#edf2f7" }
    } }"##;
    for (name, appearance) in [("light", Appearance::Light), ("dark", Appearance::Dark)] {
        let (tx, rx) = futures_channel::oneshot::channel();
        let options = AppOptions {
            context: nsh_engine::EngineContext::default().with(LaidOut(Mutex::new(Some(tx)))),
            ..render_options()
        };
        let window = cx
            .open_window(size(px(360.0), px(180.0)), |window, cx| {
                cx.new(|cx| AppView::new(options, window, cx))
            })
            .unwrap();
        // Give the engine the host's viewport before loading the content.
        draw(cx, window);
        cx.update(|cx| {
            window
                .update(cx, |view, _, cx| {
                    view.set_theme_json(theme, cx).unwrap();
                    view.set_appearance(appearance, cx);
                    view.load(App::Rust(Root::of::<EmbeddedTheme>()));
                })
                .unwrap();
        });
        // Readiness comes only from layout; this timer just guards against a hang.
        let deadline = cx.background_executor().timer(Duration::from_secs(10));
        cx.foreground_executor().block_test(async {
            match select(rx, deadline).await {
                Either::Left((ready, _)) => ready.expect("layout acknowledgement dropped"),
                Either::Right(_) => panic!("timed out waiting for {name} embedding layout"),
            }
        });
        draw(cx, window);
        let path = output.join(format!("embedding-{name}.png"));
        cx.capture_screenshot(window.into())
            .unwrap()
            .save(&path)
            .unwrap();
        println!("render: embedding screenshot: {}", path.display());
        cx.update(|cx| window.update(cx, |view, _, _| view.stop()).unwrap());
    }
}

/// Opens a 240 × 180 window running `code`.
fn open(cx: &mut HeadlessAppContext, code: &str) -> gpui::WindowHandle<AppView> {
    let options = AppOptions {
        inline_root: true,
        ..render_options()
    };
    let window = cx
        .open_window(size(px(240.0), px(180.0)), |window, cx| {
            cx.new(|cx| AppView::new(options, window, cx))
        })
        .unwrap();
    let code = nsh_bundler::compile_module("App.tsx", code, &[]).unwrap();
    cx.update(|cx| {
        window
            .update(cx, |view, _, _| view.load(App::Js(Bundle::source(code))))
            .unwrap()
    });
    window
}

/// Draws a frame of `window`; how long drawing took.
fn draw(cx: &mut HeadlessAppContext, window: gpui::WindowHandle<AppView>) -> Duration {
    cx.run_until_parked();
    cx.update_window(window.into(), |_, window, cx| {
        window.refresh();
        let start = Instant::now();
        window.draw(cx).clear(cx);
        start.elapsed()
    })
    .unwrap()
}

/// Runs `code` until a frame shows what `expected` says. Saves the last
/// screenshot on failure only when an output directory was requested.
fn shows(
    cx: &mut HeadlessAppContext,
    code: &str,
    expected: &[((f32, f32), [u8; 3], &str)],
    name: &str,
    output: Option<&Path>,
) {
    let window = open(cx, code);
    let start = Instant::now();
    loop {
        draw(cx, window);
        let shot = cx.capture_screenshot(window.into()).unwrap();
        let scale = shot.width() as f32 / 240.0;
        let wrong: Vec<String> = expected
            .iter()
            .filter_map(|&(at, want, what)| {
                let got = pixel(&shot, scale, at);
                (!near(got, want)).then(|| format!("{what} at {at:?}: {got:?}, not {want:?}"))
            })
            .collect();
        if wrong.is_empty() {
            return;
        }
        if start.elapsed() > Duration::from_secs(15) {
            if let Some(output) = output {
                let path = output.join(format!("nsh-{name}.png"));
                shot.save(&path).unwrap();
                panic!("{} (screenshot: {})", wrong.join("; "), path.display());
            }
            panic!("{}", wrong.join("; "));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// What drawing costs while the zoom changes every 16 ms (a new scale,
/// so new glyph sizes, nearly every frame), against the same content at
/// rest: `NSH_RENDER_BENCH=1`.
fn zoom_frames(cx: &mut HeadlessAppContext) {
    for (steps, what) in [(false, "at rest, 2x"), (true, "zooming")] {
        let window = open(cx, &zoom_app(true, steps));
        let warm = Instant::now();
        while warm.elapsed() < Duration::from_secs(2) {
            draw(cx, window);
            std::thread::sleep(Duration::from_millis(8));
        }
        let mut times = Vec::new();
        let mut changed = 0;
        let mut last = cx.capture_screenshot(window.into()).unwrap();
        while times.len() < 240 {
            times.push(draw(cx, window).as_secs_f64() * 1e3);
            if times.len() % 20 == 0 {
                let shot = cx.capture_screenshot(window.into()).unwrap();
                changed += usize::from(shot != last);
                last = shot;
            }
            std::thread::sleep(Duration::from_millis(8));
        }
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "render: {what}: mean {mean:.2} ms, median {:.2} ms, p95 {:.2} ms, max {:.2} ms a frame ({changed} of 12 samples changed)",
            times[times.len() / 2],
            times[times.len() * 95 / 100],
            times[times.len() - 1],
        );
    }
}

/// What a frame costs with a frosted bar at rest (the image cached), with
/// the same bar without a filter, and with bands scrolling under it (the
/// image made again): `NSH_RENDER_BENCH=1`.
fn backdrop_frames(cx: &mut HeadlessAppContext) {
    for (what, code, scrolling) in [
        ("bar without a filter", backdrop_app(false), false),
        ("bar at rest", backdrop_app(true), false),
        ("bar over scrolling bands", backdrop_scroll_app(), true),
        ("40 frosted cards", backdrop_many_app(), false),
    ] {
        let window = open(cx, &code);
        let warm = Instant::now();
        while warm.elapsed() < Duration::from_secs(1) {
            draw(cx, window);
            std::thread::sleep(Duration::from_millis(8));
        }
        let mut times = Vec::new();
        while times.len() < 240 {
            times.push(draw(cx, window).as_secs_f64() * 1e3);
            std::thread::sleep(Duration::from_millis(if scrolling { 8 } else { 4 }));
        }
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "render: backdrop {what}: mean {mean:.2} ms, median {:.2} ms, p95 {:.2} ms, max {:.2} ms a frame",
            times[times.len() / 2],
            times[times.len() * 95 / 100],
            times[times.len() - 1],
        );
    }
}

/// A single-line field holding 10,240 characters, a character added every
/// 16 ms (as typing it does), or at rest.
fn long_input_app(typing: bool) -> String {
    format!(
        r##"
import {{ mount, signal, View }} from "nsh";
import {{ Input }} from "nsh/base";

function App() {{
  const value = signal("abcd".repeat(2560));
  if ({typing}) setInterval(() => value.set(value() + "e"), 16);
  return (
    <View style={{{{ flex: 1, padding: 8 }}}}>
      <Input autoFocus value={{value()}} style={{{{ height: 30 }}}} />
    </View>
  );
}}
mount(App);
"##
    )
}

/// What drawing a frame of a long single-line field costs, at rest and
/// while it grows: `NSH_RENDER_BENCH=1`.
fn long_input_frames(cx: &mut HeadlessAppContext) {
    for (typing, what) in [(false, "long input at rest"), (true, "long input typing")] {
        let window = open(cx, &long_input_app(typing));
        let warm = Instant::now();
        while warm.elapsed() < Duration::from_secs(2) {
            draw(cx, window);
            std::thread::sleep(Duration::from_millis(8));
        }
        let mut times = Vec::new();
        while times.len() < 120 {
            times.push(draw(cx, window).as_secs_f64() * 1e3);
            std::thread::sleep(Duration::from_millis(16));
        }
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "render: {what}: mean {mean:.2} ms, median {:.2} ms, p95 {:.2} ms, max {:.2} ms a frame",
            times[times.len() / 2],
            times[times.len() * 95 / 100],
            times[times.len() - 1],
        );
    }
}
