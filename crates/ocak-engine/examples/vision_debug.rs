//! `cargo run --release -p ocak-engine --example vision_debug -- <mmproj.gguf> <white|gray|black|cb|rainbow> <edge> [dump.bin]`
//! Runs the CPU Qwen3-VL encoder on the same synthetic raw images as llama.cpp's `llama-mtmd-debug -p encode`
//! (`OCAK_BACKEND=vk`: the Vulkan encoder) and prints the output shape, first values and a checksum. `dump.bin` receives all embeddings as f32
//! (`main` then each DeepStack tap, token-major).
use ocak_engine::vision::Qwen3VlEncoder;

fn image(kind: &str, n: usize) -> Vec<f32> {
    let mut chw = vec![0f32; 3 * n * n];
    for y in 0..n {
        for x in 0..n {
            let rgb = match kind {
                "white" => [1.0; 3],
                "gray" => [0.5; 3],
                "black" => [0.0; 3],
                "cb" => [if (x + y) % 2 == 1 { 0.0 } else { 1.0 }; 3],
                "rainbow" => {
                    let (cx, cy) = (n as f32 / 2.0, n as f32 / 2.0);
                    let max_dist = (cx * cx + cy * cy).sqrt();
                    let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                    let mut hue = dy.atan2(dx) / (2.0 * std::f32::consts::PI);
                    if hue < 0.0 {
                        hue += 1.0;
                    }
                    let sat = ((dx * dx + dy * dy).sqrt() / max_dist).min(1.0);
                    let h6 = hue * 6.0;
                    let i6 = h6 as i32;
                    let f = h6 - i6 as f32;
                    let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
                    match i6 % 6 {
                        0 => [1.0, t, p],
                        1 => [q, 1.0, p],
                        2 => [p, 1.0, t],
                        3 => [p, q, 1.0],
                        4 => [t, p, 1.0],
                        _ => [1.0, p, q],
                    }
                }
                _ => panic!("unknown image kind {kind}"),
            };
            for c in 0..3 {
                // llama-mtmd-debug passes rows of interleaved RGB; mtmd converts them to planar for the graph.
                chw[(c * n + y) * n + x] = rgb[c];
            }
        }
    }
    chw
}

#[cfg(feature = "vulkan")]
fn vk_encode(path: &str, img: &[f32], n: usize, t0: std::time::Instant) -> ocak_engine::vision::VisionEmbeds {
    let enc = ocak_engine::vision_vk::Qwen3VlVkEncoder::load(path).expect("load mmproj");
    eprintln!("load {:.2}s", t0.elapsed().as_secs_f32());
    let t1 = std::time::Instant::now();
    let _warm = enc.encode(img, n, n).expect("encode");
    eprintln!("first encode {:.3}s", t1.elapsed().as_secs_f32());
    let t2 = std::time::Instant::now();
    let out = enc.encode(img, n, n).expect("encode");
    eprintln!("second encode {:.3}s", t2.elapsed().as_secs_f32());
    out
}

#[cfg(not(feature = "vulkan"))]
fn vk_encode(_: &str, _: &[f32], _: usize, _: std::time::Instant) -> ocak_engine::vision::VisionEmbeds {
    panic!("built without the vulkan feature")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap();
    let img = image(&a[2], n);
    let t0 = std::time::Instant::now();
    let out = if std::env::var("OCAK_BACKEND").as_deref() == Ok("vk") {
        vk_encode(&a[1], &img, n, t0)
    } else {
        Qwen3VlEncoder::load(&a[1])
            .expect("load mmproj")
            .encode(&img, n, n)
            .expect("encode")
    };
    eprintln!(
        "encode {:.2}s, grid {:?}, tokens {}, taps {}",
        t0.elapsed().as_secs_f32(),
        out.grid,
        out.main.len(),
        out.deepstack.len()
    );
    let show = |name: &str, v: &Vec<Vec<f32>>| {
        let sum: f64 = v.iter().flatten().map(|&x| x as f64).sum();
        println!("{name}: [{} x {}] sum {sum:.4} first {:?}", v.len(), v[0].len(), &v[0][..6]);
    };
    show("main", &out.main);
    for (i, t) in out.deepstack.iter().enumerate() {
        show(&format!("deepstack{i}"), t);
    }
    if let Some(p) = a.get(4) {
        let mut bytes = Vec::new();
        for v in std::iter::once(&out.main).chain(out.deepstack.iter()) {
            for t in v {
                for x in t {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        std::fs::write(p, bytes).unwrap();
    }
}
