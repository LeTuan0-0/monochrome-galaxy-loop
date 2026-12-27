// Monochrome Galaxy – Ambient Cinematic Loop Renderer v2 (C++20, multi-threaded)
// Renders a mathematically seamless 18s loop at configurable resolution / fps / bit depth.
// Supports frame-range sharding (for GitHub Actions parallel rendering), 8-bit H.264 and
// 10-bit HEVC output piped directly into ffmpeg, and blue-noise dithered quantization.
//
// Build: g++ -std=c++20 -O3 -pthread -o render_galaxy src/render_galaxy.cpp

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static constexpr float PI = 3.14159265358979323846f;
static constexpr float TWO_PI = 6.28318530717958647692f;
static constexpr int BASE_W = 1080;
static constexpr int BASE_H = 1920;
static constexpr int BN = 64; // blue-noise tile size

static void parallel_rows(int rows, int n_threads, const std::function<void(int, int)>& fn) {
    n_threads = std::max(1, std::min(n_threads, rows));
    if (n_threads == 1) {
        fn(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        int y0 = (t * rows) / n_threads;
        int y1 = ((t + 1) * rows) / n_threads;
        pool.emplace_back([&, y0, y1]() {
            if (y1 > y0) fn(y0, y1);
        });
    }
    for (auto& th : pool) th.join();
}

struct Layer {
    int w = 0, h = 0;
    std::vector<float> data;

    void load(const std::string& path, int width, int height) {
        w = width;
        h = height;
        data.resize(static_cast<size_t>(w) * h);
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::cerr << "ERROR: Failed to open " << path << "\n";
            std::exit(1);
        }
        f.read(reinterpret_cast<char*>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(float)));
        if (!f) {
            std::cerr << "ERROR: Failed to read full data from " << path << "\n";
            std::exit(1);
        }
    }

    inline float at(int x, int y) const {
        x = std::clamp(x, 0, w - 1);
        y = std::clamp(y, 0, h - 1);
        return data[static_cast<size_t>(y) * w + x];
    }

    inline float sample_bilinear(float x, float y) const {
        x = std::clamp(x, 0.0f, float(w - 1) - 1e-4f);
        y = std::clamp(y, 0.0f, float(h - 1) - 1e-4f);
        int x0 = int(x);
        int y0 = int(y);
        float fx = x - x0;
        float fy = y - y0;
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);
        const float* r0 = data.data() + static_cast<size_t>(y0) * w;
        const float* r1 = data.data() + static_cast<size_t>(y1) * w;
        float v0 = r0[x0] + (r0[x1] - r0[x0]) * fx;
        float v1 = r1[x0] + (r1[x1] - r1[x0]) * fx;
        return v0 + (v1 - v0) * fy;
    }

    static inline float cubic_catmull(float p0, float p1, float p2, float p3, float t) {
        float t2 = t * t;
        float t3 = t2 * t;
        return 0.5f * ((2.0f * p1) +
                       (-p0 + p2) * t +
                       (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                       (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
    }

    inline float sample_bicubic(float x, float y) const {
        x = std::clamp(x, 0.0f, float(w - 1) - 1e-4f);
        y = std::clamp(y, 0.0f, float(h - 1) - 1e-4f);
        int ix = int(std::floor(x));
        int iy = int(std::floor(y));
        float fx = x - ix;
        float fy = y - iy;
        float rows[4];
        for (int j = -1; j <= 2; ++j) {
            int yy = std::clamp(iy + j, 0, h - 1);
            const float* r = data.data() + static_cast<size_t>(yy) * w;
            float p0 = r[std::clamp(ix - 1, 0, w - 1)];
            float p1 = r[std::clamp(ix + 0, 0, w - 1)];
            float p2 = r[std::clamp(ix + 1, 0, w - 1)];
            float p3 = r[std::clamp(ix + 2, 0, w - 1)];
            rows[j + 1] = cubic_catmull(p0, p1, p2, p3, fx);
        }
        return cubic_catmull(rows[0], rows[1], rows[2], rows[3], fy);
    }

    // Resample this layer once to target resolution (called at startup).
    void upsample_to(int nw, int nh, bool bicubic, int n_threads) {
        if (nw == w && nh == h) return;
        std::vector<float> out(static_cast<size_t>(nw) * nh);
        const float sx = float(w) / float(nw);
        const float sy = float(h) / float(nh);
        const int ow = w, oh = h;
        parallel_rows(nh, n_threads, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                float fy = (y + 0.5f) * sy - 0.5f;
                float* row = out.data() + static_cast<size_t>(y) * nw;
                for (int x = 0; x < nw; ++x) {
                    float fx = (x + 0.5f) * sx - 0.5f;
                    row[x] = bicubic ? sample_bicubic(fx, fy) : sample_bilinear(fx, fy);
                }
            }
        });
        (void)ow;
        (void)oh;
        data.swap(out);
        w = nw;
        h = nh;
    }
};

// Fast deterministic hash -> [0, 1)
static inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline float hash2f(int x, int y, uint32_t seed) {
    uint32_t h = hash_u32(static_cast<uint32_t>(x) * 374761393u +
                          static_cast<uint32_t>(y) * 668265263u + seed * 1442695041u);
    return (h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float fade5(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

static inline float value_noise2(float x, float y, uint32_t seed) {
    int ix = int(std::floor(x));
    int iy = int(std::floor(y));
    float fx = fade5(x - ix);
    float fy = fade5(y - iy);
    float v00 = hash2f(ix, iy, seed);
    float v10 = hash2f(ix + 1, iy, seed);
    float v01 = hash2f(ix, iy + 1, seed);
    float v11 = hash2f(ix + 1, iy + 1, seed);
    float vx0 = v00 + (v10 - v00) * fx;
    float vx1 = v01 + (v11 - v01) * fx;
    return (vx0 + (vx1 - vx0) * fy) * 2.0f - 1.0f;
}

static float fbm2(float x, float y, uint32_t seed, int octaves = 3) {
    float sum = 0.0f;
    float amp = 0.55f;
    float freq = 1.0f;
    float norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * value_noise2(x * freq, y * freq, seed + i * 97u);
        norm += amp;
        freq *= 2.03f;
        amp *= 0.5f;
    }
    return sum / norm;
}

struct Vec2Field {
    int w = 0, h = 0;
    std::vector<float> ux, uy;

    void build_curl(int width, int height, float scale, uint32_t seed, int octaves, int n_threads) {
        w = width;
        h = height;
        ux.resize(static_cast<size_t>(w) * h);
        uy.resize(static_cast<size_t>(w) * h);
        const float eps = 1.5f;
        parallel_rows(h, n_threads, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                for (int x = 0; x < w; ++x) {
                    float px = x / scale;
                    float py = y / scale;
                    float dpsi_dx = (fbm2(px + eps / scale, py, seed, octaves) -
                                     fbm2(px - eps / scale, py, seed, octaves)) / (2.0f * eps);
                    float dpsi_dy = (fbm2(px, py + eps / scale, seed, octaves) -
                                     fbm2(px, py - eps / scale, seed, octaves)) / (2.0f * eps);
                    // Divergence-free curl: (dpsi/dy, -dpsi/dx), scaled to ~unit RMS
                    size_t idx = static_cast<size_t>(y) * w + x;
                    ux[idx] = dpsi_dy * scale * 0.45f;
                    uy[idx] = -dpsi_dx * scale * 0.45f;
                }
            }
        });
        // Normalize RMS magnitude to ~1.0 so displacement amplitudes are exact in pixels
        double sum2 = 0.0;
        for (size_t i = 0; i < ux.size(); ++i) sum2 += ux[i] * ux[i] + uy[i] * uy[i];
        float rms = float(std::sqrt(sum2 / std::max<size_t>(1, ux.size())));
        float inv = (rms > 1e-6f) ? (1.0f / rms) : 1.0f;
        for (size_t i = 0; i < ux.size(); ++i) {
            ux[i] *= inv;
            uy[i] *= inv;
        }
    }

    inline void sample(float fx, float fy, float& ox, float& oy) const {
        fx = std::clamp(fx, 0.0f, float(w - 1) - 1e-4f);
        fy = std::clamp(fy, 0.0f, float(h - 1) - 1e-4f);
        int x0 = int(fx), y0 = int(fy);
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);
        float tx = fx - x0, ty = fy - y0;
        size_t i00 = static_cast<size_t>(y0) * w + x0;
        size_t i10 = static_cast<size_t>(y0) * w + x1;
        size_t i01 = static_cast<size_t>(y1) * w + x0;
        size_t i11 = static_cast<size_t>(y1) * w + x1;
        float vx0 = ux[i00] + (ux[i10] - ux[i00]) * tx;
        float vx1 = ux[i01] + (ux[i11] - ux[i01]) * tx;
        ox = vx0 + (vx1 - vx0) * ty;
        float vy0 = uy[i00] + (uy[i10] - uy[i00]) * tx;
        float vy1 = uy[i01] + (uy[i11] - uy[i01]) * tx;
        oy = vy0 + (vy1 - vy0) * ty;
    }
};

struct DustMote {
    float x0, y0;
    float drift_x, drift_y;
    float orbit_rx, orbit_ry;
    float phase;
    float radius;
    float brightness;
    float twinkle_amp;
    int twinkle_harm;
    int plane; // 0 = far, 1 = mid, 2 = foreground soft bokeh
};

static inline float soft_shoulder(float v) {
    // Pure linear up to 0.88, smooth asymptotic filmic compression above 0.88 -> 1.0
    if (v <= 0.0f) return 0.0f;
    if (v <= 0.88f) return v;
    float t = v - 0.88f;
    return 0.88f + 0.12f * (t / (t + 0.12f));
}

static void print_usage() {
    std::cerr << "Usage: render_galaxy --work DIR --out FILE --cx X --cy Y --total-frames N\n"
              << "  [--fps 60] [--start 0] [--end N] [--width 1080] [--height 1920]\n"
              << "  [--bit-depth 8|10] [--codec h264|hevc] [--crf F] [--preset P]\n"
              << "  [--stills DIR] [--spiral-sign 1.0]\n";
}

struct Config {
    std::string work_dir, out_path, stills_dir;
    float core_cx = 0.0f, core_cy = 0.0f;
    int total_frames = 540;
    int start_frame = 0, end_frame = -1;
    int fps = 30;
    int W = 1080, H = 1920;
    int bit_depth = 8;
    std::string codec = "h264";
    float crf = -1.0f;
    std::string preset;
    float spiral_sign = 1.0f;
};

int main(int argc, char** argv) {
    Config cfg;
    bool have_cx = false, have_cy = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "ERROR: missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--work") cfg.work_dir = need("--work");
        else if (a == "--out") cfg.out_path = need("--out");
        else if (a == "--stills") cfg.stills_dir = need("--stills");
        else if (a == "--cx") { cfg.core_cx = std::stof(need("--cx")); have_cx = true; }
        else if (a == "--cy") { cfg.core_cy = std::stof(need("--cy")); have_cy = true; }
        else if (a == "--total-frames") cfg.total_frames = std::stoi(need("--total-frames"));
        else if (a == "--start") cfg.start_frame = std::stoi(need("--start"));
        else if (a == "--end") cfg.end_frame = std::stoi(need("--end"));
        else if (a == "--fps") cfg.fps = std::stoi(need("--fps"));
        else if (a == "--width") cfg.W = std::stoi(need("--width"));
        else if (a == "--height") cfg.H = std::stoi(need("--height"));
        else if (a == "--bit-depth") cfg.bit_depth = std::stoi(need("--bit-depth"));
        else if (a == "--codec") cfg.codec = need("--codec");
        else if (a == "--crf") cfg.crf = std::stof(need("--crf"));
        else if (a == "--preset") cfg.preset = need("--preset");
        else if (a == "--spiral-sign") cfg.spiral_sign = std::stof(need("--spiral-sign"));
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else { std::cerr << "ERROR: unknown argument " << a << "\n"; print_usage(); return 1; }
    }
    if (cfg.work_dir.empty() || !have_cx || !have_cy) {
        std::cerr << "ERROR: --work, --cx, --cy are required\n";
        print_usage();
        return 1;
    }
    const bool stills_mode = !cfg.stills_dir.empty();
    if (!stills_mode && cfg.out_path.empty()) {
        std::cerr << "ERROR: --out is required unless --stills is used\n";
        return 1;
    }
    if (cfg.end_frame < 0) cfg.end_frame = cfg.total_frames;
    cfg.start_frame = std::clamp(cfg.start_frame, 0, cfg.total_frames);
    cfg.end_frame = std::clamp(cfg.end_frame, cfg.start_frame, cfg.total_frames);
    if (cfg.end_frame <= cfg.start_frame) {
        std::cerr << "ERROR: empty frame range\n";
        return 1;
    }
    const int W = cfg.W;
    const int H = cfg.H;
    if (W <= 0 || H <= 0 || (W % 2) != 0 || (H % 2) != 0) {
        std::cerr << "ERROR: width/height must be positive even integers\n";
        return 1;
    }
    if (cfg.bit_depth != 8 && cfg.bit_depth != 10) {
        std::cerr << "ERROR: bit-depth must be 8 or 10\n";
        return 1;
    }
    if (stills_mode) cfg.bit_depth = 8; // stills are always 8-bit PGM
    if (cfg.codec != "h264" && cfg.codec != "hevc") {
        std::cerr << "ERROR: codec must be h264 or hevc\n";
        return 1;
    }
    if (cfg.crf < 0.0f) cfg.crf = (cfg.codec == "h264") ? 15.0f : 16.0f;
    if (cfg.preset.empty()) cfg.preset = (cfg.codec == "h264") ? "slow" : "medium";

    const int n_threads = std::max(1, int(std::thread::hardware_concurrency()));
    const float S = float(W) / float(BASE_W);
    const float expected_h = float(BASE_H) * S;
    if (std::abs(float(H) - expected_h) > 1.0f) {
        std::cerr << "WARNING: height " << H << " differs from expected 9:16 height " << expected_h
                  << "; geometry is scaled by width\n";
    }

    std::cout << "Loading float32 base layers (" << BASE_W << "x" << BASE_H << ") from "
              << cfg.work_dir << " ...\n";
    Layer gas_low, detail_high, stars_layer, star_amp, star_psin, star_pcos, star_harm;
    Layer core_mask, core_wide, galaxy_mask, fg_mask, bloom_tight, bloom_wide, wave_mask;
    gas_low.load(cfg.work_dir + "/gas_low.f32", BASE_W, BASE_H);
    detail_high.load(cfg.work_dir + "/detail_high.f32", BASE_W, BASE_H);
    stars_layer.load(cfg.work_dir + "/stars_layer.f32", BASE_W, BASE_H);
    star_amp.load(cfg.work_dir + "/star_twinkle_amp.f32", BASE_W, BASE_H);
    star_psin.load(cfg.work_dir + "/star_phase_sin.f32", BASE_W, BASE_H);
    star_pcos.load(cfg.work_dir + "/star_phase_cos.f32", BASE_W, BASE_H);
    star_harm.load(cfg.work_dir + "/star_harm.f32", BASE_W, BASE_H);
    core_mask.load(cfg.work_dir + "/core_mask.f32", BASE_W, BASE_H);
    core_wide.load(cfg.work_dir + "/core_wide.f32", BASE_W, BASE_H);
    galaxy_mask.load(cfg.work_dir + "/galaxy_mask.f32", BASE_W, BASE_H);
    fg_mask.load(cfg.work_dir + "/fg_cloud_mask.f32", BASE_W, BASE_H);
    bloom_tight.load(cfg.work_dir + "/bloom_tight.f32", BASE_W, BASE_H);
    bloom_wide.load(cfg.work_dir + "/bloom_wide.f32", BASE_W, BASE_H);
    wave_mask.load(cfg.work_dir + "/wave_arm_mask.f32", BASE_W, BASE_H);

    if (W != BASE_W || H != BASE_H) {
        std::cout << "Resampling layers to " << W << "x" << H << " ...\n";
        gas_low.upsample_to(W, H, true, n_threads);
        detail_high.upsample_to(W, H, true, n_threads);
        stars_layer.upsample_to(W, H, true, n_threads);
        star_amp.upsample_to(W, H, false, n_threads);
        star_psin.upsample_to(W, H, false, n_threads);
        star_pcos.upsample_to(W, H, false, n_threads);
        star_harm.upsample_to(W, H, false, n_threads);
        core_mask.upsample_to(W, H, false, n_threads);
        core_wide.upsample_to(W, H, false, n_threads);
        galaxy_mask.upsample_to(W, H, false, n_threads);
        fg_mask.upsample_to(W, H, false, n_threads);
        bloom_tight.upsample_to(W, H, false, n_threads);
        bloom_wide.upsample_to(W, H, false, n_threads);
        wave_mask.upsample_to(W, H, false, n_threads);
    }

    // Load blue-noise tile (fallback: deterministic interleaved gradient noise)
    std::vector<float> blue(static_cast<size_t>(BN) * BN);
    bool have_blue = false;
    {
        std::ifstream bf(cfg.work_dir + "/blue_noise.f32", std::ios::binary);
        if (bf) {
            if (bf.read(reinterpret_cast<char*>(blue.data()),
                        static_cast<std::streamsize>(blue.size() * sizeof(float)))) {
                have_blue = true;
            }
        }
    }
    if (!have_blue) {
        for (int y = 0; y < BN; ++y) {
            for (int x = 0; x < BN; ++x) {
                float a = 0.06711056f * x + 0.00583715f * y;
                a = a - std::floor(a);
                float b = 52.9829189f * a;
                blue[static_cast<size_t>(y) * BN + x] = b - std::floor(b);
            }
        }
        std::cout << "NOTE: blue_noise.f32 not found; using interleaved gradient noise fallback\n";
    } else {
        std::cout << "Loaded 64x64 blue-noise threshold tile\n";
    }
    for (auto& b : blue) b = std::clamp(b, 0.0f, 0.999999f);

    // Precompute half-res curl-noise bases for silky, 100% divergence-free periodic morphing
    const int FW = W / 2, FH = H / 2;
    std::cout << "Building procedural divergence-free curl & shimmer fields (" << FW << "x" << FH
              << ") on " << n_threads << " threads ...\n" << std::flush;
    Vec2Field curl_macro_a, curl_macro_b, curl_fine_a, curl_fine_b;
    curl_macro_a.build_curl(FW, FH, 115.0f * S, 101u, 3, n_threads);
    curl_macro_b.build_curl(FW, FH, 115.0f * S, 202u, 3, n_threads);
    curl_fine_a.build_curl(FW, FH, 52.0f * S, 303u, 3, n_threads);
    curl_fine_b.build_curl(FW, FH, 52.0f * S, 404u, 3, n_threads);

    // Precompute 2 shimmer FBM fields (for periodic breathing cloud luminosity)
    std::vector<float> shimmer_a(static_cast<size_t>(FW) * FH);
    std::vector<float> shimmer_b(static_cast<size_t>(FW) * FH);
    parallel_rows(FH, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            for (int x = 0; x < FW; ++x) {
                size_t idx = static_cast<size_t>(y) * FW + x;
                shimmer_a[idx] = fbm2(x / (85.0f * S), y / (85.0f * S), 505u, 3);
                shimmer_b[idx] = fbm2(x / (85.0f * S), y / (85.0f * S), 606u, 3);
            }
        }
    });

    // Precompute static elliptical differential swirl field + logarithmic spiral phase
    std::vector<float> swirl_vx(static_cast<size_t>(W) * H);
    std::vector<float> swirl_vy(static_cast<size_t>(W) * H);
    std::vector<float> spiral_psi(static_cast<size_t>(W) * H);

    const float tilt = -10.0f * PI / 180.0f;
    const float ct = std::cos(tilt), st = std::sin(tilt);
    const float ell_y = 1.32f;
    const float core_cx_s = cfg.core_cx * S;
    const float core_cy_s = cfg.core_cy * S;
    const float spiral_sign = cfg.spiral_sign;

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t idx = static_cast<size_t>(y) * W + x;
                float dx = x - core_cx_s;
                float dy = y - core_cy_s;
                // Rotate into galaxy aligned frame
                float rx = dx * ct + dy * st;
                float ry = (-dx * st + dy * ct) / ell_y;
                float r = std::hypot(rx, ry);
                float phi = std::atan2(ry, rx);

                // Differential Keplerian-inspired angular velocity (scaled radii)
                float r_rise = std::clamp(r / (70.0f * S), 0.0f, 1.0f);
                r_rise = r_rise * r_rise * (3.0f - 2.0f * r_rise);
                float omega = r_rise / (1.0f + std::pow(r / (225.0f * S), 1.25f));
                float tx_g = -ry * spiral_sign;
                float ty_g = rx * spiral_sign;
                float tx_r = tx_g;
                float ty_r = ty_g * ell_y;
                float vx = tx_r * ct - ty_r * st;
                float vy = tx_r * st + ty_r * ct;
                float vmag = std::hypot(vx, vy);
                float speed = 1.65f * omega;
                if (vmag > 1e-5f) {
                    swirl_vx[idx] = (vx / vmag) * speed;
                    swirl_vy[idx] = (vy / vmag) * speed;
                } else {
                    swirl_vx[idx] = 0.0f;
                    swirl_vy[idx] = 0.0f;
                }

                float r_norm = std::max(r / (90.0f * S), 0.25f);
                spiral_psi[idx] = 2.0f * phi + spiral_sign * 3.1f * std::log(r_norm);
            }
        }
    });

    // Generate subtle, tasteful 3D cosmic dust motes (seamless closed/faded paths!)
    std::mt19937 rng(20261226);
    std::uniform_real_distribution<float> U01(0.0f, 1.0f);
    std::vector<DustMote> motes;
    for (int i = 0; i < 60; ++i) {
        DustMote m{};
        m.x0 = 40.0f + U01(rng) * (BASE_W - 80.0f);
        m.y0 = 40.0f + U01(rng) * (BASE_H - 80.0f);
        m.drift_x = (U01(rng) - 0.5f) * 32.0f;
        m.drift_y = -12.0f - U01(rng) * 24.0f;
        m.orbit_rx = 10.0f + U01(rng) * 16.0f;
        m.orbit_ry = 8.0f + U01(rng) * 12.0f;
        m.phase = U01(rng) * TWO_PI;
        m.radius = 1.0f + U01(rng) * 1.1f;
        m.brightness = 0.24f + U01(rng) * 0.30f;
        m.twinkle_amp = 0.30f + U01(rng) * 0.25f;
        m.twinkle_harm = 1 + int(U01(rng) * 2.0f);
        m.plane = 0;
        motes.push_back(m);
    }
    for (int i = 0; i < 42; ++i) {
        DustMote m{};
        m.x0 = 50.0f + U01(rng) * (BASE_W - 100.0f);
        m.y0 = 60.0f + U01(rng) * (BASE_H - 120.0f);
        m.drift_x = (U01(rng) - 0.5f) * 48.0f;
        m.drift_y = -18.0f - U01(rng) * 32.0f;
        m.orbit_rx = 16.0f + U01(rng) * 24.0f;
        m.orbit_ry = 12.0f + U01(rng) * 18.0f;
        m.phase = U01(rng) * TWO_PI;
        m.radius = 1.8f + U01(rng) * 1.8f;
        m.brightness = 0.16f + U01(rng) * 0.22f;
        m.twinkle_amp = 0.25f + U01(rng) * 0.25f;
        m.twinkle_harm = 1 + int(U01(rng) * 2.0f);
        m.plane = 1;
        motes.push_back(m);
    }
    for (int i = 0; i < 18; ++i) {
        DustMote m{};
        m.x0 = 60.0f + U01(rng) * (BASE_W - 120.0f);
        m.y0 = 120.0f + U01(rng) * (BASE_H - 240.0f);
        m.drift_x = (U01(rng) - 0.5f) * 75.0f;
        m.drift_y = -28.0f - U01(rng) * 44.0f;
        m.orbit_rx = 26.0f + U01(rng) * 30.0f;
        m.orbit_ry = 16.0f + U01(rng) * 24.0f;
        m.phase = U01(rng) * TWO_PI;
        m.radius = 5.2f + U01(rng) * 5.8f;
        m.brightness = 0.085f + U01(rng) * 0.095f;
        m.twinkle_amp = 0.35f;
        m.twinkle_harm = 1;
        m.plane = 2;
        motes.push_back(m);
    }
    // Scale every mote into target-resolution pixel coordinates
    for (auto& m : motes) {
        m.x0 *= S; m.y0 *= S;
        m.drift_x *= S; m.drift_y *= S;
        m.orbit_rx *= S; m.orbit_ry *= S;
        m.radius *= S;
    }

    // Open ffmpeg pipe if in video mode
    FILE* ff = nullptr;
    if (!stills_mode) {
        const int keyint = cfg.fps * 2;
        const int minkey = keyint;
        const std::string in_pix = (cfg.bit_depth == 10) ? "gray16le" : "gray";
        const std::string out_pix = (cfg.bit_depth == 10) ? "yuv420p10le" : "yuv420p";
        std::ostringstream cmd;
        cmd << "ffmpeg -y -hide_banner -loglevel warning "
            << "-f rawvideo -pixel_format " << in_pix
            << " -video_size " << W << "x" << H
            << " -framerate " << cfg.fps << " -i pipe:0 "
            << "-vf \"format=" << out_pix << "\" ";
        if (cfg.codec == "h264") {
            std::string level;
            if (W >= 2000 || H >= 2000) level = (cfg.fps > 30) ? "5.2" : "5.1";
            else level = (cfg.fps > 30) ? "4.2" : "4.0";
            cmd << "-c:v libx264 -preset " << cfg.preset << " -crf " << cfg.crf
                << " -profile:v high -level " << level << " -pix_fmt " << out_pix
                << " -x264-params \"aq-mode=3:aq-strength=0.9:deblock=-1,-1:bframes=3:ref=4"
                << ":keyint=" << keyint << ":min-keyint=" << minkey << ":scenecut=0\" ";
        } else {
            cmd << "-c:v libx265 -preset " << cfg.preset << " -crf " << cfg.crf;
            if (cfg.bit_depth == 10) {
                cmd << " -profile:v main10 -pix_fmt yuv420p10le";
            } else {
                cmd << " -profile:v main -pix_fmt yuv420p";
            }
            cmd << " -tag:v hvc1"
                << " -x265-params \"log-level=error:aq-mode=3:aq-strength=0.9:deblock=-1,-1"
                << ":bframes=4:ref=4:keyint=" << keyint << ":min-keyint=" << minkey
                << ":scenecut=0:colorprim=bt709:transfer=bt709:colormatrix=bt709\" ";
        }
        cmd << "-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv "
            << "-movflags +faststart \"" << cfg.out_path << "\"";
        std::cout << "Launching ffmpeg encoder (" << cfg.codec << ", " << cfg.bit_depth
                  << "-bit, CRF " << cfg.crf << ", preset " << cfg.preset << ") ...\n";
        ff = popen(cmd.str().c_str(), "w");
        if (!ff) {
            std::cerr << "ERROR: popen(ffmpeg) failed\n";
            return 1;
        }
    }

    std::vector<uint8_t> frame_u8;
    std::vector<uint16_t> frame_u16;
    if (cfg.bit_depth == 10) frame_u16.resize(static_cast<size_t>(W) * H);
    else frame_u8.resize(static_cast<size_t>(W) * H);
    std::vector<float> frame_f(static_cast<size_t>(W) * H);

    // Choose which frames to render
    std::vector<int> frames_to_render;
    if (stills_mode) {
        for (int k : {0, cfg.total_frames / 4, cfg.total_frames / 2,
                      (3 * cfg.total_frames) / 4, cfg.total_frames - 1}) {
            frames_to_render.push_back(k);
        }
    } else {
        frames_to_render.reserve(cfg.end_frame - cfg.start_frame);
        for (int k = cfg.start_frame; k < cfg.end_frame; ++k) frames_to_render.push_back(k);
    }

    std::cout << "Rendering " << frames_to_render.size() << " frame(s) [" << frames_to_render.front()
              << ", " << frames_to_render.back() << "] of " << cfg.total_frames << " on "
              << n_threads << " threads (" << W << "x" << H << " @ " << cfg.fps << " fps)...\n"
              << std::flush;

    auto render_one_frame = [&](int frame_idx) {
        const float u = float(frame_idx) / float(cfg.total_frames); // [0, 1)
        const float theta = TWO_PI * u;
        const float c1 = std::cos(theta), s1 = std::sin(theta);
        const float c2 = std::cos(2.0f * theta), s2 = std::sin(2.0f * theta);

        // Dual-phase monotonic forward flow parameters for smooth gas_low layer
        const float p0 = u;
        const float p1 = (u + 0.5f >= 1.0f) ? (u - 0.5f) : (u + 0.5f);
        const float w0 = 0.5f * (1.0f - c1);
        const float w1 = 1.0f - w0;
        const float dp0 = p0 - 0.5f;
        const float dp1 = p1 - 0.5f;

        // Foreground cloud parallax drift
        const float fg_dx = 22.0f * S * s1;
        const float fg_dy = (10.5f * S) * (1.0f - c1) - 10.5f * S;
        // Distant background star subtle counter-parallax
        const float bg_dx = -6.5f * S * s1;
        const float bg_dy = (-3.2f * S) * (1.0f - c1) + 3.2f * S;

        // Periodic breathing core & volumetric bloom modulation
        const float core_pulse = 1.0f + 0.145f * std::sin(theta - 0.3f) + 0.040f * std::sin(2.0f * theta + 0.8f);
        const float bloom_pulse_tight = 1.0f + 0.30f * std::sin(theta - 0.5f) + 0.09f * std::sin(2.0f * theta + 0.4f);
        const float bloom_pulse_wide  = 1.0f + 0.25f * std::sin(theta - 0.9f);

        // Amplitudes scaled with resolution (defined in 1080x1920 virtual pixels)
        const float gas_swirl_amp   = 68.0f * S;
        const float gas_curl_amp    = 26.0f * S;
        const float sharp_swirl_amp = 16.5f * S;
        const float sharp_wave_amp  = 10.5f * S;
        const float sharp_curl_amp  = 9.0f * S;
        const float dust_shear_lag  = 0.90f;
        const float s1_lag = std::sin(theta - dust_shear_lag);
        const float c1_lag = std::cos(theta - dust_shear_lag);
        const float fg_wisp_amp = 10.5f * S;

        // Multi-threaded horizontal strip rendering
        parallel_rows(H, n_threads, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const float fy_half = y * 0.5f;
                const int row_off = y * W;
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(row_off + x);
                    const float fx_half = x * 0.5f;

                    const float g_mask = galaxy_mask.data[idx];
                    const float f_mask_rest = fg_mask.data[idx];

                    // Sample periodic multi-octave divergence-free curl fields
                    float mAx, mAy, mBx, mBy, fAx, fAy, fBx, fBy;
                    curl_macro_a.sample(fx_half, fy_half, mAx, mAy);
                    curl_macro_b.sample(fx_half, fy_half, mBx, mBy);
                    curl_fine_a.sample(fx_half, fy_half, fAx, fAy);
                    curl_fine_b.sample(fx_half, fy_half, fBx, fBy);

                    const float cm_x = c1 * mAx + s1 * mBx;
                    const float cm_y = c1 * mAy + s1 * mBy;
                    const float cf_x = c1 * fAx + s1 * fBx + 0.45f * (c2 * mAx - s2 * mAy);
                    const float cf_y = c1 * fAy + s1 * fBy + 0.45f * (c2 * mAy + s2 * mAx);

                    const float swx = swirl_vx[idx];
                    const float swy = swirl_vy[idx];

                    // --- 1. SMOOTH GAS LAYER (Dual-phase monotonic forward swirl + organic curl) ---
                    const float flow_x = (swx * gas_swirl_amp + (mAx * 0.7f + fAx * 0.3f) * gas_curl_amp) * g_mask;
                    const float flow_y = (swy * gas_swirl_amp + (mAy * 0.7f + fAy * 0.3f) * gas_curl_amp) * g_mask;
                    const float g0 = gas_low.sample_bilinear(x - dp0 * flow_x - cm_x * 7.5f * S * g_mask,
                                                             y - dp0 * flow_y - cm_y * 7.5f * S * g_mask);
                    const float g1 = gas_low.sample_bilinear(x - dp1 * flow_x - cm_x * 7.5f * S * g_mask,
                                                             y - dp1 * flow_y - cm_y * 7.5f * S * g_mask);
                    float gas_val = w0 * g0 + w1 * g1;

                    // --- 2. SHARP FILAMENT & DARK DUST LAYER (Ghost-free crisp micro-motion) ---
                    const float psi = spiral_psi[idx];
                    const float spiral_wave_disp = std::sin(psi - theta);
                    const float spiral_wave_lag  = std::sin(psi - theta - dust_shear_lag);

                    const float bright_dx = (swx * sharp_swirl_amp * s1 +
                                             swx * sharp_wave_amp * spiral_wave_disp +
                                             cf_x * sharp_curl_amp) * g_mask;
                    const float bright_dy = (swy * sharp_swirl_amp * s1 +
                                             swy * sharp_wave_amp * spiral_wave_disp +
                                             cf_y * sharp_curl_amp) * g_mask;
                    const float dh_bright = detail_high.sample_bicubic(x - bright_dx, y - bright_dy);

                    const float dust_dx = (swx * (sharp_swirl_amp * 0.72f) * s1_lag +
                                           swx * (sharp_wave_amp * 0.72f) * spiral_wave_lag +
                                           (c1_lag * fAx + s1_lag * fBx) * (sharp_curl_amp * 0.75f)) * g_mask;
                    const float dust_dy = (swy * (sharp_swirl_amp * 0.72f) * s1_lag +
                                           swy * (sharp_wave_amp * 0.72f) * spiral_wave_lag +
                                           (c1_lag * fAy + s1_lag * fBy) * (sharp_curl_amp * 0.75f)) * g_mask;
                    const float dh_dust = detail_high.sample_bicubic(x - dust_dx, y - dust_dy);

                    float ridge_w = std::clamp((dh_bright + 0.03f) / 0.06f, 0.0f, 1.0f);
                    float dh_val = dh_dust * (1.0f - ridge_w) + dh_bright * ridge_w;

                    float mid_nebula = std::max(0.0f, gas_val + dh_val);

                    // --- 3. FOREGROUND DARK CUMULUS CLOUDS ---
                    const float fg_sx = x - fg_dx - cm_x * fg_wisp_amp * f_mask_rest;
                    const float fg_sy = y - fg_dy - cm_y * fg_wisp_amp * f_mask_rest;
                    const float fg_alpha = fg_mask.sample_bilinear(fg_sx, fg_sy);
                    if (fg_alpha > 0.002f) {
                        float fg_g = gas_low.sample_bilinear(fg_sx - cf_x * 1.6f * S, fg_sy - cf_y * 1.6f * S);
                        float fg_d = detail_high.sample_bicubic(fg_sx - cf_x * 1.1f * S, fg_sy - cf_y * 1.1f * S);
                        float fg_val = std::max(0.0f, fg_g + fg_d);
                        fg_val *= (0.985f + 0.015f * s1);
                        mid_nebula = mid_nebula * (1.0f - fg_alpha) + fg_val * fg_alpha;
                    }

                    // --- 4. SUBTLE PERIODIC SHIMMER & OUTWARD SPIRAL LIGHT WAVE ---
                    int hxi = std::clamp(int(fx_half), 0, FW - 1);
                    int hyi = std::clamp(int(fy_half), 0, FH - 1);
                    size_t hidx = static_cast<size_t>(hyi) * FW + hxi;
                    float shim = c1 * shimmer_a[hidx] + s1 * shimmer_b[hidx];
                    float lum_gate = std::clamp((mid_nebula - 0.06f) / 0.28f, 0.0f, 1.0f);
                    mid_nebula *= (1.0f + 0.115f * shim * lum_gate * (1.0f - 0.6f * fg_alpha));

                    const float w_mask = wave_mask.data[idx];
                    if (w_mask > 0.002f) {
                        float crest = 0.5f + 0.5f * std::cos(psi - theta);
                        float wave_glow = crest * crest * std::sqrt(crest);
                        mid_nebula += 0.19f * wave_glow * w_mask * (0.38f + 0.62f * mid_nebula);
                    }

                    // --- 5. CORE BREATHING & VOLUMETRIC BLOOM ---
                    const float cm = core_mask.data[idx];
                    const float cw = core_wide.data[idx];
                    mid_nebula *= (1.0f + (core_pulse - 1.0f) * (0.95f * cm + 0.35f * cw));
                    float b_tight = bloom_tight.data[idx];
                    float b_wide = bloom_wide.data[idx];
                    float bloom = 0.135f * b_tight * bloom_pulse_tight +
                                  0.105f * b_wide * bloom_pulse_wide;
                    float val = mid_nebula + bloom * (0.25f + 0.75f * (1.0f - fg_alpha));

                    // --- 6. ORIGINAL EXTRACTED STARS ---
                    float st_dx = bg_dx * (1.0f - g_mask) + (swx * sharp_swirl_amp * 0.35f * s1) * g_mask;
                    float st_dy = bg_dy * (1.0f - g_mask) + (swy * sharp_swirl_amp * 0.35f * s1) * g_mask;
                    float s_val = stars_layer.sample_bicubic(x - st_dx, y - st_dy);
                    if (s_val > 0.003f) {
                        float amp = star_amp.data[idx];
                        if (amp > 0.001f) {
                            float harm = star_harm.data[idx];
                            float sp = star_psin.data[idx];
                            float cp = star_pcos.data[idx];
                            float sh = std::sin(harm * theta);
                            float ch = std::cos(harm * theta);
                            float tw = sh * cp + ch * sp;
                            s_val *= std::max(0.45f, 1.0f + std::min(0.42f, amp * 1.95f) * tw);
                        }
                        val += s_val * (1.0f - 0.55f * fg_alpha);
                    }

                    frame_f[idx] = val;
                }
            }
        });

        // --- 7. SUBTLE 3D FLOATING COSMIC DUST MOTES ---
        for (const auto& m : motes) {
            float px, py;
            if (m.plane == 2) {
                float p = std::fmod(u + m.phase / TWO_PI, 1.0f);
                px = m.x0 + m.orbit_rx * std::sin(theta + m.phase) + m.drift_x * (p - 0.5f);
                py = m.y0 + (360.0f * S) * (0.5f - p);
                float fade = std::sin(PI * p);
                float rad = m.radius;
                int x0 = std::max(0, int(px - rad * 2.5f));
                int x1 = std::min(W - 1, int(px + rad * 2.5f) + 1);
                int y0 = std::max(0, int(py - rad * 2.5f));
                int y1 = std::min(H - 1, int(py + rad * 2.5f) + 1);
                float inv_r2 = 1.0f / (rad * rad);
                float bright = m.brightness * fade * (1.0f + m.twinkle_amp * std::sin(m.twinkle_harm * theta + m.phase));
                for (int y = y0; y <= y1; ++y) {
                    float dy = y - py;
                    int off = y * W;
                    for (int x = x0; x <= x1; ++x) {
                        float dx = x - px;
                        float d2 = (dx * dx + dy * dy) * inv_r2;
                        if (d2 < 6.0f) {
                            frame_f[off + x] += bright * std::exp(-0.55f * d2);
                        }
                    }
                }
            } else {
                float p = std::fmod(u + m.phase / TWO_PI, 1.0f);
                px = m.x0 + m.orbit_rx * std::sin(theta + m.phase);
                py = m.y0 + (m.plane == 1 ? 190.0f : 95.0f) * S * (0.5f - p);
                float fade = std::sin(PI * p);
                float tw = 1.0f + m.twinkle_amp * std::sin(m.twinkle_harm * theta + m.phase * 1.7f);
                float bright = m.brightness * fade * tw;
                float rad = m.radius;
                int x0 = std::max(0, int(px - rad * 3.0f));
                int x1 = std::min(W - 1, int(px + rad * 3.0f) + 1);
                int y0 = std::max(0, int(py - rad * 3.0f));
                int y1 = std::min(H - 1, int(py + rad * 3.0f) + 1);
                float inv_r2 = 1.0f / (rad * rad);
                for (int y = y0; y <= y1; ++y) {
                    float dy = y - py;
                    int off = y * W;
                    for (int x = x0; x <= x1; ++x) {
                        float dx = x - px;
                        float d2 = (dx * dx + dy * dy) * inv_r2;
                        if (d2 < 8.0f) {
                            float fg = fg_mask.data[off + x];
                            frame_f[off + x] += bright * std::exp(-1.1f * d2) * (1.0f - 0.65f * fg);
                        }
                    }
                }
            }
        }

        // --- 8. FILMIC SOFT SHOULDER + BLUE-NOISE THRESHOLD DITHER ---
        // Blue-noise threshold quantization: floor(v + threshold) keeps pure black at 0,
        // preserves local averages, and pushes quantization error into high frequencies.
        const int ox = (frame_idx * 37) & (BN - 1);
        const int oy = (frame_idx * 19) & (BN - 1);
        if (cfg.bit_depth == 10) {
            parallel_rows(H, n_threads, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    int off = y * W;
                    int by = (y + oy) & (BN - 1);
                    for (int x = 0; x < W; ++x) {
                        float v = soft_shoulder(frame_f[off + x]) * 1023.0f;
                        float bn = blue[static_cast<size_t>(by) * BN + ((x + ox) & (BN - 1))];
                        int q = std::clamp(int(std::floor(v + bn)), 0, 1023);
                        frame_u16[off + x] = static_cast<uint16_t>((q * 65535 + 511) / 1023);
                    }
                }
            });
        } else {
            parallel_rows(H, n_threads, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    int off = y * W;
                    int by = (y + oy) & (BN - 1);
                    for (int x = 0; x < W; ++x) {
                        float v = soft_shoulder(frame_f[off + x]) * 255.0f;
                        float bn = blue[static_cast<size_t>(by) * BN + ((x + ox) & (BN - 1))];
                        int q = std::clamp(int(std::floor(v + bn)), 0, 255);
                        frame_u8[off + x] = static_cast<uint8_t>(q);
                    }
                }
            });
        }
    };

    for (size_t i = 0; i < frames_to_render.size(); ++i) {
        int k = frames_to_render[i];
        render_one_frame(k);
        if (stills_mode) {
            std::string ppath = cfg.stills_dir + "/frame_" + std::to_string(k) + ".pgm";
            std::ofstream out(ppath, std::ios::binary);
            out << "P5\n" << W << " " << H << "\n255\n";
            out.write(reinterpret_cast<const char*>(frame_u8.data()),
                      static_cast<std::streamsize>(frame_u8.size()));
            std::cout << "Saved still: " << ppath << "\n";
        } else {
            size_t written;
            if (cfg.bit_depth == 10) {
                written = fwrite(frame_u16.data(), sizeof(uint16_t), frame_u16.size(), ff);
                if (written != frame_u16.size()) {
                    std::cerr << "ERROR: short write to ffmpeg at frame " << k << "\n";
                    pclose(ff);
                    return 1;
                }
            } else {
                written = fwrite(frame_u8.data(), 1, frame_u8.size(), ff);
                if (written != frame_u8.size()) {
                    std::cerr << "ERROR: short write to ffmpeg at frame " << k << "\n";
                    pclose(ff);
                    return 1;
                }
            }
            if ((i + 1) % 15 == 0 || i + 1 == frames_to_render.size()) {
                std::cout << "  Rendered " << (i + 1) << "/" << frames_to_render.size()
                          << " (" << int(100.0 * (i + 1) / frames_to_render.size()) << "%)"
                          << std::endl;
            }
        }
    }

    if (ff) {
        int rc = pclose(ff);
        if (rc != 0) {
            std::cerr << "ERROR: ffmpeg exited with code " << rc << "\n";
            return 1;
        }
        std::cout << "Successfully wrote " << cfg.out_path << "\n";
    }
    return 0;
}
