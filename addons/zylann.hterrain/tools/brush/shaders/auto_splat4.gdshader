shader_type canvas_item;
render_mode blend_disabled;

// Computes automatic splat weights for the terrain splatmap (classic 4-texture mode),
// based on slope angle sampling and height sampling taken directly from the heightmap
// texture (no raycasting, no mesh iteration). The CPU script only has to provide:
// - u_heightmap: the terrain heightmap texture (RF)
// - u_pixel_size: 1.0 / heightmap_resolution
// - u_cell_size_xz / u_cell_size_y: world size of one heightmap cell (accounts for map_scale)
// - u_height_min / u_height_max: vertical range of the terrain, used to normalize height
// - the rule parameters described below
//
// It also reads the existing splatmap so that already painted regions can be preserved
// (u_preserve_painted > 0 keeps pixels where a channel is already strongly painted).

#include "res://addons/zylann.hterrain/shaders/include/heightmap.gdshaderinc"

uniform sampler2D u_src_texture;
uniform vec4 u_src_rect;
uniform float u_opacity = 1.0;

uniform sampler2D u_heightmap;
uniform float u_pixel_size = 0.0;
uniform float u_cell_size_xz = 1.0;
uniform float u_cell_size_y = 1.0;
uniform float u_height_min = 0.0;
uniform float u_height_max = 1.0;

// Slot 0: Grass (flat, mid-height areas)
// Slot 1: Patchy grass/sand mix (transition zone, medium slopes or edges of sand patches)
// Slot 2: Sand (flat low areas, e.g. beaches)
// Slot 3: Rock (steep slopes, cliffs, and very high peaks)

// Slope thresholds, in degrees from horizontal
uniform float u_rock_slope_min_deg = 35.0;
uniform float u_rock_slope_max_deg = 55.0;
uniform float u_grass_slope_max_deg = 25.0;
uniform float u_patchy_slope_min_deg = 15.0;
uniform float u_patchy_slope_max_deg = 35.0;

// Normalized height thresholds (0..1 between u_height_min and u_height_max)
uniform float u_sand_height_max = 0.15;
uniform float u_sand_height_falloff = 0.1;
uniform float u_rock_height_min = 0.85;
uniform float u_rock_height_falloff = 0.1;
uniform float u_grass_height_min = 0.1;
uniform float u_grass_height_falloff = 0.1;

// Noise parameters (used for patchy grass/sand, and to break up large flat zones)
uniform float u_noise_scale = 0.02;
uniform float u_noise_strength = 0.5;
uniform float u_patchiness = 0.5;
uniform int u_seed = 0;

// Blend sharpness: 0 = smooth gradient blending, 1 = winner takes most
uniform float u_sharpness = 0.6;

// If greater than 0, pixels where the existing splatmap already has a painted channel
// keep their original weights (so manual painting done after generation isn't destroyed).
uniform float u_preserve_painted = 0.0;

vec2 get_src_uv(vec2 screen_uv) {
	return u_src_rect.xy + screen_uv * u_src_rect.zw;
}

// Centered 3x3 Gaussian-ish blur of the heightmap around the given UV.
// Returns average height and samples it once per tap (9 taps total).
float blurred_height(sampler2D hm, vec2 uv) {
	vec2 ps = vec2(u_pixel_size);
	float h = 0.0;
	h += texture(hm, uv + ps * vec2(-1.0, -1.0)).r * 1.0;
	h += texture(hm, uv + ps * vec2( 0.0, -1.0)).r * 2.0;
	h += texture(hm, uv + ps * vec2( 1.0, -1.0)).r * 1.0;
	h += texture(hm, uv + ps * vec2(-1.0,  0.0)).r * 2.0;
	h += texture(hm, uv).r * 4.0;
	h += texture(hm, uv + ps * vec2( 1.0,  0.0)).r * 2.0;
	h += texture(hm, uv + ps * vec2(-1.0,  1.0)).r * 1.0;
	h += texture(hm, uv + ps * vec2( 0.0,  1.0)).r * 2.0;
	h += texture(hm, uv + ps * vec2( 1.0,  1.0)).r * 1.0;
	return h / 16.0;
}

// World-space normal estimated from the (blurred) heightmap using central differences.
vec3 get_normal(sampler2D hm, vec2 uv) {
	float ps = u_pixel_size * 2.0; // central difference spans two cells
	float hnx = blurred_height(hm, uv + vec2(-ps, 0.0));
	float hpx = blurred_height(hm, uv + vec2( ps, 0.0));
	float hny = blurred_height(hm, uv + vec2(0.0, -ps));
	float hpy = blurred_height(hm, uv + vec2(0.0,  ps));
	// Height difference over world distance. Y axis of the terrain may be scaled differently.
	vec3 n = normalize(vec3(
		(hnx - hpx) * u_cell_size_y,
		2.0 * u_cell_size_xz,
		(hny - hpy) * u_cell_size_y));
	return n;
}

// Hash-based value noise, deterministic and cheap (no textures required)
float hash21(vec2 p) {
	p = fract(p * vec2(233.34, 851.73) + float(u_seed) * 0.0173);
	p += dot(p, p + 23.45);
	return fract(p.x * p.y);
}

float vnoise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	float a = hash21(i);
	float b = hash21(i + vec2(1.0, 0.0));
	float c = hash21(i + vec2(0.0, 1.0));
	float d = hash21(i + vec2(1.0, 1.0));
	return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
	float s = 0.0;
	float a = 0.5;
	for (int i = 0; i < 3; ++i) {
		s += a * vnoise(p);
		p *= 2.03;
		a *= 0.5;
	}
	return s;
}

void fragment() {
	vec2 src_uv = get_src_uv(SCREEN_UV);
	vec4 src_splat = texture(u_src_texture, src_uv);

	// ---- Sample terrain data (cached CPU-side images uploaded as GPU textures:
	// no raycast against the mesh, no per-vertex iteration needed) ----
	float h = sample_heightmap(u_heightmap, src_uv);
	vec3 n = get_normal(u_heightmap, src_uv);

	// Slope: angle between terrain normal and up, in degrees
	float slope_deg = degrees(acos(clamp(n.y, -1.0, 1.0)));

	// Normalized height 0..1
	float hn = clamp((h - u_height_min) / max(u_height_max - u_height_min, 0.0001), 0.0, 1.0);

	// ---- Noise field (cell coordinates converted to world XZ) ----
	vec2 cell_coords = src_uv / vec2(u_pixel_size);
	vec2 world_xz = cell_coords * vec2(u_cell_size_xz);
	float nz = fbm(world_xz * u_noise_scale);

	// ---- Per-slot suitability scores ----

	// Rock: steep slopes, plus very high altitudes
	float rock_slope_w = smoothstep(u_rock_slope_min_deg, u_rock_slope_max_deg, slope_deg);
	float rock_height_w = smoothstep(u_rock_height_min - u_rock_height_falloff,
			u_rock_height_min + u_rock_height_falloff, hn);
	float rock = max(rock_slope_w, rock_height_w);

	// Sand: flat and low (beaches, riverbeds), with noisy patches at the edges
	float sand_flat_w = 1.0 - smoothstep(0.0, u_grass_slope_max_deg, slope_deg);
	float sand_height_w = 1.0 - smoothstep(u_sand_height_max - u_sand_height_falloff,
			u_sand_height_max + u_sand_height_falloff, hn);
	float sand_noyse = smoothstep(0.35, 0.65, nz);
	float sand = sand_flat_w * sand_height_w * mix(1.0, sand_noyse, u_noise_strength);

	// Grass: flat to moderate slopes, above sand level
	float grass_slope_w = 1.0 - smoothstep(u_grass_slope_max_deg * 0.6,
			u_grass_slope_max_deg * 1.6, slope_deg);
	float grass_height_w = smoothstep(u_grass_height_min - u_grass_height_falloff,
			u_grass_height_min + u_grass_height_falloff, hn);
	float grass = grass_slope_w * grass_height_w;

	// Patchy grass/sand mix: transition band by slope, or noisy boundary between grass and sand
	float patchy_slope_w = smoothstep(u_patchy_slope_min_deg, u_patchy_slope_min_deg + 10.0, slope_deg)
			* (1.0 - smoothstep(u_patchy_slope_max_deg - 10.0, u_patchy_slope_max_deg, slope_deg));
	float boundary_w = 1.0 - abs(nz * 2.0 - 1.0); // peaks near nz == 0.5 => patchy seams
	float patchy_alt = grass * sand * 4.0 * mix(1.0, boundary_w, u_patchiness);
	float patchy = clamp(patchy_slope_w + patchy_alt, 0.0, 1.0);
	// Where rock clearly wins, reduce patchy
	patchy *= 1.0 - rock_slope_w;

	vec4 w = vec4(grass, patchy, sand, rock);

	// Apply noise-driven variation to break up uniform zones (keeps relative order mostly)
	w += u_noise_strength * 0.15 * vec4(
		fbm(world_xz * u_noise_scale * 1.7 + 13.0),
		fbm(world_xz * u_noise_scale * 1.7 + 41.0),
		fbm(world_xz * u_noise_scale * 1.7 + 77.0),
		fbm(world_xz * u_noise_scale * 1.7 + 111.0)) * (1.0 - max(max(w.r, w.g), max(w.b, w.a)));

	// Sharpen: interpolate between linear weights and softmax-ish winner-take-most
	float sum = max(w.r + w.g + w.b + w.a, 0.0001);
	vec4 soft = w / sum;
	vec4 hard = vec4(0.0);
	float m = max(max(w.r, w.g), max(w.b, w.a));
	hard = pow(max(w - m + 1.0, 0.0001), vec4(2.0));
	hard /= max(hard.r + hard.g + hard.b + hard.a, 0.0001);
	vec4 result = mix(soft, hard, clamp(u_sharpness, 0.0, 1.0));

	// Preserve previously painted pixels if requested
	if (u_preserve_painted > 0.0) {
		float painted = step(0.5, max(max(src_splat.r, src_splat.g), max(src_splat.b, src_splat.a)));
		result = mix(result, src_splat, painted * u_preserve_painted);
	}

	// Brush opacity allows partial application (e.g. re-running with lower opacity to blend)
	result = mix(src_splat, result, u_opacity);
	result = result / max(result.r + result.g + result.b + result.a, 0.0001);

	COLOR = result;
}
