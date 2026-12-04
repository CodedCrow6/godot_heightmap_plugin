# Automatic terrain texturing for HTerrain (zylann.hterrain plugin).
#
# Add this node as a child of an HTerrain node. It generates the splatmap so that
# 4 ground textures are distributed naturally across the terrain using:
# - Slope angle sampling (normals computed from the heightmap with central differences,
#   after a light blur to reject noise) -> steep areas become rock, medium slopes the
#   patchy mix, flat areas grass/sand.
# - Height sampling (normalized between the terrain's min and max heights)
#   -> low flat areas become sand, high peaks become rock.
# - Procedural noise (computed in the GPU shader) -> breaks up uniform zones and
#   creates natural patchy transitions between grass and sand.
#
# PERFORMANCE NOTE: this does NOT iterate over the terrain mesh and does NOT raycast.
# The plugin already caches all terrain data CPU-side inside `HTerrainData` images
# (`get_image(CHANNEL_HEIGHT)` etc.), which are uploaded to GPU textures. The whole
# classification runs as a handful of fullscreen GPU passes over the splatmap itself
# (the same mechanism the brush editor uses for painting), so cost is independent of
# mesh resolution and only depends on the splatmap resolution. For a 1025x1025
# splatmap the entire generation takes a few milliseconds of GPU time.
#
# Usage:
#   1. Add a child Node with this script under an HTerrain (terrain auto-detected).
#   2. Assign the 4 texture slots in the inspector:
#        Slot 0 = Grass, Slot 1 = Patchy grass/sand mix, Slot 2 = Sand, Slot 3 = Rock.
#      They get bound into the terrain's HTerrainTextureSet (classic "Textures" mode),
#      so you always know which texture is which, both here and in the terrain inspector.
#   3. Tune slope/height thresholds live in the inspector.
#   4. Call `generate()` from code or @tool scripts (e.g. bind it to a button), or
#      enable `generate_on_ready` to run automatically when entering the tree.

@tool
extends Node
class_name HTerrainAutoTexture

const _AutoSplatShader = preload("res://addons/zylann.hterrain/tools/brush/shaders/auto_splat4.gdshader")
const _NoBlendShader = preload("res://addons/zylann.hterrain/tools/brush/no_blend.gdshader")
const HT_Util = preload("./util/util.gd")

enum Slot { GRASS, PATCHY, SAND, ROCK }

signal generation_started
signal generation_finished

# ---------------------------------------------------------------- Terrain reference

# The terrain to texture. If left null, the parent node is used if it is an HTerrain.
@export var terrain: HTerrain = null

@export_group("Texture slots (which texture is which)")
# Slot 0: Grass. Flat, mid-height areas.
@export var texture_slot_0_grass: Texture2D = null
# Slot 1: Patchy grass/sand mix. Transitional areas / medium slopes / seams.
@export var texture_slot_1_patchy: Texture2D = null
# Slot 2: Sand. Flat, low areas (beaches, riverbeds).
@export var texture_slot_2_sand: Texture2D = null
# Slot 3: Rock. Steep slopes, cliffs, high peaks.
@export var texture_slot_3_rock: Texture2D = null

@export_group("Rules - slope (degrees from horizontal)")
# Above this slope, grass fades out.
@export_range(0.0, 89.0, 0.5) var grass_max_slope_deg := 25.0
# Patchy mix band (medium slopes).
@export_range(0.0, 89.0, 0.5) var patchy_min_slope_deg := 15.0
@export_range(0.0, 89.0, 0.5) var patchy_max_slope_deg := 35.0
# Rock band (steep slopes / cliffs).
@export_range(0.0, 89.0, 0.5) var rock_min_slope_deg := 35.0
@export_range(0.0, 89.0, 0.5) var rock_max_slope_deg := 55.0

@export_group("Rules - normalized height (0 = lowest point, 1 = highest point)")
# Below this normalized height (and flat), sand takes over.
@export_range(0.0, 1.0, 0.01) var sand_max_height := 0.15
# Above this normalized height, grass can appear.
@export_range(0.0, 1.0, 0.01) var grass_min_height := 0.1
# Above this normalized height, rock appears even on flat ground (peaks).
@export_range(0.0, 1.0, 0.01) var rock_min_height := 0.85
# Softness of the height transitions.
@export_range(0.0, 1.0, 0.01) var height_falloff := 0.1

@export_group("Natural variation")
# Amount of procedural noise mixed into the classification.
@export_range(0.0, 1.0, 0.01) var noise_strength := 0.5
# World-space frequency of the noise field.
@export_range(0.001, 1.0, 0.001) var noise_scale := 0.02
# How patchy the grass/sand transition is.
@export_range(0.0, 1.0, 0.01) var patchiness := 0.5
# 0 = smooth blended gradients, 1 = winner-takes-most (crisper zones).
@export_range(0.0, 1.0, 0.01) var sharpness := 0.6
# Noise seed.
@export var seed := 0

@export_group("Behavior")
# How much of the generated result replaces existing splat weights (1 = full replace).
@export_range(0.0, 1.0, 0.01) var blend_opacity := 1.0
# If > 0, pixels that were already strongly painted by hand keep their weights.
@export_range(0.0, 1.0, 0.01) var preserve_painted := 0.0
# Generate once when entering the tree (useful for runtime biome population).
@export var generate_on_ready := false
# Process the splatmap in strips of this many rows per GPU pass (higher = fewer passes).
@export_range(16, 2048, 16) var batch_rows := 256

# ---------------------------------------------------------------- Internal state

var _viewport: SubViewport = null
var _bg_sprite: Sprite2D = null
var _quad: Sprite2D = null
var _material: ShaderMaterial = null
var _running := false
var _pending_batches := 0
var _batch_index := 0
var _batch_rows := 256
var _batch_total_rows := 0


func _ready() -> void:
	if terrain == null:
		var p := get_parent()
		if p is HTerrain:
			terrain = p
	set_process(false)
	if generate_on_ready:
		generate()


# Runs one batch per frame: reads the previous strip back from the GPU and applies it,
# then schedules the next strip.
func _process(_delta: float) -> void:
	if not _running:
		return

	# 1) Consume the render that was scheduled last frame
	if _pending_batches > 0:
		_pending_batches -= 1
		var viewport_image := _viewport.get_texture().get_image()
		_apply_batch(viewport_image)

	# 2) Schedule the next one, or finish
	if _batch_index * _batch_rows >= _batch_total_rows:
		_finish()
	else:
		_start_next_batch()


# ---------------------------------------------------------------- Public API

# Returns true if the setup looks valid (terrain + data + classic 4-texture splat mode).
func can_generate() -> bool:
	if terrain == null or not terrain.has_data():
		push_warning("HTerrainAutoTexture: no terrain/data assigned.")
		return false
	var data := terrain.get_data()
	if data.get_map_count(HTerrainData.CHANNEL_SPLAT) != 1:
		push_warning("HTerrainAutoTexture: only the classic 4-texture splatmap mode is " \
			+ "supported (found %d splatmaps)." % data.get_map_count(HTerrainData.CHANNEL_SPLAT))
		return false
	if data.get_image(HTerrainData.CHANNEL_HEIGHT) == null:
		push_warning("HTerrainAutoTexture: heightmap image is not loaded in RAM.")
		return false
	return true


# Generates the splatmap asynchronously (a few frames). Emits `generation_finished`
# when done. Returns false if the generation could not start.
func generate() -> bool:
	if not can_generate():
		return false
	if _running:
		push_warning("HTerrainAutoTexture: generation already running.")
		return false

	var data: HTerrainData = terrain.get_data()
	var res := data.get_resolution()
	var splat_image: Image = data.get_image(HTerrainData.CHANNEL_SPLAT, 0)
	var splat_texture: Texture2D = data.get_texture(HTerrainData.CHANNEL_SPLAT, 0, true)
	var height_texture: Texture2D = data.get_texture(HTerrainData.CHANNEL_HEIGHT, 0)

	assert(splat_image != null)
	if not (splat_texture is ImageTexture):
		push_warning("HTerrainAutoTexture: splatmap texture is not writable (ImageTexture " \
			+ "required). Load the data fully before generating.")
		return false

	_setup_viewport(res)
	_setup_ground_textures(data)
	_update_shader_params(height_texture, res)

	# Kick off processing in row-strips
	_batch_total_rows = res
	_batch_rows = clampi(batch_rows, 16, res)
	_batch_index = 0
	_pending_batches = 0
	_running = true
	set_process(true)
	generation_started.emit()
	_start_next_batch()
	return true


# Convenience: start generation and await completion.
func generate_and_wait() -> bool:
	if not generate():
		return false
	while _running:
		await get_tree().process_frame
	return true


# Call after changing any rule parameter while a preview run already happened;
# cheap way to refresh without re-binding textures.
func update_parameters() -> void:
	if terrain == null or not terrain.has_data() or _material == null:
		return
	var data := terrain.get_data()
	var height_texture: Texture2D = data.get_texture(HTerrainData.CHANNEL_HEIGHT, 0)
	_update_shader_params(height_texture, data.get_resolution())


# ---------------------------------------------------------------- Internals

func _update_shader_params(height_texture: Texture2D, res: int) -> void:
	# ---- Compute world-space parameters from cached data (cheap, no mesh iteration) ----
	var it := terrain.get_internal_transform()
	var cell_size_xz := Vector2(it.basis.x.x, it.basis.x.z).length()
	if cell_size_xz <= 0.0001:
		cell_size_xz = Vector2(it.basis.z.x, it.basis.z.z).length()
	var cell_size_y := absf(it.basis.y.y)

	# Vertical range comes from the plugin's cached range map (updated whenever heights
	# change) -- O(chunks), no iteration over the mesh or the full heightmap needed.
	var hmin := 0.0
	var hmax := 1.0
	var aabb := terrain.get_data().get_aabb()
	if aabb.end.y - aabb.position.y >= 0.001:
		hmin = aabb.position.y
		hmax = aabb.end.y
	else:
		# Fallback: single bulk fetch of cached heights (CPU array read, still no raycast)
		var heights := terrain.get_data().get_all_heights()
		if heights.size() > 0:
			hmin = heights.min()
			hmax = heights.max()
		if hmax - hmin < 0.001:
			hmax = hmin + 1.0

	_material.set_shader_parameter("u_heightmap", height_texture)
	_material.set_shader_parameter("u_pixel_size", 1.0 / float(res))
	_material.set_shader_parameter("u_cell_size_xz", cell_size_xz)
	_material.set_shader_parameter("u_cell_size_y", cell_size_y)
	_material.set_shader_parameter("u_height_min", hmin)
	_material.set_shader_parameter("u_height_max", hmax)

	_material.set_shader_parameter("u_rock_slope_min_deg", rock_min_slope_deg)
	_material.set_shader_parameter("u_rock_slope_max_deg", rock_max_slope_deg)
	_material.set_shader_parameter("u_grass_slope_max_deg", grass_max_slope_deg)
	_material.set_shader_parameter("u_patchy_slope_min_deg", patchy_min_slope_deg)
	_material.set_shader_parameter("u_patchy_slope_max_deg", patchy_max_slope_deg)

	_material.set_shader_parameter("u_sand_height_max", sand_max_height)
	_material.set_shader_parameter("u_sand_height_falloff", height_falloff)
	_material.set_shader_parameter("u_rock_height_min", rock_min_height)
	_material.set_shader_parameter("u_rock_height_falloff", height_falloff)
	_material.set_shader_parameter("u_grass_height_min", grass_min_height)
	_material.set_shader_parameter("u_grass_height_falloff", height_falloff)

	_material.set_shader_parameter("u_noise_scale", noise_scale)
	_material.set_shader_parameter("u_noise_strength", noise_strength)
	_material.set_shader_parameter("u_patchiness", patchiness)
	_material.set_shader_parameter("u_sharpness", sharpness)
	_material.set_shader_parameter("u_seed", seed)
	_material.set_shader_parameter("u_opacity", blend_opacity)
	_material.set_shader_parameter("u_preserve_painted", preserve_painted)


func _setup_viewport(res: int) -> void:
	if _viewport == null:
		_viewport = SubViewport.new()
		_viewport.transparent_bg = true
		_viewport.render_target_update_mode = SubViewport.UPDATE_NEVER
		_viewport.render_target_clear_mode = SubViewport.CLEAR_MODE_NEVER
		add_child(_viewport)

		var no_blend_material := ShaderMaterial.new()
		no_blend_material.shader = _NoBlendShader

		_bg_sprite = Sprite2D.new()
		_bg_sprite.centered = false
		_bg_sprite.material = no_blend_material
		_viewport.add_child(_bg_sprite)

		_quad = Sprite2D.new()
		_quad.centered = false
		_material = ShaderMaterial.new()
		_material.shader = _AutoSplatShader
		_quad.material = _material
		_viewport.add_child(_quad)

		# Sprite2D needs a texture to draw; the shader ignores TEXTURE anyway
		var white := Image.create(1, 1, false, Image.FORMAT_RGBA8)
		white.fill(Color.WHITE)
		_quad.texture = ImageTexture.create_from_image(white)

	_viewport.size = Vector2i(res, mini(batch_rows, res))


func _setup_ground_textures(_data: HTerrainData) -> void:
	# Bind the 4 ground textures into the terrain's texture set so the user sees them
	# immediately and knows which slot is which.
	var ts := terrain.get_texture_set()
	var slots := [texture_slot_0_grass, texture_slot_1_patchy, texture_slot_2_sand,
		texture_slot_3_rock]
	var any_assigned := false
	for s in slots:
		if s != null:
			any_assigned = true

	if ts == null:
		if any_assigned:
			push_warning("HTerrainAutoTexture: terrain has no texture set; assign a " \
				+ "HTerrainTextureSet (Textures mode) to use this node.")
		return

	match ts.get_mode():
		HTerrainTextureSet.MODE_TEXTURES:
			if any_assigned:
				while ts.get_slots_count() < 4:
					ts.insert_slot(-1)
				for i in 4:
					if slots[i] != null:
						ts.set_texture(i, HTerrainTextureSet.TYPE_ALBEDO_BUMP, slots[i])
			else:
				# Nothing assigned in the inspector: read back what the terrain already
				# has, so the mapping shows up in this node's inspector too.
				for i in mini(4, ts.get_slots_count()):
					var t: Texture2D = ts.get_texture(i, HTerrainTextureSet.TYPE_ALBEDO_BUMP)
					match i:
						Slot.GRASS: texture_slot_0_grass = t
						Slot.PATCHY: texture_slot_1_patchy = t
						Slot.SAND: texture_slot_2_sand = t
						Slot.ROCK: texture_slot_3_rock = t
		_:
			push_warning("HTerrainAutoTexture: texture array mode not supported by this " \
				+ "node; use the 'Textures' mode of HTerrainTextureSet (classic 4-texture " \
				+ "splatmap).")


func _start_next_batch() -> void:
	var data: HTerrainData = terrain.get_data()
	var res := data.get_resolution()
	var y0 := _batch_index * _batch_rows
	var h := mini(_batch_rows, res - y0)
	if h <= 0:
		return

	_viewport.size = Vector2i(res, h)
	_quad.position = Vector2.ZERO
	_quad.scale = Vector2(res, h)

	# Normalized rect of this strip inside the splatmap (shader samples src with it)
	_material.set_shader_parameter("u_src_rect", Color(
		0.0,
		float(y0) / float(res),
		1.0,
		float(h) / float(res)))

	# Background sprite draws the current splatmap content of the strip unmodified,
	# so the shader can read the source (preserve/manual-blend support).
	_bg_sprite.texture = data.get_texture(HTerrainData.CHANNEL_SPLAT, 0)
	_bg_sprite.scale = Vector2(res, res)
	_bg_sprite.position = Vector2(0, -y0)
	_material.set_shader_parameter("u_src_texture", _bg_sprite.texture)

	_viewport.render_target_update_mode = SubViewport.UPDATE_ONCE
	_viewport.render_target_clear_mode = SubViewport.CLEAR_MODE_ONCE
	_pending_batches += 1


func _apply_batch(viewport_image: Image) -> void:
	var data: HTerrainData = terrain.get_data()
	var splat_image: Image = data.get_image(HTerrainData.CHANNEL_SPLAT, 0)
	var splat_texture: ImageTexture = data.get_texture(HTerrainData.CHANNEL_SPLAT, 0, true)

	var y0 := _batch_index * _batch_rows
	var h := mini(_batch_rows, _batch_total_rows - y0)
	_batch_index += 1

	if h <= 0:
		return

	viewport_image.convert(Image.FORMAT_RGBA8)

	# Blit the rendered strip back into the CPU-side cached image (the plugin's own
	# cache), then partial-upload only that strip to the GPU texture.
	splat_image.blit_rect(viewport_image, Rect2i(0, 0, _batch_total_rows, h), Vector2i(0, y0))
	HT_Util.update_texture_partial(splat_texture, splat_image,
		Rect2i(0, y0, _batch_total_rows, h), Vector2i(0, y0))

	# Notify the terrain so chunks referencing the splatmap refresh.
	# Upload is skipped (already done manually above).
	data.notify_region_change(Rect2i(0, y0, _batch_total_rows, h),
		HTerrainData.CHANNEL_SPLAT, 0, false)


func _finish() -> void:
	_running = false
	set_process(false)
	var data: HTerrainData = terrain.get_data()
	print("HTerrainAutoTexture: generation finished (%dx%d splatmap)" \
		% [data.get_resolution(), data.get_resolution()])
	generation_finished.emit()
