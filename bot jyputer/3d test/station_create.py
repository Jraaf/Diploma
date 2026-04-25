"""
Metro Station Scene Generator for Blender
==========================================
Run this script in Blender:
  blender --background --python metro_station.py

It will generate a low-poly underground metro station with:
- Platform (perone)
- Rail track with ties and rails
- Supporting columns
- A low-poly human figure
- Tunnel walls and ceiling
- Basic lighting
"""

import bpy
import bmesh
import math
from mathutils import Vector

# ============================================================
# CLEANUP
# ============================================================
bpy.ops.wm.read_factory_settings(use_empty=True)

# Remove default objects
for obj in bpy.data.objects:
    bpy.data.objects.remove(obj, do_unlink=True)

# ============================================================
# MATERIALS
# ============================================================

def create_material(name, color, roughness=0.8, metallic=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat

mat_concrete   = create_material("Concrete",      (0.45, 0.43, 0.40), roughness=0.95)
mat_tile_floor = create_material("TileFloor",      (0.72, 0.70, 0.65), roughness=0.6)
mat_tile_wall  = create_material("TileWall",       (0.85, 0.83, 0.78), roughness=0.4)
mat_rail       = create_material("Rail",           (0.25, 0.25, 0.27), roughness=0.3, metallic=0.9)
mat_tie        = create_material("Tie",            (0.18, 0.12, 0.08), roughness=0.9)
mat_gravel     = create_material("Gravel",         (0.35, 0.32, 0.28), roughness=1.0)
mat_column     = create_material("Column",         (0.6, 0.58, 0.55), roughness=0.5)
mat_skin       = create_material("Skin",           (0.76, 0.57, 0.45), roughness=0.7)
mat_shirt      = create_material("Shirt",          (0.15, 0.25, 0.55), roughness=0.8)
mat_pants      = create_material("Pants",          (0.12, 0.12, 0.14), roughness=0.8)
mat_shoes      = create_material("Shoes",          (0.08, 0.06, 0.05), roughness=0.9)
mat_hair       = create_material("Hair",           (0.10, 0.07, 0.05), roughness=0.9)
mat_ceiling    = create_material("Ceiling",        (0.55, 0.53, 0.50), roughness=0.9)
mat_yellow_line= create_material("YellowLine",     (0.9, 0.75, 0.1),  roughness=0.5)
mat_bench      = create_material("Bench",          (0.3, 0.15, 0.08), roughness=0.7)
mat_bench_metal= create_material("BenchMetal",     (0.4, 0.4, 0.42),  roughness=0.3, metallic=0.8)
mat_sign       = create_material("Sign",           (0.05, 0.2, 0.5),  roughness=0.3)
mat_sign_text  = create_material("SignText",       (0.95, 0.95, 0.95), roughness=0.5)


def assign_material(obj, mat):
    obj.data.materials.append(mat)


def create_collection(name):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


col_station = create_collection("Station")
col_tracks  = create_collection("Tracks")
col_columns = create_collection("Columns")
col_human   = create_collection("Human")
col_props   = create_collection("Props")

# ============================================================
# STATION DIMENSIONS
# ============================================================
STATION_LENGTH = 40.0   # Z-axis (along the track)
PLATFORM_WIDTH = 5.0    # X-axis
PLATFORM_HEIGHT = 1.1   # Y-axis (height above track bed)
TRACK_WIDTH = 3.0
TUNNEL_HEIGHT = 5.5
TUNNEL_WALL_OFFSET = 1.5  # extra space beyond track

# Platform is on the +X side, track on the -X side
PLATFORM_X_START = 0.0
PLATFORM_X_END = PLATFORM_WIDTH
TRACK_CENTER_X = -TRACK_WIDTH / 2.0

# ============================================================
# PLATFORM
# ============================================================

def make_platform():
    # Main platform body
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        PLATFORM_WIDTH / 2.0,
        PLATFORM_HEIGHT / 2.0,
        STATION_LENGTH / 2.0
    ))
    platform = bpy.context.active_object
    platform.name = "Platform"
    platform.scale = (PLATFORM_WIDTH, PLATFORM_HEIGHT, STATION_LENGTH)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(platform, mat_tile_floor)

    # Platform edge (slightly protruding lip)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        -0.1,
        PLATFORM_HEIGHT - 0.05,
        STATION_LENGTH / 2.0
    ))
    edge = bpy.context.active_object
    edge.name = "PlatformEdge"
    edge.scale = (0.15, 0.1, STATION_LENGTH)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(edge, mat_concrete)

    # Yellow safety line
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        0.15,
        PLATFORM_HEIGHT + 0.005,
        STATION_LENGTH / 2.0
    ))
    line = bpy.context.active_object
    line.name = "YellowLine"
    line.scale = (0.25, 0.01, STATION_LENGTH)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(line, mat_yellow_line)

    for obj in [platform, edge, line]:
        col_station.objects.link(obj)
        if obj.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(obj)

make_platform()

# ============================================================
# TRACK BED & RAILS
# ============================================================

def make_track():
    # Track bed (gravel area below platform level)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        TRACK_CENTER_X,
        -0.15,
        STATION_LENGTH / 2.0
    ))
    bed = bpy.context.active_object
    bed.name = "TrackBed"
    bed.scale = (TRACK_WIDTH + 1.0, 0.3, STATION_LENGTH + 4.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(bed, mat_gravel)
    col_tracks.objects.link(bed)
    if bed.name in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.unlink(bed)

    # Rails (two parallel rails)
    rail_gauge = 1.435  # standard gauge
    rail_profile_h = 0.15
    rail_profile_w = 0.07

    for side in [-1, 1]:
        rx = TRACK_CENTER_X + side * rail_gauge / 2.0
        bpy.ops.mesh.primitive_cube_add(size=1, location=(
            rx, rail_profile_h / 2.0, STATION_LENGTH / 2.0
        ))
        rail = bpy.context.active_object
        rail.name = f"Rail_{'L' if side < 0 else 'R'}"
        rail.scale = (rail_profile_w, rail_profile_h, STATION_LENGTH + 6.0)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(rail, mat_rail)
        col_tracks.objects.link(rail)
        if rail.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(rail)

    # Sleepers / Ties
    tie_spacing = 0.6
    tie_length = 2.2
    tie_width = 0.22
    tie_height = 0.12
    n_ties = int(STATION_LENGTH / tie_spacing) + 8

    for i in range(n_ties):
        z = -2.0 + i * tie_spacing
        bpy.ops.mesh.primitive_cube_add(size=1, location=(
            TRACK_CENTER_X, tie_height / 2.0 - 0.02, z
        ))
        tie = bpy.context.active_object
        tie.name = f"Tie_{i:03d}"
        tie.scale = (tie_length, tie_height, tie_width)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(tie, mat_tie)
        col_tracks.objects.link(tie)
        if tie.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(tie)

make_track()

# ============================================================
# TUNNEL WALLS & CEILING
# ============================================================

def make_tunnel():
    # Back wall (behind platform, +X side)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        PLATFORM_WIDTH + 0.25,
        TUNNEL_HEIGHT / 2.0,
        STATION_LENGTH / 2.0
    ))
    back_wall = bpy.context.active_object
    back_wall.name = "BackWall"
    back_wall.scale = (0.5, TUNNEL_HEIGHT, STATION_LENGTH + 2.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(back_wall, mat_tile_wall)

    # Track-side wall (-X side)
    wall_x = TRACK_CENTER_X - TRACK_WIDTH / 2.0 - TUNNEL_WALL_OFFSET
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        wall_x,
        TUNNEL_HEIGHT / 2.0,
        STATION_LENGTH / 2.0
    ))
    track_wall = bpy.context.active_object
    track_wall.name = "TrackWall"
    track_wall.scale = (0.5, TUNNEL_HEIGHT, STATION_LENGTH + 4.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(track_wall, mat_concrete)

    # Ceiling - slightly arched using a stretched cylinder segment
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=24,
        radius=6.0,
        depth=STATION_LENGTH + 4.0,
        location=(1.0, TUNNEL_HEIGHT + 2.5, STATION_LENGTH / 2.0),
        rotation=(math.radians(90), 0, 0)
    )
    ceiling = bpy.context.active_object
    ceiling.name = "Ceiling"
    # Cut off bottom half by moving vertices or using boolean - simpler: just position it
    assign_material(ceiling, mat_ceiling)

    # End walls
    for z_pos, name in [(- 0.25, "EndWall_A"), (STATION_LENGTH + 0.25, "EndWall_B")]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(
            1.0, TUNNEL_HEIGHT / 2.0, z_pos
        ))
        ew = bpy.context.active_object
        ew.name = name
        ew.scale = (12.0, TUNNEL_HEIGHT + 2.0, 0.5)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(ew, mat_concrete)
        col_station.objects.link(ew)
        if ew.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(ew)

    # Floor under tracks
    bpy.ops.mesh.primitive_cube_add(size=1, location=(
        TRACK_CENTER_X, -0.5, STATION_LENGTH / 2.0
    ))
    track_floor = bpy.context.active_object
    track_floor.name = "TrackFloor"
    track_floor.scale = (TRACK_WIDTH + 3.0, 0.5, STATION_LENGTH + 4.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(track_floor, mat_concrete)

    for obj in [back_wall, track_wall, ceiling, track_floor]:
        col_station.objects.link(obj)
        if obj.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(obj)

make_tunnel()

# ============================================================
# SUPPORTING COLUMNS
# ============================================================

def make_columns():
    col_spacing = 5.0
    n_cols = int(STATION_LENGTH / col_spacing) - 1
    col_radius = 0.25
    col_height = TUNNEL_HEIGHT - PLATFORM_HEIGHT

    for i in range(n_cols):
        z = 4.0 + i * col_spacing
        # Column shaft - octagonal
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=8,
            radius=col_radius,
            depth=col_height,
            location=(PLATFORM_WIDTH * 0.5, PLATFORM_HEIGHT + col_height / 2.0, z)
        )
        col_obj = bpy.context.active_object
        col_obj.name = f"Column_{i:02d}"
        assign_material(col_obj, mat_column)

        # Column base
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=8,
            radius=col_radius * 1.5,
            depth=0.15,
            location=(PLATFORM_WIDTH * 0.5, PLATFORM_HEIGHT + 0.075, z)
        )
        base = bpy.context.active_object
        base.name = f"ColumnBase_{i:02d}"
        assign_material(base, mat_column)

        # Column capital
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=8,
            radius=col_radius * 1.4,
            depth=0.12,
            location=(PLATFORM_WIDTH * 0.5, PLATFORM_HEIGHT + col_height - 0.06, z)
        )
        cap = bpy.context.active_object
        cap.name = f"ColumnCap_{i:02d}"
        assign_material(cap, mat_column)

        for obj in [col_obj, base, cap]:
            col_columns.objects.link(obj)
            if obj.name in bpy.context.scene.collection.objects:
                bpy.context.scene.collection.objects.unlink(obj)

make_columns()

# ============================================================
# LOW-POLY HUMAN
# ============================================================

def make_human(location=(2.5, PLATFORM_HEIGHT, 15.0), rotation_z=0):
    """Create a low-poly human figure standing on the platform."""
    parts = []
    x, y, z = location

    # Torso
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y + 1.05, z))
    torso = bpy.context.active_object
    torso.name = "Human_Torso"
    torso.scale = (0.35, 0.45, 0.22)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(torso, mat_shirt)
    parts.append(torso)

    # Head
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.14,
                                          location=(x, y + 1.48, z))
    head = bpy.context.active_object
    head.name = "Human_Head"
    head.scale = (1.0, 1.15, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(head, mat_skin)
    parts.append(head)

    # Hair (flat cap on top of head)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=4, radius=0.145,
                                          location=(x, y + 1.52, z))
    hair = bpy.context.active_object
    hair.name = "Human_Hair"
    hair.scale = (1.02, 0.6, 1.05)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(hair, mat_hair)
    parts.append(hair)

    # Neck
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.06, depth=0.12,
                                         location=(x, y + 1.33, z))
    neck = bpy.context.active_object
    neck.name = "Human_Neck"
    assign_material(neck, mat_skin)
    parts.append(neck)

    # Upper arms
    for side, name in [(-1, "L"), (1, "R")]:
        bpy.ops.mesh.primitive_cube_add(size=1,
            location=(x + side * 0.28, y + 1.05, z))
        arm_upper = bpy.context.active_object
        arm_upper.name = f"Human_UpperArm_{name}"
        arm_upper.scale = (0.1, 0.32, 0.1)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(arm_upper, mat_shirt)
        parts.append(arm_upper)

        # Forearm
        bpy.ops.mesh.primitive_cube_add(size=1,
            location=(x + side * 0.28, y + 0.72, z))
        arm_lower = bpy.context.active_object
        arm_lower.name = f"Human_ForeArm_{name}"
        arm_lower.scale = (0.08, 0.28, 0.08)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(arm_lower, mat_skin)
        parts.append(arm_lower)

        # Hand
        bpy.ops.mesh.primitive_cube_add(size=1,
            location=(x + side * 0.28, y + 0.56, z))
        hand = bpy.context.active_object
        hand.name = f"Human_Hand_{name}"
        hand.scale = (0.06, 0.08, 0.04)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(hand, mat_skin)
        parts.append(hand)

    # Hips / Belt area
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y + 0.75, z))
    hips = bpy.context.active_object
    hips.name = "Human_Hips"
    hips.scale = (0.32, 0.12, 0.2)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(hips, mat_pants)
    parts.append(hips)

    # Legs
    for side, name in [(-1, "L"), (1, "R")]:
        # Upper leg
        bpy.ops.mesh.primitive_cube_add(size=1,
            location=(x + side * 0.1, y + 0.5, z))
        leg_upper = bpy.context.active_object
        leg_upper.name = f"Human_UpperLeg_{name}"
        leg_upper.scale = (0.12, 0.35, 0.13)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(leg_upper, mat_pants)
        parts.append(leg_upper)

        # Lower leg
        bpy.ops.mesh.primitive_cube_add(size=1,
            location=(x + side * 0.1, y + 0.2, z))
        leg_lower = bpy.context.active_object
        leg_lower.name = f"Human_LowerLeg_{name}"
        leg_lower.scale = (0.1, 0.3, 0.11)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(leg_lower, mat_pants)
        parts.append(leg_lower)

        # Shoe
        bpy.ops.mesh.primitive_cube_add(size=1,
            location=(x + side * 0.1, y + 0.04, z + 0.03))
        shoe = bpy.context.active_object
        shoe.name = f"Human_Shoe_{name}"
        shoe.scale = (0.1, 0.08, 0.16)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(shoe, mat_shoes)
        parts.append(shoe)

    # Parent all to an empty
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=location)
    parent = bpy.context.active_object
    parent.name = "Human"
    parent.rotation_euler.y = rotation_z

    for p in parts:
        p.parent = parent
        col_human.objects.link(p)
        if p.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(p)

    col_human.objects.link(parent)
    if parent.name in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.unlink(parent)

make_human(location=(2.0, PLATFORM_HEIGHT, 18.0), rotation_z=0)

# ============================================================
# BENCHES
# ============================================================

def make_bench(location):
    x, y, z = location
    parts = []

    # Seat
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y + 0.45, z))
    seat = bpy.context.active_object
    seat.name = "Bench_Seat"
    seat.scale = (0.5, 0.04, 1.2)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(seat, mat_bench)
    parts.append(seat)

    # Backrest
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x + 0.22, y + 0.7, z))
    back = bpy.context.active_object
    back.name = "Bench_Back"
    back.scale = (0.04, 0.28, 1.2)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(back, mat_bench)
    parts.append(back)

    # Legs (4)
    for dz in [-0.5, 0.5]:
        for dx in [-0.2, 0.2]:
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=6, radius=0.025, depth=0.45,
                location=(x + dx, y + 0.225, z + dz)
            )
            leg = bpy.context.active_object
            leg.name = "Bench_Leg"
            assign_material(leg, mat_bench_metal)
            parts.append(leg)

    for p in parts:
        col_props.objects.link(p)
        if p.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(p)

make_bench((3.8, PLATFORM_HEIGHT, 10.0))
make_bench((3.8, PLATFORM_HEIGHT, 25.0))

# ============================================================
# STATION SIGN
# ============================================================

def make_sign(location, text="METRO"):
    x, y, z = location

    # Sign board
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z))
    board = bpy.context.active_object
    board.name = "StationSign"
    board.scale = (0.05, 0.5, 2.5)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(board, mat_sign)

    # White border
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x - 0.01, y, z))
    border = bpy.context.active_object
    border.name = "SignBorder"
    border.scale = (0.01, 0.55, 2.6)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(border, mat_sign_text)

    for obj in [board, border]:
        col_props.objects.link(obj)
        if obj.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(obj)

make_sign((PLATFORM_WIDTH + 0.02, PLATFORM_HEIGHT + 2.5, 20.0))

# ============================================================
# LIGHTING
# ============================================================

def make_lighting():
    # Row of area lights along the ceiling
    light_spacing = 5.0
    n_lights = int(STATION_LENGTH / light_spacing)

    for i in range(n_lights):
        z = 2.5 + i * light_spacing
        bpy.ops.object.light_add(
            type='AREA',
            location=(1.5, TUNNEL_HEIGHT - 0.3, z)
        )
        light = bpy.context.active_object
        light.name = f"CeilingLight_{i:02d}"
        light.data.energy = 150
        light.data.size = 1.5
        light.data.size_y = 0.3
        light.data.color = (1.0, 0.95, 0.85)
        light.rotation_euler = (0, 0, 0)

    # A couple of point lights for fill
    bpy.ops.object.light_add(type='POINT', location=(2.5, 3.0, 10.0))
    fill1 = bpy.context.active_object
    fill1.name = "FillLight_1"
    fill1.data.energy = 80
    fill1.data.color = (0.9, 0.95, 1.0)

    bpy.ops.object.light_add(type='POINT', location=(2.5, 3.0, 30.0))
    fill2 = bpy.context.active_object
    fill2.name = "FillLight_2"
    fill2.data.energy = 80
    fill2.data.color = (0.9, 0.95, 1.0)

    # Ambient / world settings
    world = bpy.data.worlds.new("MetroWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.02, 0.02, 0.03, 1.0)
    bg.inputs["Strength"].default_value = 0.3

make_lighting()

# ============================================================
# CAMERA
# ============================================================

bpy.ops.object.camera_add(
    location=(8.0, PLATFORM_HEIGHT + 1.7, 8.0),
    rotation=(math.radians(80), 0, math.radians(120))
)
camera = bpy.context.active_object
camera.name = "Camera"
camera.data.lens = 28
bpy.context.scene.camera = camera

# ============================================================
# RENDER SETTINGS
# ============================================================

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 128
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.film_transparent = False

# ============================================================
# SAVE
# ============================================================

import os
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metro_station.blend")
bpy.ops.wm.save_as_mainfile(filepath=output_path)
print(f"\n✅ Scene saved to: {output_path}")
print(f"   Objects: {len(bpy.data.objects)}")
print(f"   Materials: {len(bpy.data.materials)}")
print("   Open in Blender to view and render!")