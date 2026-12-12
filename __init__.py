"""
AI World Generator  (Blender 3.6+ / 4.x)
========================================
Текст -> нейронка -> JSON -> скрипты -> сцена.

Нейронка НЕ моделит: она выбирает только параметры (биом, деревня/город, река, время суток...).
Всё остальное считает код по правилам: рельеф, река, дома, дороги, деревья, свет, частицы.

Установка: Edit > Preferences > Add-ons > Install... > выбрать этот файл > включить.
Панель: 3D Viewport > N (сайдбар) > вкладка "AI World".

Библиотека ассетов (необязательно, без неё ставятся кубы-заглушки):
  library.blend, в нём КОЛЛЕКЦИИ с такими префиксами имени
    house_rich_01  house_mid_01  house_poor_01      дома по районам
    tree_01 ...    lod_tree_01   rock_01  lod_rock_01
    prop_barrel_01 prop_crate_01 ...                мелочь у домов
    center_well_01                                  центр деревни
    wall_seg_01 (длина по X)  wall_tower_01  wall_gate_01   стены города
    castle_01                                       крепость
    bridge_01 (длина по Y)                          мост
    grass_01                                        (опц.) пучок травы
  Правила: origin в центре пола, дверь смотрит в -Y, 1 unit = 1 м, стены уходят на ~1 м ниже пола.
  Custom properties коллекции (необязательно): footprint=(x,y), door=(x,y).
  Внутри дома можно поставить Empty "slot_barrel", "slot_wood"... там появится prop_barrel_ / prop_wood_.
  Биом-ассеты: tree_snow_01, tree_desert_01 ... берутся только в своём биоме.
"""

bl_info = {
    "name": "AI World Generator",
    "author": "student",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > AI World",
    "description": "Generate villages / cities / nature from a text prompt (AI -> JSON -> scripts)",
    "category": "Add Mesh",
}

import bpy
import os
import re
import json
import math
import time
import heapq
import random
import traceback
import urllib.request
import urllib.error
import numpy as np
from mathutils import Vector, noise
from bpy_extras.object_utils import world_to_camera_view

OUT_NAME = "AI_World"
SRC_NAME = "AIW_FX_SRC"
TXT_NAME = "AIW_world.json"
ASSET_PREFIXES = ("house_", "tree_", "props_", "wall_", "castle_",
                  "center_", "bridge_", "grass_")

# ----------------------------------------------------------------------------
# Биомы, время суток, частицы
# ----------------------------------------------------------------------------
BIOMES = {
    "forest": dict(amp=7, freq=0.012, trees=0.85, rocks=0.25, far_amp=40,
                   ground=((0.07, 0.20, 0.04), (0.16, 0.32, 0.07)),
                   road=((0.28, 0.20, 0.11), (0.38, 0.29, 0.17)), far=(0.06, 0.16, 0.06)),
    "plains": dict(amp=3, freq=0.008, trees=0.12, rocks=0.10, far_amp=18,
                   ground=((0.15, 0.32, 0.06), (0.28, 0.42, 0.10)),
                   road=((0.32, 0.24, 0.13), (0.42, 0.32, 0.20)), far=(0.10, 0.22, 0.08)),
    "desert": dict(amp=6, freq=0.010, trees=0.03, rocks=0.35, far_amp=30,
                   ground=((0.55, 0.40, 0.20), (0.65, 0.50, 0.28)),
                   road=((0.40, 0.30, 0.16), (0.48, 0.37, 0.22)), far=(0.45, 0.32, 0.16)),
    "snow": dict(amp=6, freq=0.011, trees=0.5, rocks=0.25, far_amp=40,
                 ground=((0.75, 0.80, 0.85), (0.90, 0.93, 0.96)),
                 road=((0.30, 0.27, 0.24), (0.42, 0.38, 0.34)), far=(0.60, 0.65, 0.72)),
    "hills": dict(amp=16, freq=0.0065, trees=0.35, rocks=0.45, far_amp=90,
                      ground=((0.10, 0.20, 0.06), (0.30, 0.30, 0.20)),
                      road=((0.30, 0.24, 0.16), (0.40, 0.33, 0.24)), far=(0.28, 0.30, 0.30)),
    "mountains": dict(amp=65, freq=0.016, trees=0.45, rocks=0.75, far_amp=160,
                      ground=((0.12, 0.22, 0.07), (0.26, 0.25, 0.22)),
                      road=((0.32, 0.27, 0.21), (0.42, 0.36, 0.29)), far=(0.22, 0.24, 0.26)),
    "steppe": dict(amp=4.5, freq=0.007, trees=0.02, rocks=0.22, far_amp=26,
                   ground=((0.34, 0.33, 0.12), (0.48, 0.43, 0.18)),
                   road=((0.36, 0.28, 0.16), (0.46, 0.37, 0.23)), far=(0.30, 0.29, 0.14)),
}

TOD = {
    "dawn":   dict(elev=9,  azim=75,  color=(1.0, 0.65, 0.45), energy=2.5, sky=0.7),
    "day":    dict(elev=48, azim=135, color=(1.0, 0.96, 0.90), energy=4.0, sky=1.0),
    "sunset": dict(elev=6,  azim=255, color=(1.0, 0.48, 0.22), energy=3.0, sky=0.8),
    "night":  dict(elev=38, azim=40,  color=(0.45, 0.55, 1.0), energy=0.25, sky=0.03),
    "hell":   dict(elev=14, azim=210, color=(1.0, 0.12, 0.04), energy=3.8, sky=1.1),
}

# kind: count(одновременно живых), z(высота эмиттера над землёй), vel, brown, grav, life, size, color, strength
FX = {
    "fireflies": dict(n=120, z=1.8, vel=(0, 0, 0), rnd=0.4, brown=1.5, grav=0.0, life=300,
                      size=0.07, color=(1.0, 0.9, 0.3), strength=30.0, shape="octa", span=0.8),
    "dust":      dict(n=500, z=3.0, vel=(0.3, 0, 0), rnd=0.3, brown=0.6, grav=0.0, life=300,
                      size=0.035, color=(1.0, 0.95, 0.85), strength=1.5, shape="octa", span=1.0),
    "leaves":    dict(n=250, z=14.0, vel=(2.0, 0.5, -1.0), rnd=0.5, brown=1.0, grav=0.08, life=300,
                      size=0.14, color=(0.55, 0.32, 0.08), strength=0.0, shape="quad", span=1.0),
    "rain":      dict(n=5000, z=28.0, vel=(2.0, 0, -28.0), rnd=0.05, brown=0.0, grav=1.0, life=40,
                      size=1.0, color=(0.7, 0.8, 1.0), strength=1.0, shape="streak", span=1.0),
    "snow":      dict(n=5000, z=24.0, vel=(0.6, 0, -1.5), rnd=0.2, brown=0.7, grav=0.05, life=130,
                      size=0.05, color=(1.0, 1.0, 1.0), strength=2.0, shape="octa", span=1.0),
}

# ----------------------------------------------------------------------------
# Утилиты
# ----------------------------------------------------------------------------
def clampf(v, lo, hi):
    return max(lo, min(hi, v))


def smooth01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def rotv(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, x * s + y * c


def yaw_facing(dx, dy):
    """Угол вокруг Z, при котором локальный -Y (дверь) смотрит в направлении (dx, dy)."""
    return math.atan2(dx, -dy)


# ----------------------------------------------------------------------------
# Примитивы для заглушек и частиц (чистый python: вершины + грани)
# ----------------------------------------------------------------------------
def box(cx, cy, z0, sx, sy, sz):
    x0, x1, y0, y1, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, z0 + sz
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return v, f


def gable(cx, cy, z0, sx, sy, h):
    """Двускатная крыша, конёк вдоль Y."""
    a, b = sx / 2, sy / 2
    v = [(cx - a, cy - b, z0), (cx + a, cy - b, z0), (cx + a, cy + b, z0), (cx - a, cy + b, z0),
         (cx, cy - b, z0 + h), (cx, cy + b, z0 + h)]
    f = [(0, 3, 2, 1), (0, 4, 5, 3), (1, 2, 5, 4), (0, 1, 4), (3, 5, 2)]
    return v, f


def cone(cx, cy, z0, r, h, n=8):
    v = [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), z0)
         for i in range(n)] + [(cx, cy, z0 + h)]
    f = [(i, (i + 1) % n, n) for i in range(n)] + [tuple(reversed(range(n)))]
    return v, f


def cylinder(cx, cy, z0, r, h, n=10):
    v = []
    for z in (z0, z0 + h):
        v += [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), z)
              for i in range(n)]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    f += [tuple(range(n, 2 * n)), tuple(reversed(range(n)))]
    return v, f


def octa(cx, cy, cz, rx, ry, rz):
    v = [(cx + rx, cy, cz), (cx, cy + ry, cz), (cx - rx, cy, cz), (cx, cy - ry, cz),
         (cx, cy, cz + rz), (cx, cy, cz - rz)]
    f = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)]
    return v, f


def merge(*parts):
    V, F = [], []
    for v, f in parts:
        o = len(V)
        V += v
        F += [tuple(i + o for i in face) for face in f]
    return V, F


# ----------------------------------------------------------------------------
# Библиотека: загрузка, заглушки, выбор
# ----------------------------------------------------------------------------
PH_COLORS = {
    "wall_rich": (0.72, 0.70, 0.64), "roof_rich": (0.45, 0.12, 0.08),
    "wall_mid": (0.50, 0.34, 0.20), "roof_mid": (0.20, 0.10, 0.07),
    "wall_poor": (0.33, 0.26, 0.18), "roof_poor": (0.55, 0.45, 0.20),
    "door": (0.12, 0.07, 0.04), "window": (0.10, 0.18, 0.28), "stone": (0.42, 0.42, 0.42),
    "trunk": (0.25, 0.15, 0.08), "leaf": (0.08, 0.30, 0.08), "leaf2": (0.18, 0.40, 0.10),
    "rock": (0.38, 0.37, 0.35), "wood": (0.40, 0.26, 0.12), "wall_stone": (0.55, 0.54, 0.50),
}


def ph_mat(key):
    name = "PH_" + key
    m = bpy.data.materials.get(name)
    if m:
        return m
    col = PH_COLORS.get(key, (0.5, 0.5, 0.5))
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*col, 1)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    if bs:
        bs.inputs["Base Color"].default_value = (*col, 1)
        bs.inputs["Roughness"].default_value = 0.85
    return m


def make_asset(name, parts, fp, door=None):
    coll = bpy.data.collections.new(name)
    for k, (vf, mat) in enumerate(parts):
        me = bpy.data.meshes.new(f"PH_{name}_{k}")
        me.from_pydata(vf[0], [], vf[1])
        me.update()
        me.materials.append(ph_mat(mat))
        ob = bpy.data.objects.new(f"PH_{name}_{k}", me)
        coll.objects.link(ob)
    coll["footprint"] = [float(fp[0]), float(fp[1])]
    if door:
        coll["door"] = [float(door[0]), float(door[1])]
    coll["placeholder"] = True
    return coll


def _house(name, sx, sy, h, wall, roof):
    rh = sx * 0.45
    parts = [
        (box(0, 0, -1.0, sx, sy, h + 1.0), wall),
        (gable(0, 0, h, sx + 1.0, sy + 1.0, rh), roof),
        (box(0, -sy / 2 - 0.03, 0, 1.1, 0.12, 2.1), "door"),
        (box(-sx / 3, -sy / 2 - 0.03, 1.3, 0.9, 0.1, 1.0), "window"),
        (box(sx / 3, -sy / 2 - 0.03, 1.3, 0.9, 0.1, 1.0), "window"),
        (box(sx * 0.25, sy * 0.15, h, 0.7, 0.7, rh * 0.9), "stone"),
    ]
    make_asset(name, parts, (sx, sy), (0, -sy / 2 - 0.8))


def ph_rich():
    _house("house_rich_01", 8, 10, 6, "wall_rich", "roof_rich")
    _house("house_rich_02", 9, 8, 6.5, "wall_rich", "roof_rich")


def ph_mid():
    _house("house_mid_01", 6, 8, 4.5, "wall_mid", "roof_mid")
    _house("house_mid_02", 7, 6, 4.0, "wall_mid", "roof_mid")


def ph_poor():
    _house("house_poor_01", 4, 5, 3.0, "wall_poor", "roof_poor")
    _house("house_poor_02", 5, 4, 2.8, "wall_poor", "roof_poor")


def ph_trees():
    make_asset("tree_01", [(cylinder(0, 0, 0, 0.25, 2.0, 6), "trunk"),
                           (cone(0, 0, 1.5, 1.8, 4.0, 8), "leaf"),
                           (cone(0, 0, 3.4, 1.3, 3.0, 8), "leaf")], (2, 2))
    make_asset("tree_02", [(cylinder(0, 0, 0, 0.3, 2.6, 6), "trunk"),
                           (octa(0, 0, 3.8, 2.0, 2.0, 1.8), "leaf2")], (2.5, 2.5))

def ph_props():
    make_asset("prop_barrel_01", [(cylinder(0, 0, 0, 0.4, 1.0, 8), "wood")], (0.8, 0.8))
    make_asset("prop_crate_01", [(box(0, 0, 0, 0.9, 0.9, 0.9), "wood")], (0.9, 0.9))
    wood_mesh = merge(
        box(0, 0, 0, 1.6, 0.4, 0.4),
        box(0, 0.4, 0, 1.6, 0.4, 0.4),
        box(0, 0.2, 0.4, 1.6, 0.4, 0.4),
    )
    make_asset("prop_wood_01", [(wood_mesh, "wood")], (1.6, 0.8))


def ph_center():
    make_asset("center_well_01", [(cylinder(0, 0, -0.5, 1.2, 1.5, 12), "stone"),
                                  (box(-1.1, 0, 1.0, 0.15, 0.15, 1.6), "wood"),
                                  (box(1.1, 0, 1.0, 0.15, 0.15, 1.6), "wood"),
                                  (gable(0, 0, 2.6, 3.0, 2.4, 1.0), "roof_mid")], (3, 3))
    make_asset("center_market_01", [(box(0, 0, 0, 3.0, 1.5, 1.0), "wood"),
                                    (box(0, 0, 2.2, 3.6, 2.4, 0.15), "roof_rich")], (3.6, 2.4))


def ph_wall_seg():
    make_asset("wall_seg_01", [(box(0, 0, -1.0, 4.0, 1.2, 5.0), "wall_stone")], (4.0, 1.2))


def ph_wall_tower():
    make_asset("wall_tower_01", [(cylinder(0, 0, -1.0, 1.8, 8.0, 10), "wall_stone"),
                                 (cone(0, 0, 7.0, 2.3, 3.0, 10), "roof_rich")], (3.6, 3.6))


def ph_wall_gate():
    make_asset("wall_gate_01", [(box(-2.5, 0, -1.0, 1.8, 1.8, 7.0), "wall_stone"),
                                (box(2.5, 0, -1.0, 1.8, 1.8, 7.0), "wall_stone"),
                                (box(0, 0, 3.8, 6.0, 1.6, 2.2), "wall_stone")], (6.0, 1.8))


def ph_castle():
    parts = [(box(0, 0, -1.0, 14, 14, 3.0), "wall_stone"), (box(0, 0, 2.0, 7, 7, 8.0), "wall_stone"),
             (gable(0, 0, 10.0, 8, 8, 3.5), "roof_rich"),
             (box(0, -7.03, 0, 2.2, 0.15, 3.0), "door")]
    for sx in (-7, 7):
        for sy in (-7, 7):
            parts.append((cylinder(sx, sy, -1.0, 2.2, 9.0, 10), "wall_stone"))
            parts.append((cone(sx, sy, 8.0, 2.7, 3.2, 10), "roof_rich"))
    make_asset("castle_01", parts, (16, 16), (0, -8.5))


def ph_bridge():
    make_asset("bridge_01", [(box(0, 0, 0.0, 3.0, 8.0, 0.3), "wood"),
                             (box(-1.4, 0, 0.3, 0.15, 8.0, 0.8), "wood"),
                             (box(1.4, 0, 0.3, 0.15, 8.0, 0.8), "wood")], (3.0, 8.0))


PH_ENTRIES = [
    ("house_rich_", ph_rich), ("house_mid_", ph_mid), ("house_poor_", ph_poor),
    ("tree_", ph_trees), ("props_", ph_props),
    ("center_", ph_center), ("wall_seg_", ph_wall_seg), ("wall_tower_", ph_wall_tower),
    ("wall_gate_", ph_wall_gate), ("castle_", ph_castle), ("bridge_", ph_bridge),
]


def names_with(prefix):
    return sorted(c.name for c in bpy.data.collections if c.name.startswith(prefix))


def ensure_assets():
    for prefix, fn in PH_ENTRIES:
        if prefix == "props_":
            if not any(o.name.startswith("props_") for o in bpy.data.objects):
                fn()
        elif not names_with(prefix):
            fn()



def remove_collection_deep(c):
    for o in list(c.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(c)


def load_library(path):
    """Подгружает коллекции (и объекты props_*) из library.blend."""
    for c in list(bpy.data.collections):
        if c.get("placeholder") or c.get("aiw_loaded"):
            remove_collection_deep(c)
    for o in list(bpy.data.objects):
        if o.get("placeholder") or o.get("aiw_loaded"):
            bpy.data.objects.remove(o, do_unlink=True)

    if path and os.path.isfile(path):
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.collections = [
                n for n in src.collections
                if not n.startswith("props_") and n not in bpy.data.collections
            ]
            dst.objects = [
                n for n in src.objects
                if n.startswith("props_") and n not in bpy.data.objects
            ]
        for c in dst.collections:
            if c is not None:
                c["aiw_loaded"] = True

        prop_objs = [o for o in dst.objects if o is not None]
        if prop_objs:
            src_coll = bpy.data.collections.get("AIW_Prop_Source")
            if not src_coll:
                src_coll = bpy.data.collections.new("AIW_Prop_Source")
                src_coll["aiw_loaded"] = True
            for o in prop_objs:
                o["aiw_loaded"] = True
                src_coll.objects.link(o)

    ensure_assets()
    src_coll = bpy.data.collections.get("AIW_Prop_Source")
    if src_coll:
        exclude_collection(src_coll)



def _lc_walk(lc):
    yield lc
    for ch in lc.children:
        yield from _lc_walk(ch)


def hide_source_collections():
    """Если образцы лежат в сцене, убираем их из View Layer, чтобы не торчали в центре."""
    for lc in _lc_walk(bpy.context.view_layer.layer_collection):
        n = lc.collection.name
        if n.startswith(ASSET_PREFIXES) and not n.startswith(("AI_World", "AIW_")):
            lc.exclude = True


def exclude_collection(coll):
    for lc in _lc_walk(bpy.context.view_layer.layer_collection):
        if lc.collection == coll:
            lc.exclude = True


def pick(prefix, biome=None):
    names = names_with(prefix)
    if not names:
        return None
    if biome:
        own = [n for n in names if f"_{biome}_" in n]
        if own:
            return random.choice(own)
    other = ["_%s_" % b for b in BIOMES if b != biome]
    plain = [n for n in names if not any(t in n for t in other)]
    return random.choice(plain or names)

def pick_obj(prefix, biome=None):
    names = sorted(o.name for o in bpy.data.objects if o.name.startswith(prefix))
    if not names:
        return None
    if biome:
        own = [n for n in names if f"_{biome}_" in n]
        if own:
            return random.choice(own)
    other = ["_%s_" % b for b in BIOMES if b != biome]
    plain = [n for n in names if not any(t in n for t in other)]
    return random.choice(plain or names)


def footprint(name):
    c = bpy.data.collections[name]
    fp = c.get("footprint")
    if fp is not None:
        return float(fp[0]), float(fp[1])
    xs, ys = [], []
    for o in c.all_objects:
        if o.type == 'MESH':
            for corner in o.bound_box:
                v = o.matrix_world @ Vector(corner)
                xs.append(v.x)
                ys.append(v.y)
    if not xs:
        return 4.0, 4.0
    return max(xs) - min(xs), max(ys) - min(ys)


def door_local(name, fp):
    d = bpy.data.collections[name].get("door")
    if d is not None:
        return float(d[0]), float(d[1])
    return 0.0, -fp[1] / 2 - 0.5


# ----------------------------------------------------------------------------
# Карта мира (numpy): высота + маски. Все правила считаются по ней.
# ----------------------------------------------------------------------------
class World:
    def __init__(self, size):
        self.size = float(size)
        self.res = int(min(513, max(129, round(size * 1.5) + 1)))
        self.cell = self.size / (self.res - 1)
        xs = np.linspace(-self.size / 2, self.size / 2, self.res)
        self.X, self.Y = np.meshgrid(xs, xs)          # X[j,i]=xs[i], Y[j,i]=xs[j]
        z = np.zeros((self.res, self.res), np.float32)
        self.h = z.copy()
        self.road = z.copy()
        self.water = z.copy()
        self.solid = np.zeros((self.res, self.res), bool)   # здания (дорога обходит, дома не пересекаются)
        self.hard = np.zeros((self.res, self.res), bool)    # стены/замок/центр (не дома)
        self.block = np.zeros((self.res, self.res), bool)   # сюда нельзя деревья и камни
        self.props = np.zeros((self.res, self.res), bool)   # занято мелочью

    def ij(self, x, y):
        i = int(round((x / self.size + .5) * (self.res - 1)))
        j = int(round((y / self.size + .5) * (self.res - 1)))
        return min(max(j, 0), self.res - 1), min(max(i, 0), self.res - 1)

    def hat(self, x, y):
        fx = clampf((x / self.size + .5) * (self.res - 1), 0, self.res - 1.0001)
        fy = clampf((y / self.size + .5) * (self.res - 1), 0, self.res - 1.0001)
        i, j = int(fx), int(fy)
        tx, ty = fx - i, fy - j
        h = self.h
        return float((h[j, i] * (1 - tx) + h[j, i + 1] * tx) * (1 - ty) +
                     (h[j + 1, i] * (1 - tx) + h[j + 1, i + 1] * tx) * ty)

    def brush(self, x, y, r, hard=0.5):
        j, i = self.ij(x, y)
        n = int(r / self.cell) + 2
        js = slice(max(j - n, 0), min(j + n + 1, self.res))
        is_ = slice(max(i - n, 0), min(i + n + 1, self.res))
        d = np.hypot(self.X[js, is_] - x, self.Y[js, is_] - y)
        t = np.clip((r - d) / max(r * (1 - hard), 1e-6), 0, 1)
        return js, is_, t, d

    def paint(self, arr, x, y, r, v=1.0, hard=0.5):
        js, is_, t, _ = self.brush(x, y, r, hard)
        arr[js, is_] = np.maximum(arr[js, is_], t * v)

    def mark(self, arr, x, y, r):
        js, is_, _, d = self.brush(x, y, r)
        arr[js, is_] |= d <= r

    def any_in(self, arr, x, y, r, thr=0.5):
        js, is_, _, d = self.brush(x, y, r)
        sub = arr[js, is_]
        sub = sub if sub.dtype == bool else sub > thr
        return bool(np.any(sub & (d <= r)))

    def flatten(self, x, y, r, z, hard=0.5):
        js, is_, t, _ = self.brush(x, y, r, hard)
        self.h[js, is_] += (z - self.h[js, is_]) * t

    def slope(self):
        gy, gx = np.gradient(self.h, self.cell)
        return np.hypot(gx, gy)


NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
      (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]


def dijkstra_to_road(cost, road, start):
    """Кратчайший путь от start до ближайшей клетки дороги. cost/road: list-of-lists."""
    res = len(cost)
    dist = {start: 0.0}
    prev = {}
    pq = [(0.0, start)]
    goal = None
    while pq:
        c, cur = heapq.heappop(pq)
        if c > dist.get(cur, 1e18):
            continue
        if cur != start and road[cur[0]][cur[1]] > 0.4:
            goal = cur
            break
        for dj, di, m in NB:
            nj, ni = cur[0] + dj, cur[1] + di
            if nj < 0 or ni < 0 or nj >= res or ni >= res:
                continue
            cc = cost[nj][ni]
            if cc == float("inf"):
                continue
            nc = c + cc * m
            nb = (nj, ni)
            if nc < dist.get(nb, 1e18):
                dist[nb] = nc
                prev[nb] = cur
                heapq.heappush(pq, (nc, nb))
    if goal is None:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


def poisson_points(r, tries, half, accept):
    """Случайные точки не ближе r друг к другу. accept(x,y) -> bool (правила места и плотности)."""
    cs = r / math.sqrt(2)
    grid, out = {}, []
    for _ in range(tries):
        x, y = random.uniform(-half, half), random.uniform(-half, half)
        if not accept(x, y):
            continue
        gx, gy = int(x // cs), int(y // cs)
        ok = True
        for a in range(-2, 3):
            for b in range(-2, 3):
                q = grid.get((gx + a, gy + b))
                if q and math.hypot(q[0] - x, q[1] - y) < r:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            grid[(gx, gy)] = (x, y)
            out.append((x, y))
    return out


def smooth_path(pts, passes=3):
    pts = [tuple(p) for p in pts]
    for _ in range(passes):
        if len(pts) < 3:
            break
        pts = [pts[0]] + [((pts[k - 1][0] + pts[k][0] + pts[k + 1][0]) / 3,
                           (pts[k - 1][1] + pts[k][1] + pts[k + 1][1]) / 3)
                          for k in range(1, len(pts) - 1)] + [pts[-1]]
    return pts


def moving_avg(a, w):
    a = np.asarray(a, float)
    if len(a) < 3:
        return a
    w = max(1, min(w, len(a) // 2 * 2 - 1))
    pad = w // 2
    p = np.pad(a, pad, mode="edge")
    return np.convolve(p, np.ones(w) / w, mode="valid")


# ----------------------------------------------------------------------------
# JSON: схема, валидация, оффлайн-разбор, запрос к нейронке
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = """You turn a short scene description into a JSON config for a procedural world generator (Blender add-on).
You do NOT model anything and you never output coordinates; you only choose parameters.
Reply with ONE JSON object and nothing else (no markdown, no comments). Schema:
{
 "seed": integer,
 "biome": "forest" | "plains" | "steppe" | "hills" | "desert" | "snow" | "mountains",
 "time_of_day": "dawn" | "day" | "sunset" | "night" | "hell",
 "weather": "clear" | "rain" | "snow",
 "settlement": {
   "type": "none" | "village" | "city",
   "houses": integer 0..60 (village 6-14, city 24-45),
   "fortress": "none" | "castle"   (only for city),
   "walls": true | false           (only for city),
   "wealth_bias": number -0.5..0.5 (negative = poorer town, positive = richer)
 },
 "nature": {"tree_density": 0..1, "has_river": true|false, "river_width": 2..8}
 "particles": array of any of "fireflies","dust","leaves","rain","snow"
}
Pick values that match the description and are plausible (no snow biome in a desert, fireflies at dusk/night, rain particles only if it rains).
Fill every field. Use a random integer for seed."""

TOD_KEYS = tuple(TOD)


def _num(v, lo, hi, d):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return d
    return max(lo, min(hi, v))


def _choice(v, opts, d):
    v = str(v).lower().strip()
    return v if v in opts else d


def validate(d):
    if not isinstance(d, dict):
        d = {}
    st = d.get("settlement") if isinstance(d.get("settlement"), dict) else {}
    na = d.get("nature") if isinstance(d.get("nature"), dict) else {}
    biome = _choice(d.get("biome"), BIOMES, "forest")
    b = BIOMES[biome]
    stype = _choice(st.get("type"), ("none", "village", "city"), "village")
    houses = int(_num(st.get("houses", 28 if stype == "city" else 8), 0, 60, 8))
    if stype == "none":
        houses = 0
    weather = _choice(d.get("weather"), ("clear", "rain", "snow"), "clear")
    parts = d.get("particles") if isinstance(d.get("particles"), list) else []
    parts = [p for p in dict.fromkeys(str(x).lower() for x in parts) if p in FX]
    if weather in ("rain", "snow") and weather not in parts:
        parts.append(weather)
    cfg = {
        "seed": int(_num(d.get("seed", random.randint(1, 99999)), 1, 10 ** 6, 1)),
        "biome": biome,
        "time_of_day": _choice(d.get("time_of_day"), TOD_KEYS, "day"),
        "weather": weather,
        "settlement": {
            "type": stype, "houses": houses,
            "fortress": _choice(st.get("fortress"), ("none", "castle"), "none") if stype == "city" else "none",
            "walls": bool(st.get("walls", False)) if stype == "city" else False,
            "wealth_bias": _num(st.get("wealth_bias", 0.0), -0.5, 0.5, 0.0),
        },
        "nature": {
            "tree_density": _num(na.get("tree_density", b["trees"]), 0, 1, b["trees"]),
            "has_river": bool(na.get("has_river", False)),
            "river_width": _num(na.get("river_width", 4), 2, 8, 4),
        },
        "particles": parts,
    }
    return cfg


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text or "")
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("В ответе нейронки нет JSON")
    return json.loads(text[a:b + 1])


def rule_based(prompt):
    """Оффлайн-разбор промпта по ключевым словам (RU/EN), если нет API-ключа."""
    p = (prompt or "").lower()
    has = lambda *w: any(x in p for x in w)
    d = {"settlement": {}, "nature": {}, "particles": []}
    d["biome"] = ("desert" if has("пустын", "desert", "sand", "песок") else
                  "snow" if has("снег", "зим", "snow", "winter", "ледян") else
                  "mountains" if has("гор", "ущель", "кавказ", "чечн", "mountain", "gorge", "canyon") else
                  "hills" if has("холм", "предгор", "hill", "highland") else
                  "steppe" if has("степ", "steppe", "prairie", "прери") else
                  "plains" if has("равнин", "поле", "луг", "plain", "field", "meadow") else "forest")
    d["time_of_day"] = ("hell" if has("ад", "кровав", "красн", "багр", "апокалип", "hell", "blood", "crimson", "red sky") else
                        "night" if has("ноч", "night") else
                        "sunset" if has("закат", "вечер", "sunset", "dusk", "evening") else
                        "dawn" if has("рассвет", "утр", "dawn", "morning") else "day")
    d["weather"] = "rain" if has("дожд", "rain", "ливень") else ("snow" if has("снегопад", "snowfall") else "clear")
    st = d["settlement"]
    if has("город", "city", "town"):
        st.update(type="city", houses=34, walls=has("стен", "wall", "крепост", "fortress"),
                  fortress="castle" if has("замок", "castle", "крепост", "fortress") else "none")
    elif has("деревн", "village", "посёлок", "поселок", "hamlet"):
        st.update(type="village", houses=9)
    elif has("лес", "forest", "природ", "nature", "wild") and not has("дом", "house"):
        st.update(type="none")
    else:
        st.update(type="village", houses=8)
    if has("больш", "large", "big"):
        st["houses"] = int(st.get("houses", 8) * 1.6)
    if has("маленьк", "небольш", "small", "tiny"):
        st["houses"] = max(3, int(st.get("houses", 8) * 0.6))
    st["wealth_bias"] = 0.25 if has("богат", "rich", "wealthy") else (-0.25 if has("бедн", "poor", "slum") else 0.0)
    d["nature"]["has_river"] = has("рек", "river", "stream", "ручей")
    for k, w in (("fireflies", ("светляч", "firefl")), ("dust", ("пыль", "dust")), ("leaves", ("листь", "leaves"))):
        if has(*w):
            d["particles"].append(k)
    if d["weather"] == "clear" and d["time_of_day"] in ("night", "sunset") and not d["particles"]:
        d["particles"].append("fireflies")
    if d["time_of_day"] == "hell" and not d["particles"]:
        d["particles"].append("dust")
    d["seed"] = random.randint(1, 99999)
    return d


def get_prefs():
    a = bpy.context.preferences.addons.get(__name__)
    return a.preferences if a else None


def call_ai(prefs, user_prompt):
    """Возвращает текст ответа или None, если ключа нет."""
    provider = prefs.provider if prefs else "GEMINI"
    env_var = {"ANTHROPIC": "ANTHROPIC_API_KEY", "GEMINI": "GEMINI_API_KEY"}.get(provider, "OPENAI_API_KEY")
    key = (prefs.api_key if prefs else "") or os.environ.get(env_var, "")
    if not key:
        return None
    if provider == "GEMINI":
        model = (prefs.model if prefs else "").strip() or "gemini-3.5-flash-lite"
        url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        body = {
            "model": model,
            "temperature": 0.7,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"content-type": "application/json", "authorization": "Bearer " + key}
    elif provider == "ANTHROPIC":
        model = (prefs.model if prefs else "").strip() or "claude-3-5-sonnet-latest"
        url = "https://anthropic.com"
        body = {"model": model, "max_tokens": 1500, "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}]}
        headers = {"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        model = (prefs.model if prefs else "").strip() or "gpt-4o-mini"
        base = (prefs.base_url if prefs else "https://openai.com").rstrip("/")
        url = base + "/chat/completions"
        body = {"model": model, "temperature": 0.7,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": user_prompt}]}
        headers = {"content-type": "application/json", "authorization": "Bearer " + key}

    headers["user-agent"] = "ai-world-generator/1.0"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        print("[AIW DEBUG URL]", url)
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:300]))
    except urllib.error.URLError as e:
        raise RuntimeError("Сеть: %s" % (e.reason,))

    if provider == "ANTHROPIC":
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return data["choices"][0]["message"]["content"]



# ----------------------------------------------------------------------------
# Объекты, коллекции, материалы
# ----------------------------------------------------------------------------
def fresh_collection(name):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    else:
        for o in list(coll.objects):
            bpy.data.objects.remove(o, do_unlink=True)
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    return coll


def purge_old():
    for coll in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.particles):
        for d in list(coll):
            if d.name.startswith("AIW_") and d.users == 0:
                coll.remove(d)
    for d in list(bpy.data.materials):
        if d.name.startswith("AIW_") and d.users == 0:
            bpy.data.materials.remove(d)
    for d in list(bpy.data.images):
        if d.name.startswith("AIW_") and d.users == 0:
            bpy.data.images.remove(d)


def make_mat(name, color, rough=0.8, emission=0.0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if emission > 0:
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*color, 1)
        e.inputs["Strength"].default_value = emission
        nt.links.new(e.outputs[0], out.inputs[0])
    else:
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = rough
        nt.links.new(b.outputs[0], out.inputs[0])
    return m


def _set_in(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
    return False


# ----------------------------------------------------------------------------
# Генератор
# ----------------------------------------------------------------------------
class Gen:
    def __init__(self, cfg, props):
        self.cfg, self.p = cfg, props
        self.scn = bpy.context.scene
        self.seed = cfg["seed"]
        random.seed(self.seed)
        noise.seed_set(self.seed)
        self.zs = (self.seed % 1000) * 7.31
        self.W = World(cfg["world_size"])
        self.biome = cfg["biome"]
        self.B = BIOMES[self.biome]
        st = cfg["settlement"]
        self.R = min(self.W.size * 0.38, 10 + 7 * math.sqrt(max(st["houses"], 1))) if st["type"] != "none" else 40.0
        self.center = (0.0, 0.0)
        self.houses = []
        self.river = None
        self.cam = None
        self.ref = (0.0, 0.0)
        self.castle_pos = None
        self.wall_R = None
        self.counts = {"houses": 0, "trees": 0, "props": 0}
        self.noise2 = lambda x, y, s, z=0: noise.fractal(Vector((x * s, y * s, self.zs + z)), 0.5, 2.0, 3)

    # ---------------- helpers ----------------
    def spawn(self, name, x, y, z, rot=0.0, scale=(1, 1, 1)):
        e = bpy.data.objects.new(name, None)
        e.instance_type = 'COLLECTION'
        e.instance_collection = bpy.data.collections[name]
        e.empty_display_size = 0.6
        e.location = (x, y, z)
        e.rotation_euler = (0, 0, rot)
        e.scale = scale
        self.OUT.objects.link(e)
        return e
        
    def spawn_obj(self, name, x, y, z, rot=0.0, scale=(1, 1, 1)):
        src = bpy.data.objects.get(name)
        if not src:
            return None
        ob = src.copy()
        ob.location = (x, y, z)
        ob.rotation_euler = (0, 0, rot)
        ob.scale = scale
        self.OUT.objects.link(ob)
        return ob

    def make_obj(self, name, verts, faces, mat=None, smooth=False, coll=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        me.update()
        if smooth:
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        if mat:
            me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        (coll or self.OUT).objects.link(ob)
        return ob

    def visible(self, x, y, z, margin=0.25):
        if not (self.p.camera_cull and self.cam):
            return True
        c = world_to_camera_view(self.scn, self.cam, Vector((x, y, z)))
        return c.z > 0 and -margin < c.x < 1 + margin and -margin < c.y < 1 + margin

    # ---------------- run ----------------
    def run(self):
        t0 = time.time()
        lib = bpy.path.abspath(self.p.library_path) if self.p.library_path else ""
        if not (lib and os.path.isfile(lib)) and "__file__" in globals():
            addon_dir = os.path.dirname(os.path.realpath(__file__))
            for fname in ("AIW_Asset_library.blend", "library.blend"):
                cand = os.path.join(addon_dir, fname)
                if os.path.isfile(cand):
                    lib = cand
                    break
        load_library(lib)
        hide_source_collections()
        self.OUT = fresh_collection(OUT_NAME)
        self.SRC = fresh_collection(SRC_NAME)
        exclude_collection(self.SRC)
        purge_old()
        self.make_heightmap()
        self.make_river()
        self.make_settlement()
        self.setup_camera()
        self.make_nature()
        self.build_terrain()
        self.build_water()
        self.lighting()
        try:
            self.make_particles()
        except Exception as e:
            print("[AIW] particles failed:", e)
            traceback.print_exc()
        self.place_featured()
        c = self.counts
        return "Готово за %.1f с: домов %d, деревьев %d, мелочи %d" % (
            time.time() - t0, c["houses"], c["trees"], c["props"])

    # ---------------- рельеф ----------------
    def _canyon_profile(self, x, y):
        """0 на дне ущелья, резкий подъём стен хребтов по бокам."""
        axis = math.sin(y * 0.011 + self.zs) * 28.0 + math.cos(y * 0.023 - self.zs) * 12.0
        dist_from_floor = abs(x - axis)
        wall = smooth01((dist_from_floor - 18.0) / 75.0)
        return wall ** 1.35
    
    def make_heightmap(self):
        W, f = self.W, self.B["freq"]
        h = np.zeros((W.res, W.res), np.float32)
        is_mount = self.biome == "mountains"

        for j in range(W.res):
            for i in range(W.res):
                x, y = W.X[j, i], W.Y[j, i]
                if is_mount:
                    wx = x + self.noise2(x, y, f * 0.3, 11) * 28.0
                    wy = y + self.noise2(x, y, f * 0.3, 23) * 28.0

                    # 1. Массивные хребты
                    n1 = noise.fractal(Vector((wx * f * 0.45, wy * f * 0.45, self.zs)), 0.48, 2.0, 4)
                    main_ridge = (1.0 - math.sqrt(n1 * n1 + 0.05)) ** 1.25

                    # 2. Боковые отроги и расщелины (кулуары)
                    n2 = noise.fractal(Vector((wx * f * 1.1, wy * f * 1.1, self.zs + 14.0)), 0.5, 2.0, 4)
                    spurs = 1.0 - math.sqrt(n2 * n2 + 0.08)

                    wall = self._canyon_profile(x, y)
                    raw = (0.04 + wall * 1.2) * (main_ridge * 0.78 + spurs * 0.22)

                    # 3. Лёгкая слоистость скальных пластов (убирает "пластилиновость")
                    strata = math.sin(raw * 26.0 + self.noise2(x, y, 0.04, 3) * 2.0) * 0.018
                    val = max(0.0, raw + strata * wall)
                else:
                    val = noise.fractal(Vector((x * f, y * f, self.zs)), 0.5, 2.0, 5)
                h[j, i] = val

        if is_mount:
            # Всего 1 лёгкий проход — сохраняет рельеф скальных пластов без острых иголок
            h_pad = np.pad(h, 1, mode="edge")
            h = h * 0.7 + (h_pad[:-2, 1:-1] + h_pad[2:, 1:-1] + h_pad[1:-1, :-2] + h_pad[1:-1, 2:]) * 0.075

            d = np.hypot(W.X - self.center[0], W.Y - self.center[1]) / (self.R * 0.9)
            flat = 0.35 + 0.65 * smooth01(d)
            W.h = (h * self.B["amp"] * flat).astype(np.float32)
        else:
            d = np.hypot(W.X - self.center[0], W.Y - self.center[1]) / (self.R * 1.3)
            flat = 0.25 + 0.75 * smooth01(d)
            e = np.maximum(np.abs(W.X), np.abs(W.Y)) / (W.size / 2)
            fall = 1 - smooth01((e - 0.8) / 0.2)
            W.h = (h * self.B["amp"] * flat * fall).astype(np.float32)

    def make_river(self):
        W, nat = self.W, self.cfg["nature"]
        if not nat["has_river"]:
            return
        half = W.size / 2
        pad_edge = nat["river_width"] * 3.5 + 6.0  # запас за краем карты, чтобы срез воды всегда уходил за террейн
        if self.biome == "mountains":
            pts = []
            y = -half - pad_edge
            while y <= half + pad_edge:
                axis = math.sin(y * 0.011 + self.zs) * 28.0 + math.cos(y * 0.023 - self.zs) * 12.0
                meander = math.sin(y * 0.032 + self.zs * 2) * 5.0
                x = clampf(axis + meander, -half + 4.0, half - 4.0)
                pts.append((x, y))
                y += 0.6
        else:
            ang = random.uniform(0, math.pi)
            ca, sa = math.cos(ang), math.sin(ang)
            off0 = random.choice((-1, 1)) * random.uniform(0.25, 0.5) * self.R
            A = random.uniform(0.05, 0.11) * W.size
            k = 2 * math.pi * random.uniform(1.0, 2.0) / W.size
            ph = random.uniform(0, 6.28)
            pts = []
            t = -half * 1.8
            while t <= half * 1.8:
                u = off0 + A * math.sin(k * t + ph)
                x, y = ca * t - sa * u, sa * t + ca * u
                if abs(x) <= half + pad_edge and abs(y) <= half + pad_edge:
                    pts.append((x, y))
                t += 0.6
        if len(pts) < 4:
            return
        if self.biome != "mountains" and W.hat(*pts[0]) < W.hat(*pts[-1]):
            pts.reverse()

        ground_z = np.array([W.hat(x, y) for x, y in pts], np.float32)
        # 1. Сначала сглаживаем исходный профиль высот вдоль реки, чтобы убрать мелкие ямы
        smooth_ground = moving_avg(ground_z, 25)
        # 2. Делаем плавный уклон без резких обрывов и затем ещё раз сглаживаем само дно
        bed = np.minimum.accumulate(smooth_ground - 1.25)
        bed = moving_avg(bed, 15).astype(np.float32)

        wd = nat["river_width"]
        widths = []
        river_zone = np.zeros_like(W.h, dtype=bool)

        for ((x, y), b) in zip(pts, bed):
            w_macro = self.noise2(x, y, 0.018, 31)
            cur_w = wd * clampf(0.9 + w_macro * 0.45, 0.65, 1.45)
            widths.append(cur_w)

            # Копаем русло шире (cur_w * 2.4), чтобы вода нигде не утыкалась в берег
            js, is_, tt, d = W.brush(x, y, cur_w * 2.4, 0.0)
            river_zone[js, is_] = True
            profile = (tt * tt * (3.0 - 2.0 * tt)) ** 1.15
            sub = W.h[js, is_]
            W.h[js, is_] = np.where(sub > b, sub + (b - sub) * profile, sub)

            # Тонкая кромка мокрого/песчаного берега
            W.paint(W.road, x, y, cur_w * 1.18, 0.55, 0.35)

        # Сглаживаем сетку террейна в зоне берегов (убирает угловатость полигонов)
        for _ in range(2):
            h_pad = np.pad(W.h, 1, mode="edge")
            h_smooth = (h_pad[:-2, 1:-1] + h_pad[2:, 1:-1] + h_pad[1:-1, :-2] + h_pad[1:-1, 2:]) * 0.25
            W.h = np.where(river_zone, W.h * 0.4 + h_smooth * 0.6, W.h)

        for (x, y), cur_w in zip(pts, widths):
            W.paint(W.water, x, y, cur_w * 1.15, 1.0, 0.45)
            W.mark(W.block, x, y, cur_w * 1.4 + 1.0)
        self.river = (pts, bed, widths)

    # ---------------- поселение ----------------
    def wealth(self, x, y):
        cx, cy = self.center
        st = self.cfg["settlement"]
        d = math.hypot(x - cx, y - cy) / self.R
        w = 1 - d + self.noise2(x, y, 0.03, 9) * 0.35 + st["wealth_bias"]
        if self.castle_pos:
            dc = math.hypot(x - self.castle_pos[0], y - self.castle_pos[1])
            w += 0.5 * max(0.0, 1 - dc / 22)
        if self.wall_R and math.hypot(x - cx, y - cy) > self.wall_R:
            w -= 0.45
        if self.river:
            dd = min(math.hypot(x - px, y - py) for px, py in self.river[0][::3])
            if dd < 18:
                w -= 0.25 * (1 - dd / 18)
        if st["type"] == "village":
            w -= 0.1
        return w

    def tier(self, x, y):
        w = self.wealth(x, y)
        return "rich" if w > 0.62 else "mid" if w > 0.30 else "poor"

    def make_settlement(self):
        st = self.cfg["settlement"]
        if st["type"] == "none":
            return
        W = self.W
        cx, cy = self.center
        cn = pick("center_", self.biome)

        center_blocked = False
        if cn:
            fp = footprint(cn)
            check_radius = max(4.5, max(fp) / 2 + 1.0)
            center_blocked = W.any_in(W.water, cx, cy, check_radius, thr=0.3)

        if not center_blocked:
            z = W.hat(cx, cy)
            W.flatten(cx, cy, 10, z, 0.4)
            if cn:
                fp = footprint(cn)
                self.spawn(cn, cx, cy, W.hat(cx, cy) - 0.02, random.uniform(0, 6.28))
                r = max(fp) / 2
                W.mark(W.solid, cx, cy, r)
                W.mark(W.hard, cx, cy, r)
                W.mark(W.block, cx, cy, r + 3)

        W.paint(W.road, cx, cy, 5.5, 1.0, 0.6)
        W.mark(W.block, cx, cy, 6.5)

        # Сначала ставим мост через реку, чтобы дома не строились на въездах
        self.bridge_ends = []
        self.build_bridge()

        city = st["type"] == "city"
        if city and st["fortress"] == "castle":
            self.build_castle()
        if city and st["walls"]:
            self.build_walls()
        self.place_houses()
        self.build_roads()
        self.place_props()

    def build_castle(self):
        W = self.W
        cn = pick("castle_", self.biome)
        if not cn:
            return
        a = random.uniform(0, 6.28)
        dist = 0.45 * self.R
        x, y = self.center[0] + math.cos(a) * dist, self.center[1] + math.sin(a) * dist
        fp = footprint(cn)
        r = max(fp) / 2
        W.flatten(x, y, r + 8, W.hat(x, y), r / (r + 8))
        rot = yaw_facing(self.center[0] - x, self.center[1] - y)
        self.spawn(cn, x, y, W.hat(x, y) - 0.05, rot)
        W.mark(W.solid, x, y, r)
        W.mark(W.hard, x, y, r)
        W.mark(W.block, x, y, r + 4)
        dl = door_local(cn, fp)
        dx, dy = rotv(dl[0], dl[1], rot)
        self.castle_pos = (x, y)
        self.castle_door = (x + dx + math.sin(rot) * 1.5, y + dy - math.cos(rot) * 1.5)

    def build_bridge(self):
        if not self.river:
            return
        bn = pick("bridge_", self.biome)
        if not bn:
            return
        W = self.W
        pts, bed, widths = self.river
        cx, cy = self.center

        # Ищем точку на реке, ближайшую к центру поселения (в пределах радиуса поселения)
        best_k = min(range(len(pts)), key=lambda k: math.hypot(pts[k][0] - cx, pts[k][1] - cy))
        bx, by = pts[best_k]
        if math.hypot(bx - cx, by - cy) > self.R * 1.2:
            return

        # Вычисляем направление реки в этой точке и перпендикуляр (направление моста)
        p_prev = pts[max(best_k - 2, 0)]
        p_next = pts[min(best_k + 2, len(pts) - 1)]
        dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln  # перпендикуляр к реке

        w_here = float(widths[best_k]) if isinstance(widths, (list, tuple, np.ndarray)) else float(widths)
        bridge_len = w_here * 3.4 + 2.5  # ширина воды (w_here * 3.1) + заход на оба берега

        # Координаты въездов на обоих берегах
        p0 = (bx + nx * (bridge_len * 0.5), by + ny * (bridge_len * 0.5))
        p1 = (bx - nx * (bridge_len * 0.5), by - ny * (bridge_len * 0.5))

        bfp = footprint(bn)
        road_w = 3.2 if self.cfg["settlement"]["type"] == "city" else 2.4
        sx = road_w / max(bfp[0], 0.5)
        sy = bridge_len / max(bfp[1], 0.5)

        rot = yaw_facing(nx, ny)
        water_z = float(bed[best_k]) + 0.95
        z = max(W.hat(*p0), W.hat(*p1), water_z + 0.45)

        self.spawn(bn, bx, by, z, rot, (sx, sy, 1.0))

        # Блокируем зону вокруг моста, чтобы дома и деревья не перекрывали въезд
        W.mark(W.solid, bx, by, bridge_len * 0.5 + 1.5)
        W.mark(W.hard, bx, by, bridge_len * 0.5 + 1.5)
        W.mark(W.block, bx, by, bridge_len * 0.5 + 3.0)

        # Делаем подъездные площадки на обоих берегах, чтобы алгоритм Дейкстры сам привёл к ним дороги
        for px, py in (p0, p1):
            W.flatten(px, py, 3.5, z - 0.1, 0.5)
            W.paint(W.road, px, py, road_w * 0.9, 1.0, 0.6)
            W.mark(W.block, px, py, 4.0)

        self.bridge_ends = [p0, p1]

    def build_walls(self):
        W = self.W
        sn, tn, gn = pick("wall_seg_"), pick("wall_tower_"), pick("wall_gate_")
        if not sn:
            return
        cx, cy = self.center
        Rw = min(self.R * 0.95, W.size * 0.36)
        self.wall_R = Rw
        nv = 14
        a0 = random.uniform(0, 6.28)
        poly = []
        for k in range(nv):
            a = a0 + 2 * math.pi * k / nv + random.uniform(-0.08, 0.08)
            r = Rw * random.uniform(0.93, 1.07)
            poly.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
        sfp = footprint(sn)
        seglen = max(sfp[0], 1.0)
        thick = sfp[1]
        for k in range(nv):
            a, b = poly[k], poly[(k + 1) % nv]
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy)
            yaw = math.atan2(dy, dx)
            n = max(1, round(L / seglen))
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            gate_here = (k == 0 and gn is not None)
            gfp = footprint(gn) if gate_here else (0, 0)
            for s in range(n):
                px, py = a[0] + dx * (s + .5) / n, a[1] + dy * (s + .5) / n
                if gate_here and math.hypot(px - mx, py - my) < gfp[0] / 2 + seglen * 0.5 * 0.9:
                    continue
                if W.water[W.ij(px, py)] > 0.3:
                    continue                                  # через реку стену не тянем
                self.spawn(sn, px, py, W.hat(px, py) - 0.05, yaw, (L / n / seglen, 1, 1))
                for q in range(max(1, int(L / n / 1.5))):
                    qx = px + dx / L * (q - (L / n / 3) / 1.0 * 0)
                W.mark(W.solid, px, py, L / n / 2 + 0.2)
                W.mark(W.hard, px, py, L / n / 2 + 0.2)
                W.mark(W.block, px, py, L / n / 2 + 2.0)
            if gate_here:
                self.spawn(gn, mx, my, W.hat(mx, my) - 0.05, yaw)
                out = Vector((mx - cx, my - cy)).normalized()
                self.gate_front = (mx + out.x * 4, my + out.y * 4)
                W.mark(W.block, mx, my, 6)
            if tn:
                self.spawn(tn, a[0], a[1], W.hat(*a) - 0.05, random.uniform(0, 6.28))
                tfp = footprint(tn)
                W.mark(W.solid, a[0], a[1], max(tfp) / 2)
                W.mark(W.hard, a[0], a[1], max(tfp) / 2)
                W.mark(W.block, a[0], a[1], max(tfp) / 2 + 2)

    def place_houses(self):
        st = self.cfg["settlement"]
        W = self.W
        n = st["houses"]
        cx, cy = self.center
        half = W.size / 2
        margin = {"rich": 3.2, "mid": 2.0, "poor": 1.0}
        for _ in range(n):
            for _try in range(70):
                if self.wall_R:
                    if random.random() < 0.75:
                        d = self.wall_R * 0.85 * math.sqrt(random.random())
                    else:
                        d = self.wall_R * random.uniform(1.15, 1.4)
                else:
                    d = self.R * math.sqrt(random.random())
                d = max(d, 7.5)
                a = random.uniform(0, 6.28)
                x, y = cx + math.cos(a) * d, cy + math.sin(a) * d
                if abs(x) > half - 14 or abs(y) > half - 14:
                    continue
                tier = self.tier(x, y)
                if self.wall_R and d > self.wall_R * 1.08:
                    tier = "poor"
                asset = pick("house_%s_" % tier, self.biome) or pick("house_", self.biome)
                if not asset:
                    return
                fp = footprint(asset)
                r_occ = max(fp) / 2 + margin[tier]
                if W.any_in(W.solid, x, y, r_occ) or W.any_in(W.water, x, y, r_occ, 0.05) \
                        or W.any_in(W.road, x, y, r_occ, 0.3):
                    continue
                rot = yaw_facing(cx - x, cy - y) + random.gauss(0, 0.12)
                hs = []
                for ox in (-fp[0] / 2, 0, fp[0] / 2):
                    for oy in (-fp[1] / 2, 0, fp[1] / 2):
                        rx, ry = rotv(ox, oy, rot)
                        hs.append(W.hat(x + rx, y + ry))
                if max(hs) - min(hs) > 1.6:
                    continue
                z = sum(hs) / len(hs)
                W.flatten(x, y, r_occ + 2.5, z, r_occ / (r_occ + 2.5))
                self.spawn(asset, x, y, z - 0.05, rot)
                W.mark(W.solid, x, y, max(fp) / 2)
                W.mark(W.block, x, y, r_occ + 1.5)
                dl = door_local(asset, fp)
                dx, dy = rotv(dl[0], dl[1], rot)
                fx, fy = rotv(0, -1.0, rot)
                door_pt = (x + dx + fx * 1.6, y + dy + fy * 1.6)
                porch_pt = (x + dx - fx * 0.4, y + dy - fy * 0.4)
                # Освобождаем проход у крыльца в маске solid, чтобы дорога не обрывалась
                js, is_, _, d_mask = W.brush(door_pt[0], door_pt[1], 1.8)
                W.solid[js, is_] &= ~(d_mask <= 1.8)
                self.houses.append(dict(x=x, y=y, rot=rot, fp=fp, asset=asset, tier=tier,
                                        door=door_pt, porch=porch_pt))
                self.counts["houses"] += 1
                break


    # ---------------- дороги ----------------
    def build_roads(self):
        W = self.W
        slope = W.slope()
        base = 1 + slope * 12 + np.where(W.water > 0.1, 1e6, 0.0)
        base = np.where(W.solid, np.inf, base)
        width = 3.2 if self.cfg["settlement"]["type"] == "city" else 2.4
        starts = []
        if getattr(self, "bridge_ends", None):
            for be in self.bridge_ends:
                starts.append((be, be))
        if hasattr(self, "gate_front"):
            starts.append((self.gate_front, self.gate_front))
        if hasattr(self, "castle_door"):
            starts.append((self.castle_door, self.castle_door))
        cx, cy = self.center
        for h in sorted(self.houses, key=lambda h: math.hypot(h["x"] - cx, h["y"] - cy)):
            starts.append((h["door"], h.get("porch", h["door"])))
        for (sx, sy), (px, py) in starts:
            cost = np.where(W.road > 0.4, base * 0.25, base).tolist()
            road = W.road.tolist()
            path = dijkstra_to_road(cost, road, W.ij(sx, sy))
            if not path:
                continue
            pts = smooth_path([(float(W.X[j, i]), float(W.Y[j, i])) for j, i in path])
            pts = [(px, py), (sx, sy)] + pts
            self.paint_road(pts, width)

    def paint_road(self, pts, width):
        W = self.W
        hs = moving_avg([W.hat(x, y) for x, y in pts], 7)
        for k, (x, y) in enumerate(pts):
            if W.water[W.ij(x, y)] > 0.15:
                continue
            js, is_, t, _ = W.brush(x, y, width * 1.5, 0.5)
            W.h[js, is_] += (hs[k] - W.h[js, is_]) * t * 0.6
            W.paint(W.road, x, y, width * 0.8, 1.0, 0.6)
            W.mark(W.block, x, y, width * 0.8 + 1.0)

    # ---------------- мелочь у домов ----------------
    def place_props(self):
        W = self.W
        for h in self.houses:
            coll = bpy.data.collections[h["asset"]]
            cands = []
            slots = [o for o in coll.objects if o.name.startswith("slot_")]
            for o in slots:
                kind = o.name.split("_")[1] if "_" in o.name else ""
                if kind in ("door", "window", "roof"):
                    continue
                name = pick_obj("props_%s_" % kind, self.biome) or pick_obj("props_", self.biome)
                lx, ly = rotv(o.location.x, o.location.y, h["rot"])
                rot_z = h["rot"] + o.rotation_euler.z + random.uniform(-0.35, 0.35)
                cands.append((name, h["x"] + lx, h["y"] + ly, rot_z))
            if not slots:
                hw, hl = h["fp"][0] / 2, h["fp"][1] / 2
                want = {"rich": 2, "mid": 4, "poor": 6}[h["tier"]]
                for _ in range(want * 5):
                    side = random.choice(("back", "left", "right", "cl", "cr"))
                    pad = 0.9
                    if side == "back":
                        lx, ly = random.uniform(-hw + .5, hw - .5), hl + pad
                    elif side == "left":
                        lx, ly = -hw - pad, random.uniform(-hl + 1, hl - 1)
                    elif side == "right":
                        lx, ly = hw + pad, random.uniform(-hl + 1, hl - 1)
                    else:
                        sgn = -1 if side == "cl" else 1
                        if hw < 2.3:
                            continue
                        lx, ly = sgn * random.uniform(1.8, hw - .3), -hl - pad
                    wx, wy = rotv(lx, ly, h["rot"])
                    cands.append((pick_obj("props_", self.biome), h["x"] + wx, h["y"] + wy, random.uniform(0, 6.283)))
                random.shuffle(cands)
                cands = cands[:want * 5]
            placed = 0
            limit = len(slots) if slots else {"rich": 2, "mid": 4, "poor": 6}[h["tier"]]
            for name, x, y, rot in cands:
                if placed >= limit:
                    break
                if not name:
                    continue
                if W.props[W.ij(x, y)] or W.hard[W.ij(x, y)] or W.road[W.ij(x, y)] > 0.1 \
                        or W.water[W.ij(x, y)] > 0.02:
                    continue
                if any(o is not h and math.hypot(x - o["x"], y - o["y"]) < max(o["fp"]) / 2 + 0.3
                       for o in self.houses):
                    continue
                self.spawn_obj(name, x, y, W.hat(x, y), rot)
                W.mark(W.props, x, y, 0.7)
                placed += 1
                self.counts["props"] += 1

    # ---------------- камера ----------------
    def setup_camera(self):
        scn, W = self.scn, self.W
        if not self.p.auto_camera and scn.camera:
            self.cam = scn.camera
            self.ref = (self.cam.location.x, self.cam.location.y)
            return
        cx, cy = self.center
        a = random.uniform(0, 6.28)
        dist = min(W.size * 0.42, max(45.0, self.R * 1.5 + 15))
        px, py = cx + math.cos(a) * dist, cy + math.sin(a) * dist
        pz = max(W.hat(px, py), W.hat(cx, cy)) + 13
        cd = bpy.data.cameras.new("AIW_Camera")
        cd.lens = 30
        cd.clip_end = 3000
        cam = bpy.data.objects.new("AIW_Camera", cd)
        self.OUT.objects.link(cam)
        cam.location = (px, py, pz)
        tgt = Vector((cx, cy, W.hat(cx, cy) + 3))
        cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scn.camera = cam
        bpy.context.view_layer.update()
        self.cam = cam
        self.ref = (px, py)

    # ---------------- природа ----------------
    def make_nature(self):
        W = self.W
        nat = self.cfg["nature"]
        slope = W.slope()
        half = W.size / 2 - 2
        
        # деревья
        td = nat["tree_density"]
        max_tree_z = self.B["amp"] * 0.42 if self.biome == "mountains" else 999.0

        def tree_ok(x, y):
            if td <= 0.001:
                return False
            j, i = W.ij(x, y)
            if W.block[j, i] or W.water[j, i] > 0.02 or W.road[j, i] > 0.1 or slope[j, i] > 0.75:
                return False
            z_here = W.h[j, i]
            if z_here > max_tree_z:
                return False
            alt_fade = 1.0 - smooth01((z_here - max_tree_z * 0.6) / (max_tree_z * 0.4))

            n = self.noise2(x, y, 0.02, 5) + 0.5
            if td < 0.35:
                thresh = 0.75 - td * 1.2
                if n < thresh:
                    return False
                prob = ((n - thresh) / (1.0 - thresh)) * (td * 1.5)
            else:
                prob = td * (0.4 + 0.8 * n)

            return random.random() < clampf(prob * alt_fade, 0.0, 1.0)

        tree_step = 3.0 + (1.0 - td) * 4.5
        tree_tries = int(500 + 21500 * (td ** 1.3))
        pts = poisson_points(tree_step, tree_tries, half, tree_ok)[:3000]
        for x, y in pts:
            z = W.hat(x, y)
            W.mark(W.block, x, y, 1.3)
            if not self.visible(x, y, z + 3):
                continue
            nm = pick("tree_", self.biome)
            if nm:
                s = random.uniform(0.8, 1.35)
                self.spawn(nm, x, y, z - 0.1, random.uniform(0, 6.28), (s, s, s * random.uniform(0.9, 1.2)))
                self.counts["trees"] += 1

        self.grass_slope = slope


    # ---------------- меши ----------------
    def build_terrain(self):
        W = self.W
        n = W.res
        verts = np.stack([W.X, W.Y, W.h], -1).reshape(-1, 3)
        ids = np.arange(n * n).reshape(n, n)
        faces = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], -1).reshape(-1, 4)
        me = bpy.data.meshes.new("AIW_terrain")
        me.from_pydata(verts.tolist(), [], faces.tolist())
        me.update()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        uvl = me.uv_layers.new(name="UV")
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        uvs = np.stack([W.X.ravel() / W.size + .5, W.Y.ravel() / W.size + .5], -1)[vi]
        uvl.data.foreach_set("uv", uvs.ravel().astype(np.float32))
        me.materials.append(self.ground_material())
        ob = bpy.data.objects.new("AIW_terrain", me)
        self.OUT.objects.link(ob)
        # плотность травы для GN-группы "GN_Grass" (если есть в библиотеке)
                # --- ГЕНЕРАЦИЯ ТРАВЫ ЧЕРЕЗ GEOMETRY NODES ---
        try:
            # 1. Считаем маску плотности: 0 на дорогах, воде, под домами, на скалах и в пустыне/зиме
            if self.biome in ("desert", "snow"):
                dens = np.zeros(n * n, dtype=np.float32)
            else:
                slope = getattr(self, "grass_slope", W.slope())
                slope_mask = np.clip(1.0 - (slope - 0.35) * 2.5, 0.0, 1.0)
                alt_mask = np.clip(1.0 - (W.h - self.B["amp"] * 0.45) / (self.B["amp"] * 0.25), 0.0, 1.0) \
                    if self.biome == "mountains" else 1.0
                biome_mult = {"forest": 0.9, "plains": 1.0, "hills": 0.85, "steppe": 0.75, "mountains": 0.7}.get(self.biome, 0.8)

                dens_2d = np.clip(1.0 - 2.2 * W.road - 1.5 * W.solid - 3.0 * W.water, 0.0, 1.0)
                dens_2d = dens_2d * slope_mask * alt_mask * biome_mult
                dens = dens_2d.ravel().astype(np.float32)

            at = me.attributes.new("grass_density", 'FLOAT', 'POINT')
            at.data.foreach_set("value", dens)

            # 2. Собираем пучки травы подходящего биома в служебную коллекцию AIW_Grass_Pool
            grass_pool = fresh_collection("AIW_Grass_Pool")
            exclude_collection(grass_pool)
            g_names = [nm for nm in names_with("grass_") if f"_{self.biome}_" in nm]
            if not g_names:
                other = [f"_{b}_" for b in BIOMES if b != self.biome]
                g_names = [nm for nm in names_with("grass_") if not any(t in nm for t in other)]

            for g_nm in g_names:
                for src_obj in bpy.data.collections[g_nm].all_objects:
                    if src_obj.type == 'MESH':
                        cp = src_obj.copy()
                        grass_pool.objects.link(cp)

            if len(grass_pool.objects) > 0:
                ng = bpy.data.node_groups.get("AIW_GN_Grass")
                if ng:
                    bpy.data.node_groups.remove(ng)
                ng = bpy.data.node_groups.new("AIW_GN_Grass", 'GeometryNodeTree')

                # Создаём интерфейсы входа и выхода (совместимо с Blender 4.x)
                ng.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
                ng.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

                Nn, lk = ng.nodes.new, ng.links.new
                n_in = Nn("NodeGroupInput")
                n_out = Nn("NodeGroupOutput")

                # Читаем атрибут grass_density
                attr = Nn("GeometryNodeInputNamedAttribute")
                attr.data_type = 'FLOAT'
                attr.inputs["Name"].default_value = "grass_density"

                # Раскидываем точки по поверхности террейна
                dist = Nn("GeometryNodeDistributePointsOnFaces")
                dist.distribute_method = 'POISSON'
                dist.inputs["Distance Min"].default_value = 0.45   # минимальный шаг между пучками (м)
                dist.inputs["Density Max"].default_value = 4.5     # густота травы (уменьши до 2.0, если тяжёлые модели)
                dist.inputs["Seed"].default_value = self.seed
                lk(n_in.outputs["Geometry"], dist.inputs["Mesh"])
                lk(attr.outputs["Attribute"], dist.inputs["Density Factor"])

                # Берём коллекцию с пучками травы
                c_info = Nn("GeometryNodeCollectionInfo")
                c_info.inputs["Collection"].default_value = grass_pool
                c_info.inputs["Separate Children"].default_value = True
                c_info.inputs["Reset Children"].default_value = True

                # Случайный поворот и масштаб каждого пучка
                rnd_rot = Nn("FunctionNodeRandomValue")
                rnd_rot.data_type = 'FLOAT_VECTOR'
                rnd_rot.inputs["Min"].default_value = (-0.15, -0.15, 0.0)
                rnd_rot.inputs["Max"].default_value = (0.15, 0.15, 6.283)

                rnd_scl = Nn("FunctionNodeRandomValue")
                rnd_scl.data_type = 'FLOAT'
                rnd_scl.inputs["Min"].default_value = 0.7
                rnd_scl.inputs["Max"].default_value = 1.45

                inst = Nn("GeometryNodeInstanceOnPoints")
                inst.inputs["Pick Instance"].default_value = True
                lk(dist.outputs["Points"], inst.inputs["Points"])
                lk(c_info.outputs["Instances"], inst.inputs["Instance"])
                lk(rnd_rot.outputs["Value"], inst.inputs["Rotation"])
                lk(rnd_scl.outputs["Value"], inst.inputs["Scale"])

                # Объединяем исходный меш земли + инстансы травы
                join = Nn("GeometryNodeJoinGeometry")
                lk(n_in.outputs["Geometry"], join.inputs["Geometry"])
                lk(inst.outputs["Instances"], join.inputs["Geometry"])
                lk(join.outputs["Geometry"], n_out.inputs["Geometry"])

                md = ob.modifiers.new("AIW_Grass", 'NODES')
                md.node_group = ng
        except Exception as e:
            print("[AIW] grass GN error:", e)
            traceback.print_exc()

        self.terrain = ob

    @staticmethod
    def _upsample(a, k):
        n = a.shape[0]
        m = (n - 1) * k + 1
        xs = np.linspace(0, n - 1, m)
        idx = np.arange(n)
        rows = np.array([np.interp(xs, idx, r) for r in a])
        return np.array([np.interp(xs, idx, rows[:, c]) for c in range(m)]).T

    def ground_material(self):
        W, B, p = self.W, self.B, self.p
        mask = self._upsample(W.road.astype(np.float32), 3)
        mask = np.clip((mask - 0.08) * 5.0, 0, 1).astype(np.float32)
        m = mask.shape[0]

        old_img = bpy.data.images.get("AIW_mask")
        if old_img:
            bpy.data.images.remove(old_img)

        tmp_path = os.path.join(bpy.app.tempdir, "AIW_mask.png")
        img = bpy.data.images.new("AIW_mask_tmp", m, m, alpha=False)
        px = np.ones((m, m, 4), np.float32)
        px[..., 0] = px[..., 1] = px[..., 2] = mask
        img.pixels = px.ravel().tolist()
        img.filepath_raw = tmp_path
        img.file_format = 'PNG'
        img.save()
        bpy.data.images.remove(img)

        img = bpy.data.images.load(tmp_path)
        img.name = "AIW_mask"
        img.colorspace_settings.name = 'Non-Color'
        try:
            img.pack()
        except Exception:
            pass

        # 1. Ищем AIW_Mat_library.blend (рядом со скриптом, рядом с текущим .blend или рядом с library.blend)
        candidates = []
        if "__file__" in globals():
            candidates.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), "AIW_Mat_library.blend"))
        if bpy.data.filepath:
            candidates.append(os.path.join(os.path.dirname(bpy.data.filepath), "AIW_Mat_library.blend"))
        if p.library_path:
            lp = bpy.path.abspath(p.library_path)
            candidates.append(os.path.join(os.path.dirname(lp), "AIW_Mat_library.blend"))

        mat_lib_path = next((c for c in candidates if os.path.isfile(c)), "")

               # 2. Загружаем материал под текущий биом (например, AIW_ground_mountains или AIW_ground_grass)
        old_tpl = bpy.data.materials.get("AIW_ground_tpl")
        if old_tpl:
            bpy.data.materials.remove(old_tpl)

        tpl = None
        if mat_lib_path:
            target_names = [f"AIW_ground_{self.biome}", "AIW_ground_grass", "AIW_ground"]
            with bpy.data.libraries.load(mat_lib_path, link=False) as (data_from, data_to):
                if data_from.materials:
                    chosen = next((nm for nm in target_names if nm in data_from.materials), data_from.materials[0])
                    data_to.materials = [chosen]
            if data_to.materials and data_to.materials[0]:
                tpl = data_to.materials[0]
                tpl.name = "AIW_ground_tpl"

                # 3. Если библиотека найдена — копируем материал и втыкаем свежую маску AIW_mask
        if tpl is not None:
            old_mat = bpy.data.materials.get("AIW_ground")
            if old_mat:
                bpy.data.materials.remove(old_mat)
            mat = tpl.copy()
            mat.name = "AIW_ground"

            def apply_mask_to_tree(nt, visited):
                if not nt or nt in visited:
                    return False
                visited.add(nt)
                found = False
                for nd in nt.nodes:
                    if nd.type == 'TEX_IMAGE':
                        tag = (nd.name + " " + nd.label).lower()
                        img_name = nd.image.name.lower() if nd.image else ""
                        if "mask" in tag or "aiw_mask" in img_name or nd.image is None:
                            nd.image = img
                            nd.interpolation = 'Cubic'
                            found = True
                    elif nd.type == 'GROUP' and nd.node_tree:
                        if apply_mask_to_tree(nd.node_tree, visited):
                            found = True
                return found

            if mat.use_nodes and mat.node_tree:
                apply_mask_to_tree(mat.node_tree, set())
            return mat

        # 4. Фоллбэк: если AIW_Mat_library.blend не найден, собираем стандартный шейдер
        mat = bpy.data.materials.new("AIW_ground")
        mat.diffuse_color = (*B["ground"][0], 1)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        Nn, L = nt.nodes.new, nt.links.new
        out, bs, tc = Nn("ShaderNodeOutputMaterial"), Nn("ShaderNodeBsdfPrincipled"), Nn("ShaderNodeTexCoord")
        bs.inputs["Roughness"].default_value = 0.95

        nz = Nn("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 0.12
        nz.inputs["Detail"].default_value = 6
        L(tc.outputs["Object"], nz.inputs["Vector"])
        mx_g = Nn("ShaderNodeMixRGB")
        mx_g.inputs["Color1"].default_value = (*B["ground"][0], 1)
        mx_g.inputs["Color2"].default_value = (*B["ground"][1], 1)
        L(nz.outputs["Fac"], mx_g.inputs["Fac"])

        mk = Nn("ShaderNodeTexImage")
        mk.image = img
        mk.interpolation = 'Cubic'
        L(tc.outputs["UV"], mk.inputs["Vector"])

        fin = Nn("ShaderNodeMixRGB")
        L(mk.outputs["Color"], fin.inputs["Fac"])
        L(mx_g.outputs["Color"], fin.inputs["Color1"])
        fin.inputs["Color2"].default_value = (*B["road"][0], 1)
        L(fin.outputs["Color"], bs.inputs["Base Color"])
        L(bs.outputs["BSDF"], out.inputs["Surface"])
        return mat

    def build_water(self):
        if not self.river:
            return
        pts, bed, widths = self.river
        half = self.W.size / 2
        L, R = [], []
        for k, (x, y) in enumerate(pts):
            a, b = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy) or 1
            nx, ny = -dy / ln, dx / ln
            z = float(bed[k]) + 0.95
            w_here = float(widths[k]) if isinstance(widths, (list, tuple, np.ndarray)) else float(widths)
            lx = clampf(x + nx * w_here * 1.55, -half, half)
            ly = clampf(y + ny * w_here * 1.55, -half, half)
            rx = clampf(x - nx * w_here * 1.55, -half, half)
            ry = clampf(y - ny * w_here * 1.55, -half, half)
            L.append((lx, ly, z))
            R.append((rx, ry, z))
        verts = L + R
        n = len(pts)
        faces = [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)]

        mat = bpy.data.materials.new("AIW_water")
        mat.diffuse_color = (0.8, 0.9, 1.0, 1)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        Nn, lk = nt.nodes.new, nt.links.new

        out = Nn("ShaderNodeOutputMaterial")
        bs = Nn("ShaderNodeBsdfPrincipled")
        tc = Nn("ShaderNodeTexCoord")

        bs.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bs.inputs["Roughness"].default_value = 0.0
        _set_in(bs, ("IOR",), 1.4)
        _set_in(bs, ("Transmission Weight", "Transmission"), 1.0)

        nz = Nn("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 5.0
        nz.inputs["Detail"].default_value = 1.0
        nz.inputs["Roughness"].default_value = 0.5
        nz.inputs["Lacunarity"].default_value = 1.0
        lk(tc.outputs["Object"], nz.inputs["Vector"])

        bump = Nn("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.05
        bump.inputs["Distance"].default_value = 1.0

        lk(nz.outputs["Fac"], bump.inputs["Height"])
        lk(bump.outputs["Normal"], bs.inputs["Normal"])
        lk(bs.outputs["BSDF"], out.inputs["Surface"])

        self.make_obj("AIW_water", verts, faces, mat, smooth=True)

    # ---------------- свет и мир ----------------
    def lighting(self):
        scn = self.scn
        tod = self.cfg["time_of_day"]
        t = TOD.get(tod, TOD["day"])
        weather = self.cfg["weather"]
        dim = 0.45 if weather in ("rain", "snow") else 1.0

        # World
        w = scn.world or bpy.data.worlds.new("AIW_World")
        scn.world = w
        w.use_nodes = True
        nt = w.node_tree
        nt.nodes.clear()
        Nn, lk = nt.nodes.new, nt.links.new

        out = Nn("ShaderNodeOutputWorld")
        bg = Nn("ShaderNodeBackground")
        lk(bg.outputs[0], out.inputs[0])

                # 1. Ищем HDRI: сначала путь пользователя, затем случайная из подходящих в папке hdri/
        hdri = bpy.path.abspath(self.p.hdri_path) if self.p.hdri_path else ""
        if not (hdri and os.path.isfile(hdri)) and "__file__" in globals():
            hdri_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "hdri")
            if os.path.isdir(hdri_dir):
                exts = (".exr", ".hdr", ".jpg", ".png")
                cands = [
                    os.path.join(hdri_dir, f)
                    for f in sorted(os.listdir(hdri_dir))
                    if f.lower().endswith(exts)
                    and (f.lower().startswith(f"{tod}_") or os.path.splitext(f.lower())[0] == tod)
                ]
                if cands:
                    hdri = random.choice(cands)

        done = False
        if hdri and os.path.isfile(hdri):
            try:
                tc = Nn("ShaderNodeTexCoord")
                mp = Nn("ShaderNodeMapping")
                mp.inputs["Rotation"].default_value = (0.0, 0.0, random.uniform(0.0, 6.28))
                lk(tc.outputs["Generated"], mp.inputs["Vector"])

                env = Nn("ShaderNodeTexEnvironment")
                img_name = "AIW_hdri_" + os.path.basename(hdri)
                im = bpy.data.images.get(img_name)
                if im is None:
                    im = bpy.data.images.load(hdri)
                    im.name = img_name
                env.image = im
                lk(mp.outputs["Vector"], env.inputs["Vector"])
                lk(env.outputs["Color"], bg.inputs["Color"])

                bg.inputs["Strength"].default_value = (0.35 if tod == "night" else 1.0) * dim
                done = True
            except Exception as e:
                print("[AIW] HDRI load error:", e)


        # 2. Фоллбэк (если HDRI не найдена)
        if not done:
            if tod == "hell":
                tc = Nn("ShaderNodeTexCoord")
                sep = Nn("ShaderNodeSeparateXYZ")
                lk(tc.outputs["Generated"], sep.inputs["Vector"])

                ramp = Nn("ShaderNodeValToRGB")
                ramp.color_ramp.elements[0].position = 0.0
                ramp.color_ramp.elements[0].color = (0.65, 0.015, 0.005, 1.0)
                e_mid = ramp.color_ramp.elements.new(0.28)
                e_mid.color = (0.22, 0.006, 0.003, 1.0)
                ramp.color_ramp.elements[-1].position = 0.75
                ramp.color_ramp.elements[-1].color = (0.03, 0.002, 0.002, 1.0)

                lk(sep.outputs["Z"], ramp.inputs["Fac"])
                lk(ramp.outputs["Color"], bg.inputs["Color"])
                bg.inputs["Strength"].default_value = t["sky"] * dim
                done = True
            elif tod != "night":
                try:
                    sky = Nn("ShaderNodeTexSky")
                    sky.sky_type = 'NISHITA'
                    sky.sun_elevation = math.radians(t["elev"])
                    sky.sun_rotation = math.radians(t["azim"])
                    try:
                        sky.sun_disc = False
                    except Exception:
                        pass
                    lk(sky.outputs["Color"], bg.inputs["Color"])
                    bg.inputs["Strength"].default_value = t["sky"] * dim * 0.45
                    done = True
                except Exception as e:
                    print("[AIW] sky:", e)

        if not done:
            bg.inputs["Color"].default_value = (0.012, 0.02, 0.05, 1) if tod == "night" else (0.45, 0.6, 0.8, 1)
            bg.inputs["Strength"].default_value = 1.0 if tod == "night" else t["sky"] * dim

        # 3. Sun / Moon (при активной HDRI работает как мягкий заполняющий свет без двойных теней)
        ld = bpy.data.lights.new("AIW_Sun", 'SUN')
        ld.color = t["color"]
        ld.energy = (t["energy"] * 0.25 if (done and hdri) else t["energy"]) * dim
        ld.angle = math.radians(3.0 if weather == "clear" else 10.0)
        so = bpy.data.objects.new("AIW_Sun", ld)
        so.rotation_euler = (math.radians(90 - t["elev"]), 0, math.radians(t["azim"]))
        self.OUT.objects.link(so)

        # 4. Включаем AgX для реалистичного динамического диапазона
        try:
            scn.view_settings.view_transform = 'AgX'
            scn.view_settings.look = 'AgX - Medium High Contrast'
        except Exception:
            pass

        if weather == "rain":
            scn.render.use_motion_blur = True
            scn.render.motion_blur_shutter = 0.6


    # ---------------- частицы ----------------
    def fx_source(self, kind, cfg):
        if cfg["shape"] == "quad":
            v, f = box(0, 0, 0, 1, 0.7, 0.01)
            v = [(x * cfg["size"], y * cfg["size"], z) for x, y, z in v]
        elif cfg["shape"] == "streak":
            v, f = box(0, 0, 0, 0.012, 0.012, 0.7)
        else:
            v, f = octa(0, 0, 0, 1, 1, 1)
        mat = make_mat("AIW_fx_" + kind, cfg["color"], 0.6, cfg["strength"])
        return self.make_obj("AIW_src_" + kind, v, f, mat, coll=self.SRC)

    def make_particles(self):
        W, scn = self.W, self.scn
        cx, cy = self.center
        side = min(W.size * 0.9, max(80.0, 2 * self.R + 40))
        zc = W.hat(cx, cy)
        fe = max(scn.frame_end, 24)
        for kind in self.cfg["particles"]:
            c = FX.get(kind)
            if not c:
                continue
            src = self.fx_source(kind, c)
            life = c["life"]
            span = fe + life
            count = int(min(300000, c["n"] * span / life * (side / 100.0) ** 2 * c["span"]))
            h = side / 2
            verts = [(cx - h, cy - h, zc + c["z"]), (cx + h, cy - h, zc + c["z"]),
                     (cx + h, cy + h, zc + c["z"]), (cx - h, cy + h, zc + c["z"])]
            em = self.make_obj("AIW_fx_" + kind, verts, [(0, 1, 2, 3)])
            em.display_type = 'WIRE'
            md = em.modifiers.new("fx_" + kind, 'PARTICLE_SYSTEM')
            st = bpy.data.particles.new("AIW_" + kind)
            md.particle_system.settings = st
            st.type = 'EMITTER'
            st.count = count
            st.frame_start = -life
            st.frame_end = fe
            st.lifetime = life
            st.lifetime_random = 0.4
            st.emit_from = 'FACE'
            em.show_instancer_for_render = False
            em.show_instancer_for_viewport = False
            st.physics_type = 'NEWTON'
            st.normal_factor = 0.0
            st.object_align_factor = c["vel"]
            st.factor_random = c["rnd"]
            st.brownian_factor = c["brown"]
            st.effector_weights.gravity = c["grav"]
            st.render_type = 'OBJECT'
            st.instance_object = src
            st.particle_size = c["size"] if c["shape"] != "quad" else 1.0
            st.size_random = 0.5
            st.use_render_emitter = False

    # ---------------- персонаж пользователя ----------------
    def place_featured(self):
        coll = self.p.featured
        if not coll:
            return
        W = self.W
        cx, cy = self.center
        dx, dy = self.ref[0] - cx, self.ref[1] - cy
        ln = math.hypot(dx, dy) or 1
        x, y = cx + dx / ln * 4.0, cy + dy / ln * 4.0
        rot = yaw_facing(self.ref[0] - x, self.ref[1] - y)
        self.spawn(coll.name, x, y, W.hat(x, y), rot)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def _on_provider_update(self, context):
    defaults = {
        "GEMINI": "gemini-2.5-flash",
        "ANTHROPIC": "claude-3-5-sonnet-latest",
        "OPENAI": "gpt-4o-mini",
    }
    self.model = defaults.get(self.provider, "")


class AIW_Prefs(bpy.types.AddonPreferences):
    bl_idname = __name__
    provider: bpy.props.EnumProperty(
        name="Провайдер",
        items=[
            ("GEMINI", "Google Gemini", ""),
            ("ANTHROPIC", "Anthropic (Claude)", ""),
            ("OPENAI", "OpenAI-совместимый (OpenAI, Groq, OpenRouter, Ollama...)", ""),
        ],
        default="GEMINI",
        update=_on_provider_update,
    )
    api_key: bpy.props.StringProperty(
        name="API key",
        subtype='PASSWORD',
        description="Ключ от Google AI Studio / Anthropic / OpenAI (или переменная окружения GEMINI_API_KEY)",
    )
    model: bpy.props.StringProperty(name="Модель", default="gemini-3.5-flash-lite")
    base_url: bpy.props.StringProperty(name="Base URL (OpenAI-стиль)", default="https://openai.com")

    def draw(self, context):
        c = self.layout.column()
        c.prop(self, "provider")
        c.prop(self, "api_key")
        c.prop(self, "model")
        if self.provider == 'OPENAI':
            c.prop(self, "base_url")
        c.label(text="Без ключа работает оффлайн-разбор промпта по ключевым словам.")



class AIW_Props(bpy.types.PropertyGroup):
    prompt: bpy.props.StringProperty(name="Промпт", default="Уютная деревня у реки на закате, светлячки")
    world_size: bpy.props.IntProperty(name="Размер мира (м)", default=200, min=100, max=400)
    random_seed: bpy.props.BoolProperty(name="Новый seed от ИИ/случайный", default=True)
    auto_camera: bpy.props.BoolProperty(name="Авто-камера", default=True)
    camera_cull: bpy.props.BoolProperty(name="Генерить только в кадре камеры", default=False)
    library_path: bpy.props.StringProperty(name="library.blend", subtype='FILE_PATH', default="")
    hdri_path: bpy.props.StringProperty(name="HDRI (опц.)", subtype='FILE_PATH', default="")
    grass_tex: bpy.props.StringProperty(name="Текстура земли (опц.)", subtype='FILE_PATH', default="")
    road_tex: bpy.props.StringProperty(name="Текстура дороги (опц.)", subtype='FILE_PATH', default="")
    featured: bpy.props.PointerProperty(name="Персонаж в центре", type=bpy.types.Collection)
    status: bpy.props.StringProperty(default="")


def write_json_text(cfg):
    t = bpy.data.texts.get(TXT_NAME) or bpy.data.texts.new(TXT_NAME)
    t.clear()
    t.write(json.dumps(cfg, indent=2, ensure_ascii=False))


def do_generate(op, context, cfg):
    p = context.scene.aiw
    cfg = dict(cfg)
    cfg["world_size"] = p.world_size
    try:
        msg = Gen(cfg, p).run()
    except Exception as e:
        traceback.print_exc()
        p.status = "Ошибка: %s" % e
        op.report({'ERROR'}, "Генерация упала: %s (см. System Console)" % e)
        return {'CANCELLED'}
    p.status = msg
    op.report({'INFO'}, msg)
    return {'FINISHED'}


class AIW_OT_generate_ai(bpy.types.Operator):
    bl_idname = "aiw.generate_ai"
    bl_label = "Generate from prompt"
    bl_description = "Промпт -> нейронка -> JSON -> сцена"

    def execute(self, context):
        p = context.scene.aiw
        used = "AI"
        try:
            raw = call_ai(get_prefs(), p.prompt)
            if raw is None:
                data = rule_based(p.prompt)
                used = "оффлайн-разбор (нет API-ключа)"
            else:
                data = extract_json(raw)
        except Exception as e:
            traceback.print_exc()
            self.report({'WARNING'}, "ИИ не ответил (%s), использую оффлайн-разбор" % e)
            data = rule_based(p.prompt)
            used = "оффлайн-разбор"
        cfg = validate(data)
        if p.random_seed:
            cfg["seed"] = random.randint(1, 999999)
        write_json_text(cfg)
        self.report({'INFO'}, "JSON: %s" % used)
        return do_generate(self, context, cfg)


class AIW_OT_generate_json(bpy.types.Operator):
    bl_idname = "aiw.generate_json"
    bl_label = "Regenerate from JSON"
    bl_description = "Собрать сцену из JSON в текстовом блоке AIW_world.json (можно править руками)"
    new_seed: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        t = bpy.data.texts.get(TXT_NAME)
        if not t:
            self.report({'ERROR'}, "Сначала нажми Generate from prompt (создастся %s)" % TXT_NAME)
            return {'CANCELLED'}
        try:
            cfg = validate(json.loads(t.as_string()))
        except Exception as e:
            self.report({'ERROR'}, "Битый JSON: %s" % e)
            return {'CANCELLED'}
        if self.new_seed:
            cfg["seed"] = random.randint(1, 999999)
            write_json_text(cfg)
        return do_generate(self, context, cfg)


class AIW_OT_placeholders(bpy.types.Operator):
    bl_idname = "aiw.export_placeholders"
    bl_label = "Save placeholder library"
    bl_description = "Записать заглушки в .blend, чтобы заменить их своими моделями (имена сохранить)"
    filepath: bpy.props.StringProperty(subtype='FILE_PATH')

    def invoke(self, context, event):
        self.filepath = bpy.path.abspath("//library.blend") if bpy.data.filepath else "library.blend"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        for c in list(bpy.data.collections):
            if c.get("placeholder") or c.get("aiw_loaded"):
                remove_collection_deep(c)
        ensure_assets()
        colls = {c for c in bpy.data.collections if c.get("placeholder")}
        path = self.filepath if self.filepath.endswith(".blend") else self.filepath + ".blend"
        bpy.data.libraries.write(path, colls, fake_user=True)
        context.scene.aiw.library_path = path
        self.report({'INFO'}, "Записано %d коллекций: %s" % (len(colls), path))
        return {'FINISHED'}


class AIW_PT_panel(bpy.types.Panel):
    bl_label = "AI World"
    bl_idname = "AIW_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "AI World"

    def draw(self, context):
        p = context.scene.aiw
        l = self.layout
        l.prop(p, "prompt", text="")
        l.operator("aiw.generate_ai", icon='WORLD', text="Generate (AI)")
        row = l.row(align=True)
        row.operator("aiw.generate_json", text="From JSON").new_seed = False
        row.operator("aiw.generate_json", text="New seed").new_seed = True
        if p.status:
            l.label(text=p.status)
        b = l.box()
        b.label(text="Мир")
        b.prop(p, "world_size")
        b.prop(p, "random_seed")
        b.prop(p, "auto_camera")
        b.prop(p, "camera_cull")
        b.prop(p, "featured")
        b = l.box()
        b.label(text="Ассеты и текстуры")
        b.prop(p, "library_path")
        b.operator("aiw.export_placeholders", icon='FILE_BLEND')
        b.prop(p, "hdri_path")
        b.prop(p, "grass_tex")
        b.prop(p, "road_tex")
        l.label(text="JSON: текстовый блок %s" % TXT_NAME)


CLASSES = (AIW_Prefs, AIW_Props, AIW_OT_generate_ai, AIW_OT_generate_json,
           AIW_OT_placeholders, AIW_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aiw = bpy.props.PointerProperty(type=AIW_Props)


def unregister():
    del bpy.types.Scene.aiw
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
