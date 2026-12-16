#!/usr/bin/env python3
"""Export an apartment from Yaron's apartment-drone-sim to a wall JSON (meters) for Gazebo.

Reads the map straight from his code, so the Gazebo world is the SAME map his 2D sim uses.
Every wall is recorded as its centerline (x1, y1, x2, y2) + thickness, by hooking the
_add_thick() helper that all his walls go through (_add_poly, _door_gap, _t, _d).

Frames:
  his map:  cm, top-down, Y DOWN (screen), origin top-left
  output:   m, Gazebo ENU, Y UP:  x_m = x_cm / 100,  y_m = -y_cm / 100
  Angles flip sign with the Y flip (his clockwise = Gazebo counter-clockwise).

    python tools/apartment/export_flat.py <path-to-apartment-drone-sim> [name] [out.json]
    python tools/apartment/export_flat.py ../apartment-drone-sim yaron worlds/yaron_flat.json
"""
import json
import sys
from pathlib import Path


def export(repo: Path, name: str) -> dict:
    sys.path.insert(0, str(repo))
    from apartment_drone import apartment  # noqa: E402

    segs = []
    real_add_thick = apartment._add_thick

    def rec(walls, x1, y1, x2, y2):
        segs.append((x1, y1, x2, y2))
        real_add_thick(walls, x1, y1, x2, y2)

    apartment._add_thick = rec            # used by _add_poly and _door_gap
    if name == "yaron":
        from apartment_drone import yaron_flat
        yaron_flat._add_thick = rec        # yaron_flat imported the name directly
    walls, labels, doors, start = apartment.load_apartment(name)
    apartment._add_thick = real_add_thick

    def m(x, y):
        return round(x / 100.0, 4), round(-y / 100.0, 4)

    if start is None:
        start = (200.0, 400.0)
    return {
        "title": "הדירה של ירון" if name == "yaron" else f"apartment {name}",
        "desc": "אותה מפה כמו בסימולציה של ירון (apartment-drone-sim), מיוצאת מהקוד שלו",
        "source": f"apartment-drone-sim load_apartment({name!r})",
        "frame": "Gazebo ENU meters: x = x_cm/100, y = -y_cm/100 (his map is Y-down)",
        "size_m": [apartment.WIDTH_CM / 100.0, apartment.HEIGHT_CM / 100.0],
        "wall_thickness_m": apartment.WALL_THICKNESS_CM / 100.0,
        "walls": [[*m(a, b), *m(c, d)] for a, b, c, d in segs],
        "doors": [{"name": d.name, "seg": [*m(d.x1, d.y1), *m(d.x2, d.y2)]} for d in doors],
        "rooms": [{"name": l.name, "label_m": list(m(l.x, l.y)), "area_m2": round(l.area_m2, 1),
                   "polygon": [list(m(x, y)) for x, y in (l.polygon or [])]} for l in labels],
        "start_m": list(m(*start)),
        "drone": "cage",   # launch_headless.sh: x500 flight model, 36 cm cage (70 cm doors)
        "n_edges_2d": len(walls),
    }


def main():
    repo = Path(sys.argv[1]).resolve()
    name = sys.argv[2] if len(sys.argv) > 2 else "yaron"
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parents[2] / "worlds" / f"{name}_flat.json"
    data = export(repo, name)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"wrote {out}: {len(data['walls'])} wall segments, {len(data['doors'])} doors, "
          f"{len(data['rooms'])} rooms, start {data['start_m']}")


if __name__ == "__main__":
    main()
