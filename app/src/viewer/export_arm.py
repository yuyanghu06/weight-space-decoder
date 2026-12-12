"""Rebuild the bundled SO-101 visual model from the same files that MuJoCo reads.

From the project root, run `uv run app/src/viewer/export_arm.py`.
This is an offline asset build, not a dependency of the desktop application.
"""
# /// script
# dependencies = ["trimesh==5.2.5", "numpy", "scipy", "networkx"]
# ///

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

REVISION = "3abca2e302625cec9429c49806121ea2855cef81"
ASSETS = Path(".runs/so101") / REVISION


def build():
    source = ET.parse(ASSETS / "so101.xml")
    scene = trimesh.Scene()
    for body in source.iterfind(".//worldbody//body"):
        # Body poses arrive in world coordinates. Keep only the fixed local offsets
        # of the parts attached to each body, with no joint hierarchy or animation.
        parent = body.attrib["name"]
        scene.graph.update(frame_to=parent)
        for geom in body.findall("geom"):
            if geom.get("class") != "visual" and geom.get("group") not in {"1", "2"}:
                continue
            name = geom.get("mesh") or geom.attrib["name"]
            if name not in scene.geometry:
                if geom.get("mesh"):
                    mesh = trimesh.load_mesh(ASSETS / "assets" / f"{name}.stl")
                    mesh = mesh.smooth_shaded
                else:
                    size = np.fromstring(geom.attrib["size"], sep=" ")
                    if geom.get("type") == "box":
                        mesh = trimesh.creation.box(extents=size * 2)
                    elif geom.get("type") == "cylinder":
                        mesh = trimesh.creation.cylinder(radius=size[0], height=size[1] * 2)
                    else:
                        raise ValueError(f"Unexpected geometry {name}")
                scene.geometry[name] = mesh
            transform = trimesh.transformations.quaternion_matrix(
                np.fromstring(geom.attrib["quat"], sep=" ")
            )
            transform[:3, 3] = np.fromstring(geom.attrib["pos"], sep=" ")
            scene.graph.update(
                frame_from=parent, frame_to=f"{name}__{parent}", matrix=transform, geometry=name
            )

    def attribution(tree):
        tree["asset"]["extras"] = {
            "source": f"https://github.com/google-deepmind/mujoco_menagerie/tree/{REVISION}/robotstudio_so101",
            "modifications": "Repacked visual meshes, split sharp edges and attached parts to separate body nodes.",
            "license": (ASSETS / "LICENSE").read_text(),
        }

    output = Path(__file__).with_name("so101.glb")
    output.write_bytes(trimesh.exchange.gltf.export_glb(
        scene, include_normals=True, tree_postprocessor=attribution
    ))
    print(f"Exported {len(scene.graph.nodes_geometry)} parts to {output}")


if __name__ == "__main__":
    build()
