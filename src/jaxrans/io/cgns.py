"""Writing CGNS files (HDF5 storage, structured zones) with h5py.

One base, one zone per block: the node coordinates, cell-centred fields in a
``FlowSolution_t``, and every boundary patch as a ``BC_t`` (a ``PointRange``
of nodes, ``FamilySpecified``) whose ``Family_t``, named after the patch,
carries the CGNS boundary type. Tecplot, ParaView
and the CGNS tools read it; ``mesh/cgns.py`` reads it back as a grid.

The HDF5 layout follows the CGNS SIDS-to-HDF5 mapping: a group per node with
the attributes ``name``, ``label``, ``type`` and ``flags``, the node's data
in the dataset ``" data"``, arrays stored in the reverse (Fortran) index
order. Reference: CGNS Standard Interface Data Structures and its HDF5 file
mapping, https://cgns.github.io.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BC_TYPES = {"no_slip_wall": "BCWallViscous", "slip_wall": "BCWallInviscid", "symmetry": "BCSymmetryPlane",
            "far_field": "BCFarfield", "inflow_total": "BCInflowSubsonic", "outflow_static": "BCOutflowSubsonic",
            "overset": "UserDefined"}
"""CGNS boundary types of the solver's boundary conditions (``mesh/block.py``)."""

LIBRARY_VERSION = 3.4
"""The version the file declares: it uses nothing newer, and readers built on
older libraries warn about files labelled newer than they are."""


@dataclass
class Zone:
    """A structured block: ``nodes`` ``(dim, *node shape)``, cell ``fields``
    by name, and boundary ``patches`` ``(patch, condition, begin, end)``
    with 1-based node index ranges."""

    name: str
    nodes: np.ndarray
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    patches: list[tuple[str, str | None, list[int], list[int]]] = field(default_factory=list)


def _fixed(text: str, size: int) -> np.ndarray:
    return np.array(text.encode()[:size - 1], dtype=f"S{size}")


def _node(parent, name: str, label: str, data=None, kind: str | None = None):
    group = parent.create_group(name, track_order=True)
    if data is not None and kind is None:
        data = np.asarray(data)
        kind = {"i": "I4", "u": "I4", "f": "R8"}[data.dtype.kind]
        data = data.astype(np.int32 if kind == "I4" else np.float64)
    group.attrs.create("name", _fixed(name, 33))
    group.attrs.create("label", _fixed(label, 33))
    group.attrs.create("type", _fixed(kind or "MT", 3))
    group.attrs.create("flags", np.array([1], dtype=np.int32))
    if data is not None:
        group.create_dataset(" data", data=data)
    return group


def _text_node(parent, name: str, label: str, text: str):
    return _node(parent, name, label, np.frombuffer(text.encode(), dtype=np.int8), kind="C1")


def _array(parent, name: str, values: np.ndarray, label: str = "DataArray_t"):
    """A Fortran-ordered array: stored with the indices reversed."""
    values = np.asarray(values, dtype=np.float64)
    return _node(parent, name, label, np.ascontiguousarray(values.transpose()), kind="R8")


def write_cgns(path: str | Path, zones: list[Zone], *, cell_dim: int, physical_dim: int,
               families: dict[str, str | None] | None = None, reference: dict[str, float] | None = None,
               description: str = "") -> Path:
    """Write ``zones`` as one CGNS base; ``families`` the boundary condition
    of every patch name (a ``Family_t`` each), ``reference`` freestream
    values (``ReferenceState_t``), ``description`` a ``Descriptor_t``."""
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", track_order=True) as f:
        f.attrs.create("name", _fixed("HDF5 MotherNode", 33))
        f.attrs.create("label", _fixed("Root Node of HDF5 File", 33))
        f.attrs.create("type", _fixed("MT", 3))
        f.create_dataset(" format", data=np.frombuffer(b"IEEE_LITTLE_32", dtype=np.int8))
        f.create_dataset(" hdf5version", data=np.frombuffer(
            f"HDF5 Version {h5py.version.hdf5_version}".encode().ljust(33, b"\0"), dtype=np.int8))
        _node(f, "CGNSLibraryVersion", "CGNSLibraryVersion_t", np.array([LIBRARY_VERSION], np.float32), kind="R4")
        base = _node(f, "Base", "CGNSBase_t", np.array([cell_dim, physical_dim], np.int32))
        if description:
            _text_node(base, "Description", "Descriptor_t", description)
        _text_node(base, "SimulationType", "SimulationType_t", "NonTimeAccurate")
        _text_node(base, "DataClass", "DataClass_t", "NormalizedByUnknownDimensional")
        if reference:
            state = _node(base, "ReferenceState", "ReferenceState_t")
            for name, value in reference.items():
                _node(state, name, "DataArray_t", np.array([float(value)]), kind="R8")
        for name, condition in (families or {}).items():
            family = _node(base, name, "Family_t")
            _text_node(family, "FamilyBC", "FamilyBC_t", BC_TYPES.get(condition or "", "BCTypeUserDefined"))
        for zone in zones:
            _write_zone(base, zone)
    return path


def _write_zone(base, zone: Zone) -> None:
    nodes = np.asarray(zone.nodes)
    shape = nodes.shape[1:]
    size = np.array([list(shape), [n - 1 for n in shape], [0] * len(shape)], np.int32)
    z = _node(base, zone.name, "Zone_t", size, kind="I4")
    _text_node(z, "ZoneType", "ZoneType_t", "Structured")
    coordinates = _node(z, "GridCoordinates", "GridCoordinates_t")
    for c, values in zip("XYZ", nodes):
        _array(coordinates, f"Coordinate{c}", values)
    if zone.fields:
        solution = _node(z, "FlowSolution", "FlowSolution_t")
        _text_node(solution, "GridLocation", "GridLocation_t", "CellCenter")
        for name, values in zone.fields.items():
            _array(solution, name, values)
    if zone.patches:
        zbc = _node(z, "ZoneBC", "ZoneBC_t")
        for k, (patch, condition, begin, end) in enumerate(zone.patches):
            # The type lives on the patch's Family_t: FamilySpecified is the
            # form every reader takes (ParaView's loads no other on a structured zone).
            bc = _text_node(zbc, f"{patch}_{k + 1}", "BC_t", "FamilySpecified")
            _node(bc, "PointRange", "IndexRange_t", np.array([begin, end], np.int32), kind="I4")
            _text_node(bc, "FamilyName", "FamilyName_t", patch)


def patch_ranges(block) -> list[tuple[str, str | None, list[int], list[int]]]:
    """The boundary patches of a 2D or 3D block as 1-based node ranges."""
    out = []
    shape = tuple(np.asarray(block.nodes).shape[1:])
    for side, seg in block.sides.boundaries():
        axis = "ijk".index(side[0])
        fixed = 1 if side.endswith("min") else shape[axis]
        running = [a for a in range(len(shape)) if a != axis]
        starts = np.atleast_1d(seg.start)
        stops = np.atleast_1d(seg.stop)
        begin, end = [0] * len(shape), [0] * len(shape)
        begin[axis] = end[axis] = fixed
        for a, lo, hi in zip(running, starts, stops):
            begin[a], end[a] = int(lo) + 1, int(hi) + 1
        out.append((seg.patch, seg.kind, begin, end))
    return out


def mesh_zones(mesh, fields: list[dict[str, np.ndarray]] | None = None) -> list[Zone]:
    """A ``Zone`` per block of ``mesh``, with its cell ``fields`` (one dict per block)."""
    fields = fields or [{} for _ in mesh]
    return [Zone(f"Block{k + 1}", np.asarray(block.nodes), cell_fields, patch_ranges(block))
            for k, (block, cell_fields) in enumerate(zip(mesh, fields))]


def mesh_families(mesh) -> dict[str, str | None]:
    """Every patch name of ``mesh`` with its boundary condition."""
    out: dict[str, str | None] = {}
    for block in mesh:
        for _, seg in block.sides.boundaries():
            out.setdefault(seg.patch, seg.kind)
    return out
