# -*- coding: utf-8 -*-
"""Minimal PCD reader/writer (ascii / binary / binary_compressed, xyz float32).

binary_compressed uses PCL's liblzf wrapper: the point-major buffer is stored
field-component-major (all x, then all y, then all z), then LZF-compressed.
"""
import struct

import numpy as np


def lzf_decompress(data, expected_size):
    out = bytearray(expected_size)
    ip, op, n = 0, 0, len(data)
    while ip < n:
        ctrl = data[ip]
        ip += 1
        if ctrl < 32:
            ctrl += 1
            if op + ctrl > expected_size or ip + ctrl > n:
                raise ValueError('lzf: literal overrun')
            out[op:op + ctrl] = data[ip:ip + ctrl]
            ip += ctrl
            op += ctrl
        else:
            length = ctrl >> 5
            if length == 7:
                length += data[ip]
                ip += 1
            ref = op - ((ctrl & 0x1F) << 8) - 1 - data[ip]
            ip += 1
            length += 2
            if ref < 0 or op + length > expected_size:
                raise ValueError('lzf: match overrun')
            for _ in range(length):
                out[op] = out[ref]
                op += 1
                ref += 1
    if op != expected_size:
        raise ValueError('lzf: size mismatch %d != %d' % (op, expected_size))
    return bytes(out)


def read_pcd(path):
    pts = _read_pcd_raw(path)
    return pts[np.isfinite(pts).all(axis=1)]


def _read_pcd_raw(path):
    header = {}
    with open(path, 'rb') as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError('unexpected EOF in header: %s' % path)
            text = line.decode('ascii', errors='ignore').strip()
            if not text or text.startswith('#'):
                continue
            parts = text.split()
            header[parts[0]] = parts[1:]
            if parts[0] == 'DATA':
                break
        if header['DATA'][0] == 'ascii':
            pts = np.loadtxt(f, dtype=np.float32)
            return pts.reshape(-1, len(header['FIELDS']))
        fields = header['FIELDS']
        sizes = [int(s) for s in header['SIZE']]
        types = header['TYPE']
        counts = [int(c) for c in header['COUNT']]
        npoints = int(header['POINTS'][0])
        if header['DATA'][0] == 'binary':
            blob = f.read(npoints * sum(s * c for s, c in zip(sizes, counts)))
            return np.frombuffer(blob, dtype=np.float32).reshape(npoints, -1)[:, :3]
        if header['DATA'][0] != 'binary_compressed':
            raise ValueError('unsupported DATA mode: %s' % header['DATA'][0])
        compressed_size, uncompressed_size = struct.unpack('<II', f.read(8))
        raw = lzf_decompress(f.read(compressed_size), uncompressed_size)
        # flattened per-component blocks: component order follows FIELDS x COUNT
        comp_types = []
        for t, c in zip(types, counts):
            comp_types.extend([t] * c)
        comp_sizes = []
        for s, c in zip(sizes, counts):
            comp_sizes.extend([s] * c)
        if not all(t == 'F' and s == 4 for t, s in zip(comp_types, comp_sizes)):
            raise ValueError('only float32 fields supported')
        offsets = np.cumsum([0] + [npoints * 4] * len(comp_sizes))
        pts = np.empty((npoints, len(comp_sizes)), dtype=np.float32)
        for c in range(len(comp_sizes)):
            pts[:, c] = np.frombuffer(raw, dtype=np.float32, count=npoints,
                                      offset=offsets[c])
        return pts[:, :3]


def write_pcd(path, pts):
    pts = np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 3)
    with open(path, 'wb') as f:
        f.write((u'# .PCD v0.7 - Point Cloud Data file format\n'
                 u'VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
                 u'WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n'
                 % (pts.shape[0], pts.shape[0])).encode('ascii'))
        f.write(pts.tobytes())


def voxel_downsample(pts, voxel):
    """Deterministic centroid per occupied voxel (voxel in the same units as pts)."""
    keys = np.floor(pts / voxel).astype(np.int64)
    # use unique on the full key tuple to avoid hash collisions
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    n_cells = first_idx.shape[0]
    sums = np.zeros((n_cells, 3), dtype=np.float64)
    np.add.at(sums, inverse, pts.astype(np.float64))
    counts = np.bincount(inverse, minlength=n_cells).astype(np.float64)[:, None]
    return (sums / counts).astype(np.float32)
