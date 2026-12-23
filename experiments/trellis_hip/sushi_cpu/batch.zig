//! Each batch contains ordinary row-major tiles, before tensorCorePerm.
const std = @import("std");
const alloc = std.heap.page_allocator;
const words = 36;
const Tile = [256]f32;

extern fn sushi_tiles(input: [*]const f32, packed_out: [*]u16, rec: [*]f32, count: u32) callconv(.c) i32;

fn call(input: []const Tile, packed_out: []u16, rec: []Tile) !void {
    if (input.len != rec.len or input.len * words != packed_out.len or input.len == 0)
        return error.InvalidBatch;
    const rc = sushi_tiles(&input[0], packed_out.ptr, &rec[0], @intCast(input.len));
    if (rc != 0) return error.TileSearchFailed;
}

pub fn score(tiles: []const Tile, stride: usize, out_sse: []f64, g: f32) !void {
    const count = out_sse.len;
    const scaled = try alloc.alloc(Tile, count);
    defer alloc.free(scaled);
    const recon = try alloc.alloc(Tile, count);
    defer alloc.free(recon);
    const codes = try alloc.alloc(u16, words * count);
    defer alloc.free(codes);
    for (scaled, 0..) |*dst, i| {
        for (dst, tiles[i * stride]) |*o, v| o.* = v * g;
    }
    try call(scaled, codes, recon);
    for (out_sse, 0..) |*mse, i| {
        var sse: f64 = 0;
        for (recon[i], tiles[i * stride]) |r, v| {
            const d = r / g - v;
            sse += @as(f64, d * d);
        }
        mse.* = sse;
    }
}

pub fn row(comp: []const f32, packed_out: []u16, rec: []f32, cols: usize) !void {
    const tiles = try alloc.alloc(Tile, cols / 16);
    defer alloc.free(tiles);
    const recon = try alloc.alloc(Tile, tiles.len);
    defer alloc.free(recon);
    for (tiles, 0..) |*tile, tn| {
        for (0..16) |r| @memcpy(tile[r * 16 ..][0..16], comp[r * cols + tn * 16 ..][0..16]);
    }
    try call(tiles, packed_out, recon);
    for (recon, 0..) |tile, tn| {
        for (0..16) |r| @memcpy(rec[r * cols + tn * 16 ..][0..16], tile[r * 16 ..][0..16]);
    }
}
