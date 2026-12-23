//! One dense weight and its normalized Hessian -> Sushi's raw CPU PAIR1 pack.
const std = @import("std");
const trellis = @import("sushi_trellis");
const quant = @import("src/bento/codecs/quantize.zig");

fn readF32(io: std.Io, alloc: std.mem.Allocator, path: []const u8, count: usize) ![]f32 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const values = try alloc.alloc(f32, count);
    errdefer alloc.free(values);
    const bytes = std.mem.sliceAsBytes(values);
    if (try f.length(io) != bytes.len) return error.BadFileLength;
    if (try f.readPositionalAll(io, bytes, 0) != bytes.len) return error.ShortRead;
    for (values) |v| if (!std.math.isFinite(v)) return error.NonFiniteInput;
    return values;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 3 and std.mem.eql(u8, args[1], "--manifest")) {
        const stdin = std.mem.eql(u8, args[2], "-");
        const f = if (stdin) std.Io.File.stdin() else try std.Io.Dir.cwd().openFile(init.io, args[2], .{});
        defer if (!stdin) f.close(init.io);
        var buffer: [64 * 1024]u8 = undefined;
        var stream = f.readerStreaming(init.io, &buffer);
        while (try stream.interface.takeDelimiter('\n')) |line| {
            const text = std.mem.trimEnd(u8, line, "\r");
            if (text.len == 0) continue;
            var fields = std.mem.splitScalar(u8, text, '\t');
            var job: [8][]const u8 = undefined;
            job[0] = args[0];
            for (job[1..]) |*field| field.* = fields.next() orelse return error.MissingField;
            if (fields.next() != null) return error.ExtraField;
            try run(init.io, &job);
        }
        return;
    }
    try run(init.io, args);
}

fn run(io: std.Io, args: []const []const u8) !void {
    const alloc = std.heap.page_allocator;
    if (args.len < 6 or args.len > 8) {
        std.debug.print("Usage: W.bin H.bin packed.bin in out [seed=42] [name=expert]  OR  --manifest FILE|-\n", .{});
        return error.InvalidArguments;
    }
    const in = try std.fmt.parseInt(usize, args[4], 10);
    const out = try std.fmt.parseInt(usize, args[5], 10);
    if (in == 0 or out == 0 or in % 128 != 0 or out % 128 != 0) return error.InvalidGeometry;
    const seed = if (args.len > 6) try std.fmt.parseInt(u64, args[6], 10) else 42;
    const name = if (args.len > 7) args[7] else "expert";
    const w_raw = try readF32(io, alloc, args[1], try std.math.mul(usize, in, out));
    defer alloc.free(w_raw);
    const h = try readF32(io, alloc, args[2], try std.math.mul(usize, in, in));
    defer alloc.free(h);
    const w = try alloc.alloc(f32, w_raw.len);
    defer alloc.free(w);
    for (0..out) |o| for (0..in) |i| {
        w[i * out + o] = w_raw[o * in + i];
    };
    const dec = trellis.format.Decode{
        .codebook = .pair1,
        .window = .w16,
        .table = trellis.codebook_tables.indexOf("pair1-w16-v1"),
    };
    const start = std.Io.Timestamp.now(io, .awake);
    var q = try quant.quantizeNamed(alloc, w, h, in, out, seed, name, .{ .n = 36 }, dec, .auto);
    defer q.deinit(alloc);
    const elapsed = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMicroseconds();
    const output = try alloc.alloc(u16, q.packed_out.len + in + out);
    defer alloc.free(output);
    @memcpy(output[0..q.packed_out.len], q.packed_out);
    @memcpy(output[q.packed_out.len..][0..in], q.suh);
    @memcpy(output[q.packed_out.len + in ..], q.svh);
    for (output[q.packed_out.len..]) |bits| {
        if (!std.math.isFinite(@as(f16, @bitCast(bits)))) return error.NonFiniteScale;
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = std.mem.sliceAsBytes(output) });
    std.debug.print("in={d} out={d} n=36 g={d:.7} quant_ms={d} bytes={d} quant_us={d}\n",
        .{ in, out, q.g, @divTrunc(elapsed, 1000), 2 * output.len, elapsed });
}
