//! quantizeNamed passes null for the optional POSIX factorization pool.
//! CPU tile search uses std.Thread independently of this interface.
const std = @import("std");
pub const Pool = struct {
    pub fn run(_: *Pool, count: usize, ctx: anytype, comptime task: anytype) void {
        for (0..count) |i| task(ctx, i);
    }
};

pub fn cpuCount() usize {
    return std.Thread.getCpuCount() catch 1;
}
