"""Adapt two independent tile loops in Sushi's quantize.zig to a C ABI."""
from pathlib import Path


def enable_callback(text, codecs):
    from build import replace_region

    source = Path(__file__).with_name("batch.zig")
    (codecs / "batch.zig").write_bytes(source.read_bytes())
    text = 'const batch = @import("batch.zig");\n' + text
    # One global sample batch per scale, one output-tile batch per LDLQ block.
    # The LDLQ feedback across input rows must stay serial.
    for expr in ("tiles.len", "out_tiles"):
        workers = f"@min(pool_mod.cpuCount(), 8, {expr})"
        if text.count(workers) != 1:
            raise ValueError(f"Sushi worker count changed: {workers}")
        text = text.replace(workers, "1")
    text = replace_region(text,
        "        var j: usize = 0;\n        var out_i: usize = 0;",
        "\n    }\n};\n\n/// One global scale",
        """        batch.score(self.tiles, self.tile_stride, self.out_sse, self.g) catch |err| {
            self.err = err;
        };""")
    text = replace_region(text,
        "                for (self.tn_lo..self.tn_hi) |tn| {",
        "\n            }\n            if (i > 0) {",
        """                std.debug.assert(self.tn_lo == 0 and self.tn_hi == self.out_tiles);
                const packed_row = self.packed_out[tk * self.out_tiles * n ..][0 .. self.out_tiles * n];
                const rec_row = self.rec[(i + bi) * self.cols ..][0 .. 16 * self.cols];
                batch.row(comp, packed_row, rec_row, wcols) catch |err| {
                    self.err = err;
                    return;
                };""")
    return text
