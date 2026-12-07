//! zig build: the k-means library in zig-out/lib, as a baseline build and, for x86-64, one for each higher level.
//! The Python package loads them from there, see src/deeptime/clustering/_zig.py.
const std = @import("std");

const Level = struct { name: []const u8, model: std.Target.Query.CpuModel };

const x86_64_levels: []const Level = &.{
    .{ .name = "x86_64_v3", .model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 } },
    .{ .name = "x86_64_v4", .model = .{ .explicit = &std.Target.x86.cpu.x86_64_v4 } },
};

pub fn build(b: *std.Build) void {
    const options: Options = .{
        .optimize = b.option(std.builtin.Optimize, "optimize", "default: fast") orelse .fast,
        .strip = b.option(bool, "strip", "leave out debug information"),
    };
    var query = b.standardTargetOptionsQueryOnly(.{});
    addLibrary(b, &query, options, .{ .name = "baseline", .model = .baseline });
    if (b.resolveTargetQuery(query).result.cpu.arch == .x86_64) {
        for (x86_64_levels) |level| addLibrary(b, &query, options, level);
    }
}

const Options = struct { optimize: std.builtin.Optimize, strip: ?bool };

fn addLibrary(b: *std.Build, query: *std.Target.Query, options: Options, level: Level) void {
    query.cpu_model = level.model;
    const library = b.addLibrary(.{
        .linkage = .dynamic,
        .name = b.fmt("km_{s}", .{level.name}),
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = b.resolveTargetQuery(query.*),
            .optimize = options.optimize,
            .strip = options.strip,
            .link_libc = true,
        }),
    });
    // the library alone, in lib on Windows as well
    const install = b.addInstallArtifact(library, .{
        .dest_dir = .{ .override = .lib },
        .implib_dir = .disabled,
        .pdb_dir = .disabled,
    });
    b.getInstallStep().dependOn(&install.step);
}
