//! zig build: the k-means library in zig-out/lib, as a baseline build and, for x86-64, one for each higher level.
const std = @import("std");

const Level = struct { name: []const u8, model: std.Target.Query.CpuModel };

const x86_64_levels: []const Level = &.{
    .{ .name = "x86_64_v3", .model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 } },
    .{ .name = "x86_64_v4", .model = .{ .explicit = &std.Target.x86.cpu.x86_64_v4 } },
};

pub fn build(b: *std.Build) void {
    const optimize = b.option(std.builtin.Optimize, "optimize", "default: fast") orelse .fast;
    var query = b.standardTargetOptionsQueryOnly(.{});
    addLibrary(b, &query, optimize, .{ .name = "baseline", .model = .baseline });
    if (b.resolveTargetQuery(query).result.cpu.arch == .x86_64) {
        for (x86_64_levels) |level| addLibrary(b, &query, optimize, level);
    }
}

fn addLibrary(b: *std.Build, query: *std.Target.Query, optimize: std.builtin.Optimize, level: Level) void {
    query.cpu_model = level.model;
    b.installArtifact(b.addLibrary(.{
        .linkage = .dynamic,
        .name = b.fmt("km_{s}", .{level.name}),
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = b.resolveTargetQuery(query.*),
            .optimize = optimize,
            .link_libc = true,
        }),
    }));
}
