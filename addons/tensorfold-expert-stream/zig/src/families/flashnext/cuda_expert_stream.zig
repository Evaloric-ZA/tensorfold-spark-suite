//! Opt-in, layer-major NVFP4 expert residency for one CUDA rank.
//!
//! Dense operators stay loaded through the normal TensorFold path. Only the
//! decoder's routed and shared MoE projections are deferred. Each layer is
//! loaded by the existing `mixed.load` implementation, so its published NVFP4
//! codes, scales, packing and kernels are unchanged. Eviction synchronizes the
//! compute stream before device buffers are released.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const mixed = @import("cuda_mixed_experts.zig");
const environment = @import("sys").environment;

pub fn parseRequested(value: ?[]const u8) !bool {
    return environment.value(bool, "TF_FLASHNEXT_STREAM_EXPERTS", value, false);
}

pub fn requested() !bool {
    return environment.read(bool, "TF_FLASHNEXT_STREAM_EXPERTS", false);
}

/// The decoder layer named by either accepted safetensors prefix, excluding MTP.
pub fn decoderLayer(name: []const u8) ?usize {
    if (std.mem.startsWith(u8, name, "mtp.") or std.mem.startsWith(u8, name, "language_model.mtp.")) return null;
    const prefixes = [_][]const u8{ "model.language_model.layers.", "language_model.model.layers." };
    for (prefixes) |prefix| {
        if (!std.mem.startsWith(u8, name, prefix)) continue;
        const rest = name[prefix.len..];
        const end = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        return std.fmt.parseInt(usize, rest[0..end], 10) catch null;
    }
    return null;
}

/// MoE payloads deferred by the layer cache. Router and shared-gate tensors
/// remain resident because routing happens before the expert layer is needed.
pub fn streamedMoe(name: []const u8) bool {
    if (decoderLayer(name) == null) return false;
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null or
        std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null;
}

pub const NativeLoader = struct {
    pub fn sync(compute: *cuda.Stream) !void {
        try compute.synchronize();
    }

    pub fn free(owned: *mixed.Owned) void {
        owned.free();
    }

    pub fn load(
        gpa: std.mem.Allocator,
        driver: *cuda.Driver,
        store: *wt.Store,
        prefix: []const u8,
        world: usize,
        rank: usize,
        split: bool,
        expected_shared: usize,
    ) !mixed.Owned {
        var owned = try mixed.load(gpa, driver, store, prefix, world, rank, split);
        errdefer owned.free();
        if (owned.shared_width != expected_shared) return error.UnexpectedTensor;
        return owned;
    }
};

pub fn Cache(comptime Loader: type) type {
    return struct {
        const Self = @This();

        gpa: std.mem.Allocator,
        driver: *cuda.Driver,
        compute: *cuda.Stream,
        store: *wt.Store,
        layers: []load.Layer,
        world: usize,
        rank: usize,
        split: bool,
        expected_shared: usize,
        current: ?usize = null,
        loads: u64 = 0,
        evictions: u64 = 0,

        fn evict(self: *Self) void {
            const old = self.current orelse return;
            if (self.layers[old].native_experts) |*owned| Loader.free(owned);
            self.layers[old].native_experts = null;
            self.current = null;
            self.evictions += 1;
        }

        pub fn ensure(self: *Self, layer: usize) !void {
            if (layer >= self.layers.len) return error.InvalidLayer;
            if (self.current == layer and self.layers[layer].native_experts != null) return;
            if (self.current != null) try Loader.sync(self.compute);
            self.evict();
            var buf: [96]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.mlp", .{layer});
            const owned = try Loader.load(
                self.gpa,
                self.driver,
                self.store,
                prefix,
                self.world,
                self.rank,
                self.split,
                self.expected_shared,
            );
            self.layers[layer].native_experts = owned;
            self.current = layer;
            self.loads += 1;
        }

        pub fn deinit(self: *Self) void {
            if (self.current != null) Loader.sync(self.compute) catch {};
            self.evict();
            self.store.dropStaging();
        }
    };
}

pub const NativeCache = Cache(NativeLoader);

const FakeLoader = struct {
    var loads: usize = 0;
    var frees: usize = 0;
    var syncs: usize = 0;
    var fail_load: bool = false;

    fn reset() void {
        loads = 0;
        frees = 0;
        syncs = 0;
        fail_load = false;
    }

    pub fn sync(compute: *cuda.Stream) !void {
        _ = compute;
        syncs += 1;
    }

    pub fn free(owned: *mixed.Owned) void {
        _ = owned;
        frees += 1;
    }

    pub fn load(
        gpa: std.mem.Allocator,
        driver: *cuda.Driver,
        store: *wt.Store,
        prefix: []const u8,
        world: usize,
        rank: usize,
        split: bool,
        expected_shared: usize,
    ) !mixed.Owned {
        _ = gpa;
        _ = driver;
        _ = store;
        _ = prefix;
        _ = split;
        if (fail_load) return error.FakeLoadFailed;
        loads += 1;
        return .{
            .experts = undefined,
            .shared = undefined,
            .rank = rank,
            .world = world,
            .shared_width = expected_shared,
        };
    }
};

fn fakeCache(layers: []load.Layer, driver: *cuda.Driver, compute: *cuda.Stream, store: *wt.Store) Cache(FakeLoader) {
    return .{
        .gpa = std.testing.allocator,
        .driver = driver,
        .compute = compute,
        .store = store,
        .layers = layers,
        .world = 1,
        .rank = 0,
        .split = false,
        .expected_shared = 640,
    };
}

test "one-layer cache reuses a hit and synchronizes before every eviction" {
    FakeLoader.reset();
    var driver: cuda.Driver = undefined;
    var compute: cuda.Stream = undefined;
    var store: wt.Store = undefined;
    var layers: [2]load.Layer = undefined;
    for (&layers) |*layer| layer.native_experts = null;
    var cache = fakeCache(&layers, &driver, &compute, &store);
    try cache.ensure(0);
    try cache.ensure(0);
    try std.testing.expectEqual(@as(usize, 1), FakeLoader.loads);
    try std.testing.expectEqual(@as(usize, 0), FakeLoader.frees);
    try cache.ensure(1);
    try std.testing.expectEqual(@as(usize, 2), FakeLoader.loads);
    try std.testing.expectEqual(@as(usize, 1), FakeLoader.frees);
    try std.testing.expectEqual(@as(usize, 1), FakeLoader.syncs);
    try std.testing.expect(layers[0].native_experts == null);
    try std.testing.expect(layers[1].native_experts != null);
    cache.deinit();
    try std.testing.expectEqual(@as(usize, 2), FakeLoader.frees);
    try std.testing.expectEqual(@as(usize, 2), FakeLoader.syncs);
    try std.testing.expect(layers[1].native_experts == null);
}

test "a failed replacement leaves no stale layer or double free" {
    FakeLoader.reset();
    var driver: cuda.Driver = undefined;
    var compute: cuda.Stream = undefined;
    var store: wt.Store = undefined;
    var layers: [2]load.Layer = undefined;
    for (&layers) |*layer| layer.native_experts = null;
    var cache = fakeCache(&layers, &driver, &compute, &store);
    try cache.ensure(0);
    FakeLoader.fail_load = true;
    try std.testing.expectError(error.FakeLoadFailed, cache.ensure(1));
    try std.testing.expect(cache.current == null);
    try std.testing.expect(layers[0].native_experts == null);
    try std.testing.expect(layers[1].native_experts == null);
    cache.deinit();
    try std.testing.expectEqual(@as(usize, 1), FakeLoader.frees);
}

test "stream option and decoder tensor classification are fail closed" {
    try std.testing.expect(!(try parseRequested(null)));
    try std.testing.expect(try parseRequested("1"));
    try std.testing.expect(!(try parseRequested("0")));
    try std.testing.expectError(error.InvalidEnvironment, parseRequested("maybe"));
    try std.testing.expectEqual(@as(?usize, 7), decoderLayer("model.language_model.layers.7.mlp.experts.0.gate_proj.weight"));
    try std.testing.expectEqual(@as(?usize, 7), decoderLayer("language_model.model.layers.7.mlp.shared_expert.down_proj.weight"));
    try std.testing.expect(decoderLayer("mtp.layers.0.mlp.experts.0.gate_proj.weight") == null);
    try std.testing.expect(streamedMoe("model.language_model.layers.7.mlp.experts.0.gate_proj.weight"));
    try std.testing.expect(streamedMoe("model.language_model.layers.7.mlp.shared_expert.down_proj.weight"));
    try std.testing.expect(!streamedMoe("model.language_model.layers.7.mlp.gate.weight"));
    try std.testing.expect(!streamedMoe("model.language_model.layers.7.mlp.shared_expert_gate.weight"));
}
