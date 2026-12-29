using DualLlmPortal;

namespace DualLlmPortal.Tests;

public class ContextEstimatorTests
{
    private static EstimatorDevice Gpu(string name, double free, double reserved = 0, double reservedPerToken = 0)
        => new() { Name = name, Label = name, FreeMib = free, MarginMib = 500, ReservedMib = reserved, ReservedMibPerToken = reservedPerToken };

    private static Dictionary<string, double> Used(params (string Name, double Mib)[] devices)
        => devices.ToDictionary(d => d.Name, d => d.Mib);

    // Both probes are taken at fixed sizes, 4096 and 65536 tokens: 61440 apart.
    private static readonly Dictionary<string, double> Low = Used(("CUDA0", 4096));
    private static readonly Dictionary<string, double> High = Used(("CUDA0", 65536));

    [Fact]
    public void The_largest_context_solves_from_two_probes()
    {
        // One MiB per token and nothing fixed.
        var estimate = ContextEstimator.Solve(new[] { Gpu("CUDA0", 10500) }, Low, High);

        Assert.Equal(10000, estimate.MaxContext);
        Assert.Equal("CUDA0", estimate.LimitingDevice);
        Assert.Equal(1024, estimate.KibPerToken, 6);
    }

    [Fact]
    public void Reserved_memory_shrinks_the_context()
    {
        Assert.Equal(8000, ContextEstimator.Solve(new[] { Gpu("CUDA0", 10500, reserved: 2000) }, Low, High).MaxContext);
        Assert.Equal(5000, ContextEstimator.Solve(new[] { Gpu("CUDA0", 10500, reservedPerToken: 1) }, Low, High).MaxContext);
    }

    [Fact]
    public void The_tightest_card_decides_and_unused_or_unread_ones_do_not()
    {
        var devices = new[] { Gpu("CUDA0", 10500), Gpu("RPC0", 4500), Gpu("RPC1", -1), Gpu("RPC2", 600) };
        var low = Used(("CUDA0", 4096), ("RPC0", 4096), ("RPC1", 4096));
        var high = Used(("CUDA0", 65536), ("RPC0", 65536), ("RPC1", 65536));

        var estimate = ContextEstimator.Solve(devices, low, high);

        Assert.Equal(4000, estimate.MaxContext);
        Assert.Equal("RPC0", estimate.LimitingDevice);
    }

    [Fact]
    public void A_launch_fits_only_when_every_card_has_room_left()
    {
        var devices = new[] { Gpu("CUDA0", 10000, reserved: 500, reservedPerToken: 0.1), Gpu("RPC0", 8000) };

        var fits = ContextEstimator.Compare(devices, Used(("CUDA0", 8000), ("RPC0", 7000)), contextSize: 5000);
        Assert.True(fits.Fits);
        Assert.Equal(10000 - 500 - 500 - 500 - 8000, fits.SpareMib["CUDA0"], 6);

        Assert.False(ContextEstimator.Compare(devices, Used(("CUDA0", 8000), ("RPC0", 7000)), contextSize: 15000).Fits);
        Assert.False(ContextEstimator.Compare(devices, Used(("CUDA0", 1000), ("RPC0", 7600)), contextSize: 5000).Fits);
    }

    [Fact]
    public void A_card_that_could_not_be_read_never_counts_as_fitting()
    {
        Assert.False(ContextEstimator.Compare(new[] { Gpu("CUDA0", -1) }, Used(("CUDA0", 1)), 4096).Fits);
        Assert.False(FitCheck.Unknown.Fits);
    }

    [Theory]
    [InlineData(5000, null, 4992)]     // whole multiples of 64 MiB
    [InlineData(900, null, null)]      // too small to beat llama.cpp's own placement
    [InlineData(-10, null, null)]
    public void The_expert_cache_takes_what_one_card_has_left(double spare, string? split, int? expected)
    {
        var check = new FitCheck(spare >= 0, new Dictionary<string, double> { ["CUDA0"] = spare });

        Assert.Equal(expected, ContextEstimator.SizeMoeCache(check, split));
    }

    [Fact]
    public void Across_cards_the_expert_cache_stops_at_the_first_full_one()
    {
        var check = new FitCheck(true, new Dictionary<string, double> { ["CUDA0"] = 6000, ["CUDA1"] = 1600 });

        // Split 3:1, so 1600 MiB on the second card belongs to a cache of 6400 in all.
        Assert.Equal(6400, ContextEstimator.SizeMoeCache(check, "3,1"));
        Assert.Null(ContextEstimator.SizeMoeCache(check, "1"));
    }

    [Fact]
    public void Room_kept_for_an_expert_cache_is_divided_like_the_tensor_split()
    {
        var one = new[] { Gpu("CUDA0", 10500) };
        ContextEstimator.ReserveMoeCache(one, 4000);
        Assert.Equal(6000, ContextEstimator.Solve(one, Low, High).MaxContext);

        var two = new[] { Gpu("CUDA0", 6500), Gpu("CUDA1", 2500) };   // 6000 and 2000 usable
        ContextEstimator.ReserveMoeCache(two, 4000);
        Assert.Equal(new[] { 3000.0, 1000.0 }, two.Select(d => d.ReservedMib));

        var unread = new[] { Gpu("CUDA0", -1) };
        ContextEstimator.ReserveMoeCache(unread, 4000);
        Assert.Equal(0, unread[0].ReservedMib);
    }

    [Fact]
    public void The_tensor_split_respects_margins_and_reservations()
    {
        Assert.Equal("7500,6988", ContextEstimator.TensorSplitFor(new[] { Gpu("CUDA0", 9000, reserved: 1000), Gpu("RPC0", 8000) }));
        Assert.Equal("7500,6500", ContextEstimator.TensorSplitFor(new[] { Gpu("CUDA0", 9000, reserved: 1000), Gpu("RPC0", 8000) }, lastGpuReserveMib: 1000));
    }

    [Fact]
    public void Last_gpu_split_reserve_scales_with_vocab_and_ubatch()
    {
        var llama = new LlamaServerConfig();
        var opt = OptimizationSettings.Resolve(llama, new OptimizationOverrides(Enabled: true));
        var raw = OptimizationSettings.Resolve(llama, new OptimizationOverrides(Enabled: false));

        var fallback = new LaunchExtras(opt, llama, model: null, mmprojPath: null, draftPath: null, draft: null, mmprojMib: 0, draftMib: 0);
        Assert.Equal(LaunchPlan.DefaultLastGpuReserveMib, fallback.LastGpuSplitReserveMib);

        var largeVocab = SyntheticGguf.Read(new()
        {
            ["qwen35.context_length"] = 262144u,
            ["qwen35.block_count"] = 65u,
            ["qwen35.embedding_length"] = 5120u,
            ["qwen35.vocab_size"] = 248320u,
        }, "qwen35");

        var optExtras = new LaunchExtras(opt, llama, largeVocab, mmprojPath: null, draftPath: null, draft: null, mmprojMib: 0, draftMib: 0);
        var rawExtras = new LaunchExtras(raw, llama, largeVocab, mmprojPath: null, draftPath: null, draft: null, mmprojMib: 0, draftMib: 0);

        Assert.True(optExtras.LastGpuSplitReserveMib > rawExtras.LastGpuSplitReserveMib);
        Assert.True(optExtras.LastGpuSplitReserveMib > 1000);
    }

    [Fact]
    public void Local_moe_cache_fallback_is_kept_when_multi_gpu_fit_is_smaller_or_fails()
    {
        var localCached = new ContextEstimate { MaxContext = 58000, LimitingDevice = "RTX 5070", KibPerToken = 10.8 };
        var tinyMultiGpu = new ContextEstimate { MaxContext = 7424, LimitingDevice = "RTX 5070", KibPerToken = 12.8 };
        var largerMultiGpu = new ContextEstimate { MaxContext = 98304, LimitingDevice = "RTX 3070", KibPerToken = 12.8 };
        var failedMultiGpu = new ContextEstimate { Error = "worker failed" };

        Assert.True(ContextEstimator.ShouldKeepLocalMoeFallback(tinyMultiGpu, localCached));
        Assert.True(ContextEstimator.ShouldKeepLocalMoeFallback(failedMultiGpu, localCached));
        Assert.True(ContextEstimator.ShouldKeepLocalMoeFallback(null, localCached));
        Assert.False(ContextEstimator.ShouldKeepLocalMoeFallback(largerMultiGpu, localCached));
        Assert.False(ContextEstimator.ShouldKeepLocalMoeFallback(tinyMultiGpu, null));
    }

    [Fact]
    public void High_context_cushion_trims_extrapolation_above_64k_without_dropping_below_it()
    {
        Assert.Equal(32768, ContextEstimator.ApplyHighContextCushion(new ContextEstimate { MaxContext = 32768 }).MaxContext);
        Assert.Equal(65536, ContextEstimator.ApplyHighContextCushion(new ContextEstimate { MaxContext = 66000 }).MaxContext);
        var cushioned = ContextEstimator.ApplyHighContextCushion(new ContextEstimate
        {
            MaxContext = 100000,
            LimitingDevice = "RTX 5070",
            KibPerToken = 12.5,
            HostMib = 15100,
            GpuModelMib = 16400,
        });
        Assert.Equal(95000, cushioned.MaxContext);
        Assert.Equal(15100, cushioned.HostMib);
        Assert.Equal(16400, cushioned.GpuModelMib);
    }

    [Fact]
    public void Host_ram_guard_rejects_offloads_that_would_page_physical_ram()
    {
        const double ram32GiB = 32768;
        Assert.True(ContextEstimator.FitsInPhysicalRam(15000, ram32GiB));
        Assert.True(ContextEstimator.FitsInPhysicalRam(24000, ram32GiB));
        Assert.False(ContextEstimator.FitsInPhysicalRam(32300, ram32GiB));
        Assert.True(ContextEstimator.FitsInPhysicalRam(32300, 0));   // unknown RAM does not block
    }

    [Fact]
    public void Rebalance_weights_shifts_layers_off_overflowing_gpus_onto_spare_cards()
    {
        var devices = new[] { Gpu("CUDA0", 10000), Gpu("RPC0", 8000), Gpu("RPC1", 8000) };
        var start = new[] { 13800.0, 7200.0, 6800.0 };
        var spare = new Dictionary<string, double> { ["CUDA0"] = 888, ["RPC0"] = -300, ["RPC1"] = 1357 };

        var next = ContextEstimator.RebalanceWeights(devices, start, spare, minStepMib: 320);

        Assert.True(next[0] > start[0]);
        Assert.Equal(7200 - 320, next[1]);
        Assert.True(next[2] > start[2]);
        Assert.Equal("14466,6880,7818", ContextEstimator.FormatWeights(devices, next));
    }
}
