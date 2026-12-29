using DualLlmPortal;
using static DualLlmPortal.Tests.Fixtures;

namespace DualLlmPortal.Tests;

/// <summary>What /control/state and the log say about a launch. The DeepSeek Harness plugin shows it as it is.</summary>
public class LaunchReportTests
{
    private static readonly GgufMetadata Dense = SyntheticGguf.Read(new() { ["llama.context_length"] = 4096u });

    private static LaunchReport Report(PortalConfig config, LaunchPlan plan, GgufMetadata model,
                                       string? draft = null, int? moeCacheMib = null)
        => LaunchReport.For(config, plan,
            new LaunchExtras(plan.Optimizations, config.LlamaServer, model, null, draft,
                             draft == null ? null : SyntheticGguf.Assistant(), 0, 0),
            moeCacheMib);

    [Fact]
    public void A_launch_that_left_devices_out_names_the_ones_it_uses()
    {
        var config = TwoMachines();
        var plan = LaunchPlan.Build(config, Select("localGpu", "gpuA", "gpuB")).SmallerPlans()[0];

        var report = Report(config, plan, Dense);

        Assert.True(report.OptimizationsEnabled);
        Assert.Equal(new[] { "localGpu" }, report.EffectiveDevices);
        Assert.Equal(new[] { "2 devices not needed", "q8_0/q4_0 KV cache", "ngram-mod" }, report.ActiveOptimizations);
        Assert.Equal("Local GPU only · 2 devices not needed · q8_0/q4_0 KV cache · ngram-mod", report.Summary);
    }

    [Fact]
    public void A_split_launch_reports_its_worker_and_local_launch_reports_mtp()
    {
        var config = TwoMachines();
        var splitPlan = LaunchPlan.Build(config, Select("localGpu", "gpuA", "gpuB"));
        var localPlan = LaunchPlan.Build(config, Select("localGpu"));

        // Over RPC, draft-mtp is suppressed by the safety gate (crashes ggml-rpc); local GPU uses built-in MTP.
        Assert.Equal(new[] { "one RPC worker per machine", "q8_0/q4_0 KV cache", "ngram-mod" },
                     LaunchReport.For(config, splitPlan,
                         new LaunchExtras(splitPlan.Optimizations, config.LlamaServer, Dense, null, "d.gguf",
                                          SyntheticGguf.Assistant(), 0, 0).ForLaunch(splitPlan, null), null).ActiveOptimizations);
        Assert.Equal(new[] { "q8_0/q4_0 KV cache", "built-in MTP" },
                     LaunchReport.For(config, localPlan,
                         new LaunchExtras(localPlan.Optimizations, config.LlamaServer, SyntheticGguf.WithPredictionHead(), null, null,
                                          null, 0, 0).ForLaunch(localPlan, null), null).ActiveOptimizations);
    }

    [Fact]
    public void An_expert_cache_puts_local_ram_among_the_devices()
    {
        var config = TwoMachines();
        var report = Report(config, LaunchPlan.Build(config, Select("localGpu")), Dense, moeCacheMib: 4096);

        Assert.Equal(new[] { "localGpu", "localRam" }, report.EffectiveDevices);
        Assert.Contains("MoE cache 4096 MiB", report.ActiveOptimizations);
    }

    [Fact]
    public void A_raw_launch_reports_no_optimizations()
    {
        var config = RawTwoMachines();
        var report = Report(config, LaunchPlan.Build(config, Select("localGpu", "gpuA")), SyntheticGguf.WithPredictionHead());

        Assert.False(report.OptimizationsEnabled);
        Assert.Empty(report.ActiveOptimizations);
        Assert.Equal(new[] { "localGpu", "gpuA" }, report.EffectiveDevices);
        Assert.Equal("Local GPU + Worker GPU A · raw mode", report.Summary);
    }

    [Fact]
    public void Automatic_multi_gpu_expert_offload_lists_local_ram_and_layer_count()
    {
        var config = TwoMachines();
        var plan = LaunchPlan.Build(config, Select("localGpu", "gpuA", "gpuB"));
        var report = LaunchReport.For(config, plan,
            new LaunchExtras(plan.Optimizations, config.LlamaServer, Dense, null, null, null, 0, 0).ForLaunch(plan, null),
            moeCacheMib: null, autoLocalExpertLayers: 6);

        Assert.Equal(new[] { "localGpu", "gpuA", "gpuB", "localRam" }, report.EffectiveDevices);
        Assert.Contains("6 expert layers in RAM", report.ActiveOptimizations);
    }

    [Fact]
    public void The_setup_page_caption_follows_the_config()
    {
        Assert.Contains("speculative decoding", LaunchReport.Preview(OptimizationSettings.Resolve(new LlamaServerConfig())));
        Assert.StartsWith("Off", LaunchReport.Preview(OptimizationSettings.Resolve(new LlamaServerConfig(), new(Enabled: false))));
    }
}
