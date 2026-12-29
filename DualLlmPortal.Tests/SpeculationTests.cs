using DualLlmPortal;
using static DualLlmPortal.Tests.Fixtures;

namespace DualLlmPortal.Tests;

public class SpeculationTests
{
    private static readonly GgufMetadata Plain = SyntheticGguf.Read(new()
    {
        ["llama.context_length"] = 32768u, ["llama.embedding_length"] = 2816u,
    });

    private static readonly GgufMetadata WithHead = SyntheticGguf.WithPredictionHead();
    private static readonly GgufMetadata Assistant = SyntheticGguf.Assistant();

    private static OptimizationSettings Settings(string mode = "auto", bool enabled = true)
        => OptimizationSettings.Resolve(new LlamaServerConfig
        {
            Optimizations = new OptimizationsConfig { Enabled = enabled, SpeculativeMode = mode },
        });

    private static string? Resolve(string mode, GgufMetadata model, GgufMetadata? draft = null, string extra = "")
        => Speculation.Resolve(Settings(mode), model, draft != null, draft, extra);

    [Fact]
    public void Automatic_mode_prefers_a_draft_then_the_built_in_head_then_ngrams()
    {
        Assert.Equal("draft-mtp", Resolve("auto", Plain, Assistant));
        Assert.Equal("draft-mtp", Resolve("auto", WithHead));
        Assert.Equal("ngram-mod", Resolve("auto", Plain));
    }

    [Fact]
    public void A_draft_that_comes_with_the_launch_replaces_the_built_in_head()
        => Assert.Equal("draft-simple", Resolve("auto", WithHead, Plain));

    [Fact]
    public void A_head_that_is_missing_or_that_llama_cannot_run_is_not_asked_for()
    {
        Assert.Equal("ngram-mod", Resolve("auto", SyntheticGguf.WithPredictionHead(tensorsPresent: false)));
        Assert.Equal("ngram-mod", Resolve("auto", SyntheticGguf.WithPredictionHead("glm4")));
    }

    [Fact]
    public void Raw_mode_drafts_only_with_a_draft_model()
    {
        var raw = Settings(enabled: false);

        Assert.Null(Speculation.Resolve(raw, WithHead, hasDraft: false, draft: null));
        Assert.Equal("draft-mtp", Speculation.Resolve(raw, Plain, hasDraft: true, Assistant));
    }

    [Fact]
    public void Off_turns_everything_off_except_a_draft_that_was_asked_for()
    {
        Assert.Null(Resolve("off", WithHead));
        Assert.Equal("draft-mtp", Resolve("off", Plain, Assistant));
    }

    [Fact]
    public void Named_types_are_kept_where_the_model_can_use_them()
    {
        Assert.Equal("ngram-mod,draft-mtp", Resolve("ngram-mod, draft-mtp", WithHead));
        Assert.Equal("ngram-mod", Resolve("ngram-mod,draft-mtp", Plain));
        Assert.Null(Resolve("draft-mtp", Plain));
        Assert.Equal("ngram-cache,draft-mtp", Resolve("ngram-cache", Plain, Assistant));
    }

    [Fact]
    public void A_spec_type_in_the_users_own_arguments_is_left_alone()
        => Assert.Null(Resolve("auto", Plain, extra: "--spec-type ngram-cache"));

    [Theory]
    [InlineData("eagle3", "draft-eagle3")]
    [InlineData("dflash", "draft-dflash")]
    [InlineData("gemma4-assistant", "draft-mtp")]
    [InlineData("some-mtp-model", "draft-mtp")]
    [InlineData("llama", "draft-simple")]
    public void The_draft_type_follows_from_its_architecture(string architecture, string expected)
    {
        var draft = SyntheticGguf.Read(new() { [$"{architecture}.context_length"] = 4096u }, architecture);

        Assert.Equal(expected, Speculation.InferDraftType(draft));
        Assert.Equal(expected != "draft-simple", Speculation.IsDraftOnly(draft));
    }

    [Fact]
    public void A_model_with_its_own_head_is_still_a_chat_model()
        => Assert.False(Speculation.IsDraftOnly(WithHead));

    [Theory]
    [InlineData("auto", null)]
    [InlineData("OFF", null)]
    [InlineData("ngram-mod,draft-mtp", null)]
    [InlineData("ngram-modd", "ngram-modd")]
    [InlineData("", "is not a speculation type")]
    [InlineData("ngram-mod --port 1", "is not a speculation type")]   // it ends up on a command line
    public void Only_known_types_are_accepted(string mode, string? expectedInMessage)
    {
        var problem = Speculation.CheckMode(mode);

        if (expectedInMessage == null) Assert.Null(problem);
        else Assert.Contains(expectedInMessage, problem);
    }

    [Fact]
    public void A_draft_has_to_match_the_width_of_its_model()
    {
        Assert.Null(Speculation.CheckDraft(Plain, Assistant, optimized: true));
        Assert.Contains("2816", Speculation.CheckDraft(WithHead, Assistant, optimized: true));
    }

    [Fact]
    public void An_ordinary_model_may_draft_only_with_optimizations()
    {
        Assert.Null(Speculation.CheckDraft(WithHead, Plain, optimized: true));
        Assert.NotNull(Speculation.CheckDraft(WithHead, Plain, optimized: false));
        Assert.NotNull(Speculation.CheckDraft(Plain, draft: null, optimized: true));
    }

    [Fact]
    public void Mtp_is_suppressed_over_rpc_and_under_moe_cache_and_ngram_is_suppressed_on_recurrent_models()
    {
        var auto = Settings("auto");
        var gemma = SyntheticGguf.Read(new() { ["gemma4.context_length"] = 32768u, ["gemma4.embedding_length"] = 2816u }, "gemma4");
        var qwen35 = SyntheticGguf.WithPredictionHead("qwen35");

        // Local dense Qwen3.5 gets built-in draft-mtp.
        Assert.Equal("draft-mtp", Speculation.Resolve(auto, qwen35, false, null, "", usesRemote: false, usesMoeCache: false));
        // Over RPC, Qwen3.5 skips both draft-mtp (crashes ggml-rpc) and ngram-mod (DeltaNet rollback regression).
        Assert.Null(Speculation.Resolve(auto, qwen35, false, null, "", usesRemote: true, usesMoeCache: false));
        // Under MoE cache, Qwen3.5 also skips both; pure-attention Gemma4 skips draft-mtp and keeps ngram-mod.
        Assert.Null(Speculation.Resolve(auto, qwen35, false, null, "", usesRemote: false, usesMoeCache: true));
        Assert.Equal("ngram-mod", Speculation.Resolve(auto, gemma, true, Assistant, "", usesRemote: true, usesMoeCache: false));
        Assert.Equal("ngram-mod", Speculation.Resolve(auto, gemma, true, Assistant, "", usesRemote: false, usesMoeCache: true));

        // ForLaunch drops the external assistant draft path over RPC so llama-server never loads it.
        var rpcPlan = LaunchPlan.Build(TwoMachines(), Select("localGpu", "gpuA", "gpuB"));
        var extras = new LaunchExtras(rpcPlan.Optimizations, TwoMachines().LlamaServer, gemma, null, "mtp.gguf", Assistant, 0, 800)
            .ForLaunch(rpcPlan, moeCacheMib: null);
        Assert.Null(extras.DraftPath);
        Assert.Equal("ngram-mod", extras.SpecTypes);
    }

    // ------------------------------------------------------------------ memory kept free for the extras

    private const double Mib = 1024 * 1024;

    private static List<EstimatorDevice> Reserve(PortalConfig config, GgufMetadata model, string? draftPath = null,
                                                 GgufMetadata? draft = null, double mmprojMib = 0, double draftMib = 0,
                                                 params string[] ids)
    {
        var plan = LaunchPlan.Build(config, Select(ids.Length > 0 ? ids : new[] { "localGpu", "gpuA", "gpuB" }));
        return new LaunchExtras(plan.Optimizations, config.LlamaServer, model, mmprojMib > 0 ? "p.gguf" : null,
                                draftPath, draft, mmprojMib, draftMib).DevicesOf(plan);
    }

    [Fact]
    public void A_projector_and_a_draft_are_reserved_on_the_first_gpu_locally()
    {
        var devices = Reserve(TwoMachines(), Plain, "d.gguf", Assistant, mmprojMib: 1000, draftMib: 800, "localGpu");

        Assert.Equal(1000 + 800 + OptimizationDefaults.DraftContextReserveMib, devices[0].ReservedMib);
        Assert.Equal(0, devices[0].ReservedMibPerToken);   // an assistant reads its target's cache
    }

    [Fact]
    public void An_assistant_draft_is_not_reserved_over_rpc_where_mtp_is_suppressed()
    {
        var devices = Reserve(TwoMachines(), Plain, "d.gguf", Assistant, mmprojMib: 1000, draftMib: 800);

        Assert.Equal(1000, devices[0].ReservedMib);
        Assert.Equal(0, devices[1].ReservedMib + devices[2].ReservedMib);
    }

    [Fact]
    public void A_draft_is_reserved_where_it_was_sent_with_a_cache_of_its_own()
    {
        var config = TwoMachines();
        config.LlamaServer.Optimizations.DraftDevice = "gpuA";
        var draft = SyntheticGguf.Read(new()
        {
            ["llama.context_length"] = 4096u, ["llama.block_count"] = 10u, ["llama.embedding_length"] = 1024u,
            ["llama.attention.head_count"] = 8u, ["llama.attention.head_count_kv"] = 4u,
        });

        var devices = Reserve(config, Plain, "d.gguf", draft, draftMib: 800);

        Assert.Equal(0, devices[0].ReservedMib);
        Assert.Equal(800 + OptimizationDefaults.DraftContextReserveMib, devices[1].ReservedMib);
        Assert.Equal(10 * 4 * (128 + 128) * 2 / Mib, devices[1].ReservedMibPerToken, 9);
    }

    [Fact]
    public void A_built_in_head_is_reserved_on_the_last_gpu_locally()
    {
        var devices = Reserve(TwoMachines(), WithHead, ids: new[] { "localGpu" });

        Assert.Equal(2000 / Mib + OptimizationDefaults.DraftContextReserveMib, devices[0].ReservedMib, 6);
        Assert.Equal(1 * 8 * (128 + 128) * 2 / Mib, devices[0].ReservedMibPerToken, 9);
    }

    [Fact]
    public void Built_in_head_and_assistant_draft_are_not_reserved_under_moe_cache()
    {
        var config = TwoMachines();
        var localPlan = LaunchPlan.Build(config, Select("localGpu"));

        var builtIn = new LaunchExtras(localPlan.Optimizations, config.LlamaServer, WithHead, "p.gguf",
                                       null, null, mmprojMib: 900, draftMib: 0).DevicesOf(localPlan, usesMoeCache: true);
        Assert.Equal(900, builtIn[0].ReservedMib);
        Assert.Equal(0, builtIn[0].ReservedMibPerToken);

        var assistant = new LaunchExtras(localPlan.Optimizations, config.LlamaServer, Plain, "p.gguf",
                                         "d.gguf", Assistant, mmprojMib: 900, draftMib: 800).DevicesOf(localPlan, usesMoeCache: true);
        Assert.Equal(900, assistant[0].ReservedMib);
        Assert.Equal(0, assistant[0].ReservedMibPerToken);
    }

    [Fact]
    public void Nothing_is_reserved_for_a_head_that_stays_unused()
        => Assert.All(Reserve(RawTwoMachines(), WithHead), device => Assert.Equal(0, device.ReservedMib));
}
