using DualLlmPortal;
using static DualLlmPortal.Tests.Fixtures;

namespace DualLlmPortal.Tests;

public class ControlApiRequestTests
{
    private static ApiLaunchOptions Launch(string body)
    {
        Assert.Null(ApiLaunchOptions.TryParse(body, out var options));
        return options!;
    }

    [Theory]
    [InlineData("")]
    [InlineData("{}")]
    [InlineData("""{"optimizations":null,"specType":null,"moeCacheMib":null,"path":null}""")]
    public void An_empty_launch_request_follows_the_config(string body)
    {
        var options = Launch(body);

        Assert.Null(options.Path);
        Assert.Equal(new OptimizationOverrides(), options.Overrides);
    }

    [Fact]
    public void A_launch_request_from_before_optimizations_still_reads_the_same()
    {
        var options = Launch("""
            {"path":"m.gguf","devices":{"gpuA":true},"contextSize":32768,"mmproj":"p.gguf","draft":"d.gguf","expertLayers":{"localRam":4}}
            """);

        Assert.Equal(("m.gguf", 32768, "p.gguf", "d.gguf"), (options.Path, options.ContextSize, options.Mmproj, options.Draft));
        Assert.True(options.Devices!.Value.GetProperty("gpuA").GetBoolean());
        Assert.Equal(4, options.ExpertLayers!.Value.GetProperty("localRam").GetInt32());
        Assert.Null(options.Optimizations);
    }

    [Fact]
    public void Optimization_fields_become_overrides()
        => Assert.Equal(new OptimizationOverrides(true, "ngram-mod,draft-mtp", 4096),
                        Launch("""{"optimizations":true,"specType":"ngram-mod,draft-mtp","moeCacheMib":4096}""").Overrides);

    [Theory]
    [InlineData("[]", "JSON object")]
    [InlineData("{", "JSON object")]
    [InlineData("""{"optimizations":"no"}""", "optimizations must be true or false")]
    [InlineData("""{"specType":"nope"}""", "specType")]
    [InlineData("""{"specType":1}""", "specType must be a string")]
    [InlineData("""{"moeCacheMib":-1}""", "moeCacheMib must be 0 or more")]
    [InlineData("""{"moeCacheMib":1.5}""", "moeCacheMib must be an integer")]
    [InlineData("""{"devices":[]}""", "devices must be an object")]
    public void A_malformed_launch_request_is_explained(string body, string expected)
    {
        Assert.Contains(expected, ApiLaunchOptions.TryParse(body, out var options));
        Assert.Null(options);
    }

    [Fact]
    public void A_fit_request_takes_the_same_extras_as_the_launch()
    {
        Assert.Null(ApiFitOptions.TryParse(
            """{"path":"m.gguf","devices":{"gpuA":true},"mmproj":"p.gguf","draft":"d.gguf","optimizations":false}""", out var options));

        Assert.Equal(("m.gguf", "p.gguf", "d.gguf", false), (options!.Path, options.Mmproj, options.Draft, options.Optimizations));

        Assert.Null(ApiFitOptions.TryParse("""{"path":"m.gguf"}""", out var minimal));
        Assert.Null(minimal!.Optimizations);
    }

    [Theory]
    [InlineData("", "JSON object")]
    [InlineData("{}", "non-empty \"path\"")]
    [InlineData("""{"path":"m","draft":true}""", "draft must be a string")]
    [InlineData("""{"path":"m","optimizations":1}""", "optimizations must be true or false")]
    public void A_malformed_fit_request_is_explained(string body, string expected)
        => Assert.Contains(expected, ApiFitOptions.TryParse(body, out _));

    // ------------------------------------------------------------------ against the model and devices

    private static readonly GgufMetadata Dense = SyntheticGguf.Read(new() { ["llama.context_length"] = 4096u });
    private static readonly GgufMetadata Moe = SyntheticGguf.Read(new()
    {
        ["llama.context_length"] = 4096u, ["llama.expert_count"] = 8u, ["llama.expert_used_count"] = 2u,
    });

    private static string? Check(string body, GgufMetadata model, bool hasDraft = false, params string[] devices)
    {
        var options = Launch(body);
        var config = TwoMachines();
        var plan = LaunchPlan.Build(config, Select(devices.Length > 0 ? devices : new[] { "localGpu" }),
                                    OptimizationSettings.Resolve(config.LlamaServer, options.Overrides));
        return options.CheckOptimizations(plan, model, hasDraft);
    }

    [Fact]
    public void Requests_a_model_can_honour_are_accepted()
    {
        Assert.Null(Check("{}", Dense));
        Assert.Null(Check("""{"optimizations":false}""", Dense));
        Assert.Null(Check("""{"optimizations":false,"specType":"off","moeCacheMib":0}""", Dense));
        Assert.Null(Check("""{"specType":"draft-mtp"}""", SyntheticGguf.WithPredictionHead()));
        Assert.Null(Check("""{"specType":"draft-mtp"}""", Dense, hasDraft: true));
        Assert.Null(Check("""{"moeCacheMib":4096}""", Moe));
    }

    [Fact]
    public void Requests_that_would_be_ignored_or_fail_are_refused()
    {
        Assert.Contains("optimizations", Check("""{"optimizations":false,"specType":"ngram-mod"}""", Dense));
        Assert.Contains("optimizations", Check("""{"optimizations":false,"moeCacheMib":4096}""", Moe));
        Assert.Contains("no prediction head", Check("""{"specType":"draft-mtp"}""", Dense));
        Assert.Contains("needs a draft model", Check("""{"specType":"draft-simple"}""", SyntheticGguf.WithPredictionHead()));
        Assert.Contains("cannot be combined", Check("""{"specType":"off"}""", Dense, hasDraft: true));
        Assert.Contains("mixture-of-experts", Check("""{"moeCacheMib":4096}""", Dense));
        Assert.Contains("ticked GPU", Check("""{"moeCacheMib":4096}""", Moe, false, "localRam"));
    }
}
