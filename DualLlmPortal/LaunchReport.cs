namespace DualLlmPortal;

/// <summary>How a model was really launched: which devices it got and which optimizations took effect.</summary>
public sealed record LaunchReport
{
    /// <summary>False for a raw launch.</summary>
    public bool OptimizationsEnabled { get; private init; }

    /// <summary>Ids of the devices the model uses; fewer than the ticked ones when it fits without the rest.</summary>
    public IReadOnlyList<string> EffectiveDevices { get; private init; } = Array.Empty<string>();

    /// <summary>Short display names of what is in effect, e.g. "q8_0 KV cache", "built-in MTP". Empty for a raw launch.</summary>
    public IReadOnlyList<string> ActiveOptimizations { get; private init; } = Array.Empty<string>();

    /// <summary>All of it in one line, e.g. "RTX 5070 only · q8_0 KV cache · built-in MTP".</summary>
    public string Summary { get; private init; } = "";

    public static LaunchReport For(PortalConfig config, LaunchPlan plan, LaunchExtras extras, int? moeCacheMib,
                                   int autoLocalExpertLayers = 0)
    {
        var devices = plan.Selected.ToList();

        // A launch can place MoE experts in this PC's RAM without the user explicitly ticking local RAM.
        var localRam = config.Devices.FirstOrDefault(d => d.IsLocal && d.IsRam);
        if ((moeCacheMib != null || autoLocalExpertLayers > 0) && localRam != null && !devices.Contains(localRam))
        {
            devices.Add(localRam);
        }

        var active = plan.Optimizations.Enabled ? Describe(plan, extras, moeCacheMib, autoLocalExpertLayers) : new List<string>();

        var where = devices.Count == 1 ? $"{devices[0].Label} only" : string.Join(" + ", devices.Select(d => d.Label));
        return new LaunchReport
        {
            OptimizationsEnabled = plan.Optimizations.Enabled,
            EffectiveDevices = devices.Select(d => d.Id).ToList(),
            ActiveOptimizations = active,
            Summary = string.Join(" · ", new[] { where }.Concat(plan.Optimizations.Enabled ? active : new List<string> { "raw mode" })),
        };
    }

    private static List<string> Describe(LaunchPlan plan, LaunchExtras extras, int? moeCacheMib, int autoLocalExpertLayers)
    {
        var active = new List<string>();

        var skipped = plan.Ticked.Count - plan.Selected.Count;
        if (skipped > 0) active.Add($"{skipped} device{(skipped == 1 ? "" : "s")} not needed");
        if (plan.Workers.Any(w => w.Devices.Count > 1)) active.Add("one RPC worker per machine");
        active.Add(KvCacheName(plan.Optimizations));

        foreach (var type in extras.SpecTypes?.Split(',') ?? Array.Empty<string>())
        {
            active.Add(type switch
            {
                Speculation.Mtp => extras.UsesBuiltInMtp ? "built-in MTP" : "MTP draft",
                "draft-eagle3" => "EAGLE3 draft",
                "draft-simple" => "draft model",
                _ when type.StartsWith("draft-", StringComparison.Ordinal) => "DFlash draft",
                _ => type,
            });
        }

        if (moeCacheMib != null) active.Add($"MoE cache {moeCacheMib} MiB");
        if (autoLocalExpertLayers > 0) active.Add($"{autoLocalExpertLayers} expert layer{(autoLocalExpertLayers == 1 ? "" : "s")} in RAM");
        return active;
    }

    /// <summary>
    /// What an optimized launch would try, for the caption under the setup page's switch. Which of them
    /// take effect depends on the model and on the memory free at the time.
    /// </summary>
    public static string Preview(OptimizationSettings settings)
    {
        if (!settings.Enabled) return "Off: plain llama.cpp launch on every ticked device.";

        var parts = new List<string> { KvCacheName(settings) };
        if (settings.AutoPruneDevices) parts.Add("skips devices the model does not need");
        if (settings.UnifiedRpcPerHost) parts.Add("one RPC worker per machine");
        if (!OptimizationsConfig.IsWord(settings.SpeculativeMode, "off", "none")) parts.Add("speculative decoding");
        if (settings.MoeCacheAllowed) parts.Add("MoE expert cache");
        return string.Join(" · ", parts);
    }

    private static string KvCacheName(OptimizationSettings settings)
        => settings.KvCacheTypeK == settings.KvCacheTypeV
            ? $"{settings.KvCacheTypeK} KV cache"
            : $"{settings.KvCacheTypeK}/{settings.KvCacheTypeV} KV cache";
}
