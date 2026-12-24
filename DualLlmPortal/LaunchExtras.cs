using System.IO;

namespace DualLlmPortal;

/// <summary>
/// What a launch loads beside the main model - a vision projector, a draft model or the model's own
/// prediction head - and the speculation type that goes with it.
///
/// llama-fit-params measures the main model alone, so the memory these take is estimated here from file
/// sizes and header fields, and kept free on the card each one ends up on.
/// </summary>
public sealed class LaunchExtras
{
    private const double BytesPerMib = 1024 * 1024;

    public string? MmprojPath { get; }
    public string? DraftPath { get; }

    /// <summary>Header of the main model; null when it could not be read.</summary>
    public GgufMetadata? Model { get; }

    public GgufMetadata? Draft { get; }

    /// <summary>The --spec-type value of the launch, or null for none.</summary>
    public string? SpecTypes { get; }

    private readonly double _mmprojMib, _draftMib;
    private readonly OptimizationSettings _settings;
    private readonly LlamaServerConfig _llama;

    public LaunchExtras(OptimizationSettings settings, LlamaServerConfig llama, GgufMetadata? model,
                        string? mmprojPath, string? draftPath)
        : this(settings, llama, model, mmprojPath, draftPath,
               string.IsNullOrWhiteSpace(draftPath) ? null : GgufMetadata.TryRead(draftPath),
               FileMib(mmprojPath), FileMib(draftPath))
    {
    }

    /// <summary>The same from sizes and headers already in hand. Public so it can be tested without model files.</summary>
    public LaunchExtras(OptimizationSettings settings, LlamaServerConfig llama, GgufMetadata? model,
                        string? mmprojPath, string? draftPath, GgufMetadata? draft, double mmprojMib, double draftMib,
                        bool usesRemote = false, bool usesMoeCache = false)
    {
        _settings = settings;
        _llama = llama;
        MmprojPath = string.IsNullOrWhiteSpace(mmprojPath) ? null : mmprojPath;
        Model = model;
        Draft = draft;
        _mmprojMib = mmprojMib;
        _draftMib = draftMib;

        var rawDraftPath = string.IsNullOrWhiteSpace(draftPath) ? null : draftPath;
        var extraArgs = llama.ExtraArgumentsFor(model?.Architecture);
        SpecTypes = Speculation.Resolve(settings, model, rawDraftPath != null, draft, extraArgs, usesRemote, usesMoeCache);

        // If an MTP draft was suppressed because the launch runs over RPC or with an MoE cache, drop the
        // draft path as well so llama-server never loads the assistant context and crashes over RPC.
        var draftSuppressed = rawDraftPath != null && settings.Enabled &&
                              Speculation.InferDraftType(draft) == Speculation.Mtp &&
                              (usesRemote || usesMoeCache) &&
                              SpecTypes?.Split(',').Contains(Speculation.Mtp) != true;
        DraftPath = draftSuppressed ? null : rawDraftPath;
    }

    /// <summary>
    /// Re-resolves speculation and draft attachment for the final placement and MoE-cache choice, once
    /// pruning and expert-cache sizing have settled.
    /// </summary>
    public LaunchExtras ForLaunch(LaunchPlan plan, int? moeCacheMib)
        => new(_settings, _llama, Model, MmprojPath, DraftPath, Draft, _mmprojMib, _draftMib,
               usesRemote: plan.AnyRemote, usesMoeCache: moeCacheMib != null);

    /// <summary>True when the launch drafts with the main model's own prediction head.</summary>
    public bool UsesBuiltInMtp
        => DraftPath == null && Model is { HasBuiltInMtp: true } && SpecTypes?.Split(',').Contains(Speculation.Mtp) == true;

    /// <summary>
    /// The plan's devices as the estimator wants them, with everything above reserved. Free memory is
    /// still to be filled in.
    /// </summary>
    public List<EstimatorDevice> DevicesOf(LaunchPlan plan)
    {
        var devices = plan.Devices.Select(planned => new EstimatorDevice
        {
            Name = planned.Name,
            Label = planned.Config.Label,
            MarginMib = planned.Config.EffectiveMarginMib,
            IsRam = planned.Config.IsRam,
        }).ToList();

        var firstGpu = devices.FirstOrDefault(d => !d.IsRam);
        if (firstGpu == null) return devices;

        firstGpu.ReservedMib += _mmprojMib;

        var effective = ForLaunch(plan, moeCacheMib: null);

        if (effective.DraftPath != null && plan.DraftDeviceName != "none")
        {
            // An "-assistant" draft reads the main model's KV cache instead of keeping its own.
            var sharesCache = Speculation.IsAssistantDraft(Draft);
            var target = devices.FirstOrDefault(d => d.Name == plan.DraftDeviceName) ?? firstGpu;
            target.ReservedMib += _draftMib + OptimizationDefaults.DraftContextReserveMib;
            target.ReservedMibPerToken += sharesCache ? 0 : (Draft?.BlockCount * Draft?.KvBytesPerTokenPerLayer ?? 0) / BytesPerMib;
        }
        else if (effective.UsesBuiltInMtp)
        {
            // The head is the model's last layer, and layers fill the devices in order.
            var lastGpu = devices.Last(d => !d.IsRam);
            lastGpu.ReservedMib += Model!.PredictionLayerBytes / BytesPerMib + OptimizationDefaults.DraftContextReserveMib;
            lastGpu.ReservedMibPerToken += Model.PredictionLayers * Model.KvBytesPerTokenPerLayer / BytesPerMib;
        }

        return devices;
    }

    private static double FileMib(string? path)
        => !string.IsNullOrWhiteSpace(path) && File.Exists(path) ? new FileInfo(path).Length / BytesPerMib : 0;
}
