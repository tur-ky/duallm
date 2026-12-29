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
    /// Extra MiB to discount from the last GPU's <c>-ts</c> weight so llama.cpp places fewer layers on it.
    /// llama.cpp keeps <c>token_embd</c> on CPU and puts <c>output.weight</c> (or its tied duplicate) plus
    /// the fp32 logits compute buffer on <c>dev_output</c> (the final GPU), while counting <c>dev_output</c>
    /// as just one normal layer slot in <c>-ts</c>. Only biases the split — never subtracted from
    /// <see cref="EstimatorDevice.UsableMib"/>, because llama-fit-params already measures those buffers.
    /// </summary>
    public double LastGpuSplitReserveMib
    {
        get
        {
            if (Model == null || Model.VocabSize == 0)
            {
                return LaunchPlan.DefaultLastGpuReserveMib;
            }

            // Logits compute buffer on dev_output (fp32 = 4 bytes/elem); other GPUs also carry attention
            // compute buffers at working context, so only the ~40% excess shifts the layer balance.
            var logitsMib = Model.VocabSize * (double)_settings.EffectiveUbatchSize * 4.0 / BytesPerMib;

            // Output head weight (~0.75 B/param across Q4_K_M/Q6_K) minus one average layer slot that
            // llama.cpp already allocates to dev_output when dividing n_layer + 1 by -ts.
            var outputWeightMib = Model.EmbeddingLength > 0
                ? Model.VocabSize * (double)Model.EmbeddingLength * 0.75 / BytesPerMib
                : 0;
            var modelMib = Model.FileSizeBytes / BytesPerMib;
            var avgLayerMib = Model.BlockCount > 0 && modelMib > outputWeightMib
                ? (modelMib - outputWeightMib) / Model.BlockCount
                : 0;
            var outputExcessMib = Math.Max(0, outputWeightMib - avgLayerMib);

            return outputExcessMib + 0.40 * logitsMib;
        }
    }

    /// <summary>
    /// The plan's devices as the estimator wants them, with everything above reserved. Free memory is
    /// still to be filled in. When <paramref name="usesMoeCache"/> is true, speculation is resolved
    /// with an active MoE cache so suppressed MTP heads and drafts do not consume phantom VRAM.
    /// </summary>
    public List<EstimatorDevice> DevicesOf(LaunchPlan plan, bool usesMoeCache = false)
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

        var effective = ForLaunch(plan, moeCacheMib: usesMoeCache ? OptimizationDefaults.MoeCacheMinimumMib : null);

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
