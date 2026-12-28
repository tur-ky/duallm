using System.Globalization;
using System.Text;

namespace DualLlmPortal;

/// <summary>
/// The values an optimized launch uses when the config does not say otherwise. This is the one place to
/// retune after a benchmark: nothing below is written into generated config files, so a change here
/// reaches every user who has not chosen their own value.
/// </summary>
public static class OptimizationDefaults
{
    /// <summary>
    /// K and V cache types. They may differ, but llama.cpp compiles its fast attention kernels only for
    /// the pairs named in GGML_CUDA_FA_QUANTS, and its default build has matching pairs only. A pair
    /// that was not compiled still runs, converted to f16 on every step, which is slow.
    /// </summary>
    public const string KvCacheTypeK = "q8_0";
    public const string KvCacheTypeV = "q4_0";

    /// <summary>
    /// Physical micro-batch size. Measured +32% prefill on single-worker RPC at 2048; 1024 captures most
    /// of that gain with half the compute buffer, and llama-fit-params accounts for it automatically.
    /// </summary>
    public const int UbatchSize = 1024;

    /// <summary>
    /// Server slots, sharing one KV buffer so that each can use the whole context. Chat clients overlap
    /// requests (a title is generated beside the first reply), and with a single slot the second one
    /// waits for the first to finish and then evicts its prompt cache.
    /// </summary>
    public const int ParallelSlots = 2;

    public const int CacheReuse = 256;
    public const int CtxCheckpoints = 16;

    /// <summary>Speculation for a model with neither a draft model nor a prediction head of its own.</summary>
    public const string DraftFreeSpecType = "ngram-mod";

    /// <summary>Use a model's built-in multi-token-prediction head when no draft model is given.</summary>
    public const bool UseBuiltInMtp = true;

    /// <summary>Also try n-gram drafts first when a draft model or a prediction head is in use.</summary>
    public const bool NgramBesideDraft = false;

    /// <summary>Share of expert-cache misses computed on the CPU instead of uploaded, 0 to 1.</summary>
    public const double MoeCacheCpuShare = 0.0;

    /// <summary>
    /// Smallest expert cache worth having, in MiB. Below it, llama.cpp's own placement of whole layers
    /// does better, and a cache that cannot hold one token's experts makes llama-server fail to start.
    /// </summary>
    public const int MoeCacheMinimumMib = 1024;

    /// <summary>
    /// Smallest expert cache for which PreferLocalMoeCache leaves remote GPUs out. Below it too many experts
    /// are fetched from RAM for this PC alone to beat a split across machines.
    /// </summary>
    public const int PreferredLocalMoeCacheMib = 4096;

    /// <summary>
    /// Estimate of the compute buffers of a draft context, in MiB, kept free on the card it runs on.
    /// llama-fit-params cannot measure a draft, so its weights and cache are added up from file headers.
    /// </summary>
    public const double DraftContextReserveMib = 256;
}

/// <summary>
/// The "llamaServer.optimizations" section. Everything is on by default; an unset value follows
/// <see cref="OptimizationDefaults"/>. With <see cref="Enabled"/> false ("raw mode") none of it applies
/// and the portal builds the plain command line from the rest of the config.
/// </summary>
public sealed class OptimizationsConfig
{
    public bool Enabled { get; set; } = true;

    /// <summary>
    /// Serve all ticked GPUs of a host from one RPC worker, so data moving between two of its cards stays
    /// inside that machine instead of crossing the network twice through this PC.
    /// </summary>
    public bool UnifiedRpcPerHost { get; set; } = true;

    /// <summary>Leave ticked devices out of a launch that fits on fewer GPUs without them.</summary>
    public bool AutoPruneDevices { get; set; } = true;

    /// <summary>
    /// When true and an MoE model overflows local VRAM, prefer running it on the local GPU(s) alone with
    /// a dynamic VRAM expert cache (at least 4096 MiB) instead of spreading it across remote RPC workers.
    /// Gives ~10x faster loads and up to ~2x faster decode at the cost of slower cold prefill.
    /// </summary>
    public bool PreferLocalMoeCache { get; set; } = false;

    /// <summary>K cache type. Unset: a kvCacheType changed from its default, else the optimized default.</summary>
    public string? KvCacheTypeK { get; set; }

    /// <summary>V cache type. Unset: a kvCacheType changed from its default, else the optimized default.</summary>
    public string? KvCacheTypeV { get; set; }

    /// <summary>
    /// "auto", "off" or a size in MiB. A mixture-of-experts model that overflows into this PC's RAM keeps
    /// its experts there and caches the busy ones in VRAM. "auto" sizes the cache from the free VRAM, and
    /// only when no remote device takes part, since a miss would otherwise be uploaded over the network.
    /// </summary>
    public string MoeCacheMode { get; set; } = "auto";

    public double? MoeCacheCpuShare { get; set; }

    /// <summary>
    /// "auto", "off" or llama.cpp --spec-type names separated by commas. "auto" uses the draft model of the
    /// launch, else the model's built-in prediction head, else n-gram lookup.
    /// </summary>
    public string SpeculativeMode { get; set; } = "auto";

    /// <summary>
    /// Where a draft model runs: "auto" (the first local GPU of the launch), "none" (the CPU), or a device
    /// id or llama.cpp device name such as "CUDA0".
    /// </summary>
    public string DraftDevice { get; set; } = "auto";

    public int? ParallelSlots { get; set; }
    public int? CacheReuse { get; set; }
    public int? CtxCheckpoints { get; set; }

    /// <summary>Host memory for saved prompts, in MiB. Unset leaves llama.cpp's own default.</summary>
    public int? CacheRamMib { get; set; }

    /// <summary>
    /// "auto", "layer", "row" or "tensor". Row and tensor splitting only apply when the model sits on
    /// several GPUs of this PC and nothing else; every other launch splits by layer.
    /// </summary>
    public string SplitMode { get; set; } = "auto";

    public int? BatchSize { get; set; }
    public int? UbatchSize { get; set; }

    internal IEnumerable<string> Validate(string where)
    {
        if (KvCacheTypeK != null && string.IsNullOrWhiteSpace(KvCacheTypeK)) yield return $"{where}.kvCacheTypeK must not be empty.";
        if (KvCacheTypeV != null && string.IsNullOrWhiteSpace(KvCacheTypeV)) yield return $"{where}.kvCacheTypeV must not be empty.";
        if (!IsWord(MoeCacheMode, "auto", "off") && !TryParseMib(MoeCacheMode, out _))
            yield return $"{where}.moeCacheMode must be \"auto\", \"off\" or a size in MiB such as \"4096\" (got \"{MoeCacheMode}\").";
        if (MoeCacheCpuShare is < 0 or > 1) yield return $"{where}.moeCacheCpuShare must be between 0 and 1.";
        if (!IsWord(SplitMode, "auto", "layer", "row", "tensor"))
            yield return $"{where}.splitMode must be \"auto\", \"layer\", \"row\" or \"tensor\" (got \"{SplitMode}\").";
        if (Speculation.CheckMode(SpeculativeMode) is { } problem) yield return $"{where}.speculativeMode: {problem}";
        if (string.IsNullOrWhiteSpace(DraftDevice)) yield return $"{where}.draftDevice must not be empty.";
        if (ParallelSlots < 1) yield return $"{where}.parallelSlots must be 1 or more.";
        if (CacheReuse < 0) yield return $"{where}.cacheReuse must be 0 or more.";
        if (CtxCheckpoints < 0) yield return $"{where}.ctxCheckpoints must be 0 or more.";
        if (CacheRamMib < -1) yield return $"{where}.cacheRamMib must be 0 or more, or -1 for no limit.";
        if (BatchSize < 1) yield return $"{where}.batchSize must be 1 or more.";
        if (UbatchSize < 1) yield return $"{where}.ubatchSize must be 1 or more.";
    }

    internal static bool IsWord(string? value, params string[] words)
        => words.Any(word => string.Equals(value?.Trim(), word, StringComparison.OrdinalIgnoreCase));

    internal static bool TryParseMib(string? value, out int mib)
        => int.TryParse(value?.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out mib) && mib > 0;
}

/// <summary>What one launch asks for in place of the configured values. Null members follow the config.</summary>
public sealed record OptimizationOverrides(bool? Enabled = null, string? SpecType = null, int? MoeCacheMib = null);

/// <summary>
/// The optimizations of one launch, with config, defaults and per-launch overrides resolved. The launch
/// and the memory estimate both build their arguments from this object, so they cannot disagree.
/// </summary>
public sealed record OptimizationSettings
{
    public bool Enabled { get; private init; }
    public string KvCacheTypeK { get; private init; } = "";
    public string KvCacheTypeV { get; private init; } = "";
    public bool UnifiedRpcPerHost { get; private init; }
    public bool AutoPruneDevices { get; private init; }
    public bool PreferLocalMoeCache { get; private init; }

    /// <summary>False when the expert cache is off.</summary>
    public bool MoeCacheAllowed { get; private init; }

    /// <summary>A fixed expert cache size, or null to size it from free VRAM.</summary>
    public int? MoeCacheMib { get; private init; }

    /// <summary>
    /// True when this launch itself asked for an expert cache. The experts then go to this PC's RAM
    /// whether or not the model would fit in VRAM, because a cache has no purpose otherwise.
    /// </summary>
    public bool MoeCacheRequested { get; private init; }

    public double MoeCacheCpuShare { get; private init; }

    public string SpeculativeMode { get; private init; } = "off";

    /// <summary>True when this launch itself named the speculation type, which makes a bad one an error.</summary>
    public bool SpecTypeRequested { get; private init; }

    public string DraftDevice { get; private init; } = "auto";
    public string SplitMode { get; private init; } = "auto";

    private int _parallelSlots, _cacheReuse, _ctxCheckpoints;
    private int? _cacheRamMib, _batchSize, _ubatchSize;

    public int ParallelSlots => _parallelSlots;

    /// <summary>Physical micro-batch size llama.cpp will run with (512 is llama.cpp's own default).</summary>
    public int EffectiveUbatchSize => Enabled ? (_ubatchSize ?? OptimizationDefaults.UbatchSize) : 512;

    public static OptimizationSettings Resolve(LlamaServerConfig llama, OptimizationOverrides? overrides = null)
    {
        var config = llama.Optimizations;
        if (!(overrides?.Enabled ?? config.Enabled))
        {
            return new OptimizationSettings { KvCacheTypeK = llama.KvCacheType, KvCacheTypeV = llama.KvCacheType };
        }

        // A kvCacheType the user changed is their decision about quality, so it outranks the optimized
        // default. The untouched default cannot be told apart from no choice at all.
        var chosenType = llama.KvCacheType == LlamaServerConfig.DefaultKvCacheType ? null : llama.KvCacheType;

        return new OptimizationSettings
        {
            Enabled = true,
            KvCacheTypeK = (config.KvCacheTypeK ?? chosenType ?? OptimizationDefaults.KvCacheTypeK).Trim(),
            KvCacheTypeV = (config.KvCacheTypeV ?? chosenType ?? OptimizationDefaults.KvCacheTypeV).Trim(),
            UnifiedRpcPerHost = config.UnifiedRpcPerHost,
            AutoPruneDevices = config.AutoPruneDevices,
            PreferLocalMoeCache = config.PreferLocalMoeCache,
            MoeCacheAllowed = overrides?.MoeCacheMib is { } requested
                ? requested > 0
                : !OptimizationsConfig.IsWord(config.MoeCacheMode, "off"),
            MoeCacheMib = overrides?.MoeCacheMib is > 0
                ? overrides.MoeCacheMib
                : OptimizationsConfig.TryParseMib(config.MoeCacheMode, out var configured) ? configured : null,
            MoeCacheRequested = overrides?.MoeCacheMib is > 0,
            MoeCacheCpuShare = config.MoeCacheCpuShare ?? OptimizationDefaults.MoeCacheCpuShare,
            SpeculativeMode = (overrides?.SpecType ?? config.SpeculativeMode).Trim(),
            SpecTypeRequested = overrides?.SpecType != null,
            DraftDevice = config.DraftDevice.Trim(),
            SplitMode = config.SplitMode.Trim().ToLowerInvariant(),
            _parallelSlots = config.ParallelSlots ?? OptimizationDefaults.ParallelSlots,
            _cacheReuse = config.CacheReuse ?? OptimizationDefaults.CacheReuse,
            _ctxCheckpoints = config.CtxCheckpoints ?? OptimizationDefaults.CtxCheckpoints,
            _cacheRamMib = config.CacheRamMib,
            _batchSize = config.BatchSize,
            _ubatchSize = config.UbatchSize ?? OptimizationDefaults.UbatchSize,
        };
    }

    /// <summary>
    /// The arguments that change how much memory a run needs. llama-server and llama-fit-params both take
    /// them, and both must get the same ones or the estimate describes a different run.
    /// </summary>
    public string MemoryArguments
    {
        get
        {
            var args = new StringBuilder($"-ctk {KvCacheTypeK} -ctv {KvCacheTypeV}");
            if (!Enabled) return args.ToString();

            args.Append($" -np {_parallelSlots}");
            if (_batchSize != null) args.Append($" -b {_batchSize}");
            if (_ubatchSize != null) args.Append($" -ub {_ubatchSize}");
            return args.ToString();
        }
    }

    /// <summary>
    /// Arguments only llama-server understands; llama-fit-params exits with an error on them. Naming a
    /// slot count switches llama.cpp to one fixed share of the context per slot, so --kv-unified is what
    /// lets a single chat still use all of it.
    /// </summary>
    public string ServerArguments
    {
        get
        {
            if (!Enabled) return "";

            var args = new StringBuilder("--kv-unified");
            if (_cacheReuse > 0) args.Append($" --cache-reuse {_cacheReuse}");
            args.Append($" --ctx-checkpoints {_ctxCheckpoints}");
            if (_cacheRamMib != null) args.Append($" --cache-ram {_cacheRamMib}");
            return args.ToString();
        }
    }
}
