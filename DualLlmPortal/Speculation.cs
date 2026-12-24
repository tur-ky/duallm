namespace DualLlmPortal;

/// <summary>
/// Decides which of llama.cpp's speculative decoding types a launch uses. llama-server works the type out
/// by itself for only some draft models and silently leaves the others unused, so the portal always
/// names it.
/// </summary>
public static class Speculation
{
    public const string Mtp = "draft-mtp";

    private static readonly string[] KnownTypes =
    {
        "draft-simple", "draft-eagle3", Mtp, "draft-dflash", "draft-dspark", "draft-dflash2", "draft-lilicorr",
        "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache",
    };

    /// <summary>
    /// Architectures whose built-in prediction head llama.cpp can run: those whose src/models file has a
    /// LLM_GRAPH_TYPE_DECODER_MTP graph. Others (glm4, exaone4, bailingmoe2...) ship the same tensors but
    /// llama.cpp only loads them, and asking for draft-mtp there makes llama-server fail to start. Hence a
    /// list of what works, which costs a new architecture some speed until it is added, not its launch.
    /// </summary>
    private static readonly HashSet<string> ArchitecturesWithMtpGraph = new(StringComparer.OrdinalIgnoreCase)
    {
        "bailingmoe3", "cohere2moe", "deepseek2", "deepseek32", "deepseek4", "deepseek41", "glm-dsa", "glm4moe",
        "glm5-next", "hy_v3", "hy_v4_flash", "mellum", "mimo2", "nemotron_h_moe", "qwen35", "qwen35moe",
        "qwen3next", "qwen4exp", "step35", "xing4_0",
    };

    /// <summary>
    /// Recurrent / hybrid DeltaNet &amp; SSM architectures whose speculative rollback copies recurrent state
    /// tensors. Over RPC (or with an MoE cache), n-gram speculation slows generation by 30-66% instead of
    /// helping, so automatic mode skips n-gram speculation there.
    /// </summary>
    private static readonly HashSet<string> RecurrentArchitectures = new(StringComparer.OrdinalIgnoreCase)
    {
        "falcon_h1", "granitehybrid", "jamba", "kimi_linear", "mamba", "mamba2", "nemotron_h",
        "nemotron_h_moe", "plamo2", "qwen35", "qwen35moe", "qwen3next", "qwen4exp", "rwkv6",
        "rwkv6qwen2", "rwkv7",
    };

    public static bool IsRecurrent(string? architecture)
        => !string.IsNullOrWhiteSpace(architecture) && RecurrentArchitectures.Contains(architecture);

    public static bool IsAssistantDraft(GgufMetadata? draft)
        => draft?.Architecture.EndsWith("-assistant", StringComparison.OrdinalIgnoreCase) == true;

    private static string[] Split(string mode)
        => mode.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
               .Select(type => type.ToLowerInvariant())
               .ToArray();

    private static bool IsOff(string mode) => OptimizationsConfig.IsWord(mode, "off", "none");
    private static bool IsAuto(string mode) => OptimizationsConfig.IsWord(mode, "auto");
    private static bool NeedsDraft(string type) => type.StartsWith("draft-", StringComparison.Ordinal);

    /// <summary>Why <paramref name="mode"/> is not a usable speculation setting, or null when it is.</summary>
    public static string? CheckMode(string? mode)
    {
        if (mode != null && (IsAuto(mode) || IsOff(mode))) return null;

        var types = Split(mode ?? "");
        var unknown = types.FirstOrDefault(type => !KnownTypes.Contains(type));
        if (types.Length > 0 && unknown == null) return null;

        return $"\"{unknown ?? mode}\" is not a speculation type. Use \"auto\", \"off\" or one or more of: " +
               string.Join(", ", KnownTypes) + ".";
    }

    /// <summary>
    /// True for files that only make sense beside the model they draft for, so they are never offered as
    /// chat models.
    /// </summary>
    public static bool IsDraftOnly(GgufMetadata metadata)
        => InferDraftType(metadata) != "draft-simple";

    /// <summary>The speculation type a draft model needs, from its header. An ordinary model drafts as "draft-simple".</summary>
    public static string InferDraftType(GgufMetadata? draft)
    {
        var architecture = draft?.Architecture ?? "";
        if (architecture.Equals("eagle3", StringComparison.OrdinalIgnoreCase)) return "draft-eagle3";

        // llama-server picks the exact member of the DFlash family (dflash2, dspark, lilicorr) from the
        // draft's tensors when it is given the family name.
        if (architecture.StartsWith("dflash", StringComparison.OrdinalIgnoreCase)) return "draft-dflash";

        if (architecture.EndsWith("-assistant", StringComparison.OrdinalIgnoreCase) ||
            architecture.Contains("mtp", StringComparison.OrdinalIgnoreCase) ||
            draft is { IsMtpSidecar: true })
        {
            return Mtp;
        }

        return "draft-simple";
    }

    /// <summary>
    /// Why a file cannot draft for <paramref name="model"/>, or null when it can. Raw mode runs every draft
    /// as "draft-mtp", so there it has to be one that was made for the job; otherwise a small chat model of
    /// the same family will do as well.
    /// </summary>
    public static string? CheckDraft(GgufMetadata? model, GgufMetadata? draft, bool optimized)
    {
        if (draft == null || draft.Architecture.Length == 0 || draft.Architecture.Equals("clip", StringComparison.OrdinalIgnoreCase))
        {
            return "draft must name a language model GGUF";
        }
        if (!optimized && !IsDraftOnly(draft))
        {
            return "draft must name a speculative-decoding draft/assistant GGUF (e.g. architecture *-assistant)";
        }

        // An assistant works on the main model's hidden states, so the two have to agree on their width.
        if (draft.OutputEmbeddingLength > 0 && model is { EmbeddingLength: > 0 } &&
            draft.OutputEmbeddingLength != model.EmbeddingLength)
        {
            return $"draft was made for a model of embedding length {draft.OutputEmbeddingLength}, " +
                   $"but this one has {model.EmbeddingLength}";
        }
        return null;
    }

    /// <summary>
    /// The value for --spec-type, or null for none. A draft model that comes with the launch is always
    /// used: naming the file is a more specific request than the configured mode.
    /// </summary>
    /// <param name="settings">The launch's optimizations. In raw mode a draft is run as "draft-mtp".</param>
    /// <param name="model">Header of the main model.</param>
    /// <param name="hasDraft">Whether the launch comes with a draft model.</param>
    /// <param name="draft">Header of the draft model; null when there is none or it could not be read.</param>
    /// <param name="extraArguments">
    /// The user's own llama-server arguments. llama.cpp adds repeated --spec-type values together instead
    /// of letting the last one win, so when the user names one the portal must not.
    /// </param>
    /// <param name="usesRemote">
    /// True when the launch includes any RPC device. llama.cpp's ggml-rpc backend asserts on MTP draft
    /// context views/reshapes over RPC, and n-gram rollback on recurrent models copies state over the LAN.
    /// </param>
    /// <param name="usesMoeCache">
    /// True when a dynamic MoE expert cache is active. MTP drafts trigger extra cold expert misses on
    /// low-acceptance creative prompts, and n-gram rollback slows recurrent MoE caches.
    /// </param>
    public static string? Resolve(OptimizationSettings settings, GgufMetadata? model, bool hasDraft,
                                  GgufMetadata? draft, string extraArguments = "",
                                  bool usesRemote = false, bool usesMoeCache = false)
    {
        if (!settings.Enabled) return hasDraft ? Mtp : null;
        if (extraArguments.Contains("--spec-type", StringComparison.Ordinal)) return null;

        var draftType = hasDraft ? InferDraftType(draft)
            : model is { HasBuiltInMtp: true } ? Mtp
            : null;

        // Live-verified llama.cpp 2ed8d097 safety gate: draft-mtp asserts inside ggml-backend.cpp:1372
        // whenever target KV/recurrent tensors live on an RPC device, and hurts MoE-cache creative speed.
        var mtpBlocked = usesRemote || usesMoeCache;
        var ngramBlocked = IsRecurrent(model?.Architecture) && (usesRemote || usesMoeCache);

        if (IsOff(settings.SpeculativeMode))
        {
            if (!hasDraft) return null;
            return draftType == Mtp && mtpBlocked ? null : draftType;
        }

        if (IsAuto(settings.SpeculativeMode))
        {
            var useBuiltInHead = OptimizationDefaults.UseBuiltInMtp &&
                                 ArchitecturesWithMtpGraph.Contains(model?.Architecture ?? "");
            var canUseDraft = draftType != null && (hasDraft || useBuiltInHead) && !(draftType == Mtp && mtpBlocked);
            if (!canUseDraft)
            {
                return ngramBlocked ? null : OptimizationDefaults.DraftFreeSpecType;
            }
            return OptimizationDefaults.NgramBesideDraft && !ngramBlocked
                ? $"{OptimizationDefaults.DraftFreeSpecType},{draftType}"
                : draftType;
        }

        // A named draft type is dropped when there is nothing to draft with, since llama-server would
        // refuse to start. Without a draft model only the built-in head can serve one.
        var types = Split(settings.SpeculativeMode)
            .Where(type => !NeedsDraft(type) || hasDraft || type == draftType)
            .Where(type => !(type == Mtp && usesRemote))
            .ToList();
        if (hasDraft && !types.Any(NeedsDraft) && !(draftType == Mtp && usesRemote)) types.Add(draftType!);
        return types.Count > 0 ? string.Join(",", types) : null;
    }

    /// <summary>
    /// Why the speculation type a launch request named cannot be used with its model, or null when it can.
    /// The same mismatch coming from the config is not an error, because the config serves every model.
    /// </summary>
    public static string? CheckRequest(string specType, GgufMetadata? model, bool hasDraft)
    {
        if (CheckMode(specType) is { } problem) return problem;
        if (IsAuto(specType)) return null;
        if (IsOff(specType)) return hasDraft ? "specType \"off\" cannot be combined with a draft model" : null;

        var needsDraft = Split(specType).FirstOrDefault(NeedsDraft);
        if (needsDraft == null || hasDraft || (needsDraft == Mtp && model is { HasBuiltInMtp: true })) return null;

        return needsDraft == Mtp
            ? $"specType {Mtp} needs a draft model: this model has no prediction head of its own"
            : $"specType {needsDraft} needs a draft model";
    }
}
