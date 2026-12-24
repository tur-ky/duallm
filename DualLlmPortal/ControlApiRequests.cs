using System.Text.Json;

namespace DualLlmPortal;

/// <summary>Body of POST /control/launch. Every field is optional.</summary>
public sealed class ApiLaunchOptions
{
    public string? Path { get; private set; }
    public JsonElement? Devices { get; private set; }
    public int? ContextSize { get; private set; }

    /// <summary>Optional vision projector (a .gguf file whose name contains "mmproj") to load with --mmproj.</summary>
    public string? Mmproj { get; private set; }

    /// <summary>Optional draft model for speculative decoding, loaded with --model-draft.</summary>
    public string? Draft { get; private set; }

    /// <summary>{"&lt;ram device id&gt;": layers}: MoE expert layers to place on each RAM device.</summary>
    public JsonElement? ExpertLayers { get; private set; }

    /// <summary>False launches without any GPU optimization. Null follows the config.</summary>
    public bool? Optimizations { get; private set; }

    /// <summary>Speculative decoding type(s) for this launch, in place of the configured mode.</summary>
    public string? SpecType { get; private set; }

    /// <summary>Expert cache for this launch in MiB, with the experts in this PC's RAM. 0 turns the cache off.</summary>
    public int? MoeCacheMib { get; private set; }

    /// <summary>Reads a request body. Returns a message for the caller when it is malformed, else null.</summary>
    public static string? TryParse(string body, out ApiLaunchOptions? options)
    {
        options = null;

        // The whole body is optional: an empty body launches the current selection.
        if (string.IsNullOrWhiteSpace(body))
        {
            options = new ApiLaunchOptions();
            return null;
        }
        if (!ApiJson.TryParseObject(body, out var root))
        {
            return "body must be a JSON object";
        }

        var parsed = new ApiLaunchOptions();
        var error = ApiJson.ReadString(root, "path", value => parsed.Path = value)
            ?? ApiJson.ReadObject(root, "devices", value => parsed.Devices = value)
            ?? ApiJson.ReadInt(root, "contextSize", value => parsed.ContextSize = value)
            ?? ApiJson.ReadString(root, "mmproj", value => parsed.Mmproj = value)
            ?? ApiJson.ReadString(root, "draft", value => parsed.Draft = value)
            ?? ApiJson.ReadObject(root, "expertLayers", value => parsed.ExpertLayers = value)
            ?? ApiJson.ReadBool(root, "optimizations", value => parsed.Optimizations = value)
            ?? ApiJson.ReadString(root, "specType", value => parsed.SpecType = value)
            ?? ApiJson.ReadInt(root, "moeCacheMib", value => parsed.MoeCacheMib = value);
        if (error != null) return error;

        if (parsed.MoeCacheMib < 0) return "moeCacheMib must be 0 or more";
        if (parsed.SpecType != null && Speculation.CheckMode(parsed.SpecType) is { } problem) return $"specType: {problem}";

        options = parsed;
        return null;
    }

    public OptimizationOverrides Overrides => new(Optimizations, SpecType, MoeCacheMib);

    /// <summary>
    /// Why the optimization fields cannot be honoured for this launch, or null when they can. What a request
    /// names is either done or refused, while configured values are skipped where they do not apply.
    /// </summary>
    public string? CheckOptimizations(LaunchPlan plan, GgufMetadata? model, bool hasDraft)
    {
        if (!plan.Optimizations.Enabled)
        {
            if (SpecType != null && !OptimizationsConfig.IsWord(SpecType, "auto", "off", "none")) return "specType needs optimizations, which are off for this launch";
            if (MoeCacheMib > 0) return "moeCacheMib needs optimizations, which are off for this launch";
            return null;
        }

        if (SpecType != null && Speculation.CheckRequest(SpecType, model, hasDraft) is { } problem) return problem;
        if (MoeCacheMib > 0)
        {
            if (model is not { IsMoe: true }) return "moeCacheMib needs a mixture-of-experts model";
            if (!plan.WantsMoeCache(model)) return "moeCacheMib needs a ticked GPU, and cannot be combined with splitMode \"tensor\"";
        }
        return null;
    }
}

/// <summary>Body of POST /control/fit. Only the path is required.</summary>
public sealed class ApiFitOptions
{
    public string Path { get; private set; } = "";
    public JsonElement? Devices { get; private set; }

    /// <summary>Vision projector the launch will load, so the estimate can keep room for it.</summary>
    public string? Mmproj { get; private set; }

    /// <summary>Draft model the launch will load, likewise.</summary>
    public string? Draft { get; private set; }

    /// <summary>Whether to size an optimized or a raw launch. Null follows the config.</summary>
    public bool? Optimizations { get; private set; }

    /// <summary>Reads a request body. Returns a message for the caller when it is malformed, else null.</summary>
    public static string? TryParse(string body, out ApiFitOptions? options)
    {
        options = null;
        if (!ApiJson.TryParseObject(body, out var root))
        {
            return "body must be a JSON object like {\"path\":\"...\"}";
        }

        if (!root.TryGetProperty("path", out var path) || path.ValueKind != JsonValueKind.String ||
            string.IsNullOrWhiteSpace(path.GetString()))
        {
            return "body must contain a non-empty \"path\" string";
        }

        var parsed = new ApiFitOptions { Path = path.GetString()! };
        var error = ApiJson.ReadObject(root, "devices", value => parsed.Devices = value)
            ?? ApiJson.ReadString(root, "mmproj", value => parsed.Mmproj = value)
            ?? ApiJson.ReadString(root, "draft", value => parsed.Draft = value)
            ?? ApiJson.ReadBool(root, "optimizations", value => parsed.Optimizations = value);
        if (error != null) return error;

        options = parsed;
        return null;
    }
}

/// <summary>
/// Readers for optional JSON fields. Each leaves the target alone when the field is missing or null, and
/// returns a message instead of throwing when it has the wrong type.
/// </summary>
internal static class ApiJson
{
    public static bool TryParseObject(string body, out JsonElement root)
    {
        root = default;
        if (string.IsNullOrWhiteSpace(body))
        {
            return false;
        }

        try
        {
            using var document = JsonDocument.Parse(body);
            if (document.RootElement.ValueKind != JsonValueKind.Object)
            {
                return false;
            }

            // Clone: the JsonDocument is disposed when this method returns.
            root = document.RootElement.Clone();
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    public static string? ReadString(JsonElement root, string name, Action<string?> set)
    {
        if (!TryGet(root, name, out var element)) return null;
        if (element.ValueKind != JsonValueKind.String) return $"{name} must be a string";
        set(element.GetString());
        return null;
    }

    public static string? ReadObject(JsonElement root, string name, Action<JsonElement> set)
    {
        if (!TryGet(root, name, out var element)) return null;
        if (element.ValueKind != JsonValueKind.Object) return $"{name} must be an object";
        set(element);
        return null;
    }

    public static string? ReadInt(JsonElement root, string name, Action<int> set)
    {
        if (!TryGet(root, name, out var element)) return null;
        if (element.ValueKind != JsonValueKind.Number || !element.TryGetInt32(out var number)) return $"{name} must be an integer";
        set(number);
        return null;
    }

    public static string? ReadBool(JsonElement root, string name, Action<bool> set)
    {
        if (!TryGet(root, name, out var element)) return null;
        if (element.ValueKind is not (JsonValueKind.True or JsonValueKind.False)) return $"{name} must be true or false";
        set(element.GetBoolean());
        return null;
    }

    private static bool TryGet(JsonElement root, string name, out JsonElement element)
        => root.TryGetProperty(name, out element) && element.ValueKind != JsonValueKind.Null;
}
