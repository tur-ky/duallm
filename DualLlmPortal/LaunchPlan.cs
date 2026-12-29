using System.Globalization;
using System.Text;

namespace DualLlmPortal;

/// <summary>What the user ticked: which devices, and how many MoE expert layers go to each RAM device.</summary>
public sealed class LaunchSelection
{
    public HashSet<string> DeviceIds { get; init; } = new();

    /// <summary>RAM device id -> number of expert layers to place there. Missing means 0.</summary>
    public Dictionary<string, int> ExpertLayers { get; init; } = new();

    public int LayersFor(string deviceId) => ExpertLayers.TryGetValue(deviceId, out var n) ? Math.Max(0, n) : 0;
}

/// <summary>A device as llama.cpp will see it: the name --device takes, and the RPC endpoint behind it.</summary>
/// <param name="IndexInWorker">
/// The device's position among those its worker serves. Buffer types are named by it ("RPC0[endpoint]"),
/// unlike the device name, whose number counts across all workers. They are not interchangeable.
/// </param>
public sealed record PlannedDevice(DeviceConfig Config, string Name, string? Endpoint, int IndexInWorker = 0);

/// <summary>
/// One ggml-rpc-server process on a host and the devices it serves: a single device, or several GPUs of
/// the same host. Data moving between two devices of one worker stays on that machine; between two
/// workers it travels to this PC and back, even when both run on the same host.
/// </summary>
public sealed class RpcWorker
{
    public RpcWorker(HostConfig host, IReadOnlyList<DeviceConfig> devices)
    {
        Host = host;
        Devices = devices;
    }

    public HostConfig Host { get; }

    /// <summary>The served devices, in the order the worker lists them to llama.cpp.</summary>
    public IReadOnlyList<DeviceConfig> Devices { get; }

    public int Port => Devices[0].Port;
    public string Endpoint => $"{Host.Address}:{Port}";
    public bool ServesGpus => Devices[0].IsGpu;
    public string Label => string.Join(" + ", Devices.Select(d => d.Label));
    public string ExtraArgs => (Devices[0].ExtraArgs ?? "").Trim();

    /// <summary>The only cards the worker may see, or null for a RAM worker.</summary>
    public string? CudaVisibleDevices
        => ServesGpus ? string.Join(",", VisibleIndices) : null;

    /// <summary>
    /// The worker's -d value, or null to serve whatever it can see. CUDA_VISIBLE_DEVICES renumbers the
    /// cards it lets through from 0 in the order it names them, so this counts ranks, not nvidia-smi indices.
    /// </summary>
    public string? DeviceArgument
    {
        get
        {
            if (!ServesGpus) return "CPU";   // the CPU backend publishes the host's system memory
            if (Devices.Count == 1) return null;

            var visible = VisibleIndices.ToList();
            return string.Join(",", Devices.Select(d => $"CUDA{visible.IndexOf(d.CudaIndex)}"));
        }
    }

    private IEnumerable<int> VisibleIndices => Devices.Select(d => d.CudaIndex).Order();

    /// <summary>
    /// Groups remote devices into workers. With <paramref name="unified"/>, GPUs of one host whose
    /// extraArgs agree share the first one's port. RAM keeps its own worker: a copy between a card and
    /// system memory goes over the network either way, so sharing one gains nothing.
    /// </summary>
    public static IReadOnlyList<RpcWorker> Group(PortalConfig config, IEnumerable<DeviceConfig> devices, bool unified)
    {
        var groups = new List<(HostConfig Host, List<DeviceConfig> Devices)>();
        foreach (var device in devices.Where(d => !d.IsLocal))
        {
            var host = config.HostOf(device)!;
            var shared = unified && CanShareWorker(device)
                ? groups.FirstOrDefault(g => g.Host == host && CanShareWorker(g.Devices[0]) &&
                                             ExtraArgsOf(g.Devices[0]) == ExtraArgsOf(device)).Devices
                : null;
            if (shared != null) shared.Add(device);
            else groups.Add((host, new List<DeviceConfig> { device }));
        }
        return groups.Select(g => new RpcWorker(g.Host, g.Devices)).ToList();

        static string ExtraArgsOf(DeviceConfig device) => (device.ExtraArgs ?? "").Trim();

        // extraArgs that pick the worker's devices themselves would clash with the shared worker's -d.
        static bool CanShareWorker(DeviceConfig device)
            => device.IsGpu && !ExtraArgsOf(device).Split(' ').Any(word => word is "-d" or "--device");
    }
}

/// <summary>
/// Turns a selection of devices into the pieces of a llama-server command line, and nothing else:
/// no processes, no UI. The ordering rules below are load-bearing, so they live in one place where
/// they can be tested rather than being re-derived by every caller.
/// </summary>
public sealed class LaunchPlan
{
    // llama.cpp's own expert-tensor pattern, copied verbatim from common/common.h
    // (LLM_FFN_EXPS_REGEX) so that an offload here selects exactly the tensors -ncmoe would.
    private const string FfnExpsRegex = @"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

    private readonly PortalConfig _config;
    private readonly LaunchSelection _selection;

    /// <summary>The optimizations this launch runs with.</summary>
    public OptimizationSettings Optimizations { get; }

    /// <summary>Everything ticked, in config order, including this PC's RAM.</summary>
    public IReadOnlyList<DeviceConfig> Ticked { get; }

    /// <summary>What the launch uses, in config order: all of <see cref="Ticked"/> unless it was restricted.</summary>
    public IReadOnlyList<DeviceConfig> Selected { get; }

    /// <summary>The devices passed to --device, in the order llama.cpp should fill them.</summary>
    public IReadOnlyList<PlannedDevice> Devices { get; }

    /// <summary>The RPC workers this launch needs, in --rpc order.</summary>
    public IReadOnlyList<RpcWorker> Workers { get; }

    /// <summary>
    /// Endpoints for --rpc. ggml numbers RPC devices RPC0, RPC1… through these in order, counting every
    /// device a worker serves, including one this launch does not use.
    /// </summary>
    public IReadOnlyList<string> RpcEndpoints { get; }

    /// <summary>
    /// Value for CUDA_VISIBLE_DEVICES. "-1" is not an index: the CUDA runtime stops enumerating at
    /// the first invalid entry, so the process sees no local CUDA device at all. That is what
    /// unticking every local GPU needs, because --device alone would still let the CUDA backend open
    /// a context on the card and hold a few hundred MiB for nothing.
    /// </summary>
    public string CudaVisibleDevices { get; }

    /// <summary>True when this PC's RAM is ticked: layers may spill onto the local CPU (-ngl auto).</summary>
    public bool UsesLocalRam { get; }

    public bool AnyLocalGpu { get; }
    public bool AnyRemote => RemoteHosts.Count > 0;
    public bool AnyRemoteGpu { get; }
    public IReadOnlyList<HostConfig> RemoteHosts { get; }

    private LaunchPlan(PortalConfig config, LaunchSelection selection, OptimizationSettings optimizations,
                       IReadOnlyCollection<string>? used = null)
    {
        _config = config;
        _selection = selection;
        Optimizations = optimizations;

        Ticked = config.Devices.Where(d => selection.DeviceIds.Contains(d.Id)).ToList();
        Selected = used == null ? Ticked : Ticked.Where(d => used.Contains(d.Id)).ToList();

        // Local cards are renumbered by CUDA_VISIBLE_DEVICES in ascending index order, whatever order
        // they are listed in, so the "CUDAn" a card ends up with is its rank among the ticked ones.
        var localGpus = Selected.Where(d => d.IsLocal && d.IsGpu).OrderBy(d => d.CudaIndex).ToList();
        CudaVisibleDevices = localGpus.Count == 0
            ? "-1"
            : string.Join(",", localGpus.Select(d => d.CudaIndex));
        AnyLocalGpu = localGpus.Count > 0;

        // Workers are grouped from everything ticked, not just the devices in use. A launch that turns out
        // to need fewer cards can then reuse the worker that is already up instead of restarting it.
        Workers = RpcWorker.Group(config, Ticked, optimizations.UnifiedRpcPerHost)
            .Where(worker => worker.Devices.Any(Selected.Contains))
            .ToList();

        var remote = new Dictionary<string, PlannedDevice>();
        var rpcNumber = 0;
        foreach (var worker in Workers)
        {
            for (var i = 0; i < worker.Devices.Count; i++)
            {
                var device = worker.Devices[i];
                remote[device.Id] = new PlannedDevice(device, $"RPC{rpcNumber++}", worker.Endpoint, i);
            }
        }

        // Local RAM is missing here on purpose: it is not a llama.cpp device but -ngl auto / -ncmoe.
        Devices = Selected
            .Where(d => !d.IsLocal || d.IsGpu)
            .Select(d => d.IsLocal ? new PlannedDevice(d, $"CUDA{localGpus.IndexOf(d)}", null) : remote[d.Id])
            .ToList();
        RpcEndpoints = Workers.Select(w => w.Endpoint).ToList();
        UsesLocalRam = Selected.Any(d => d.IsLocal && d.IsRam);
        AnyRemoteGpu = Selected.Any(d => !d.IsLocal && d.IsGpu);
        RemoteHosts = Selected.Where(d => !d.IsLocal).Select(d => config.HostOf(d)!).Distinct().ToList();
    }

    /// <summary>
    /// The plan for a selection. Without <paramref name="optimizations"/> the configured ones apply.
    /// </summary>
    public static LaunchPlan Build(PortalConfig config, LaunchSelection selection, OptimizationSettings? optimizations = null)
        => new(config, selection, optimizations ?? OptimizationSettings.Resolve(config.LlamaServer));

    /// <summary>
    /// The same launch on only some of its ticked devices. Workers keep the shape they have for the full
    /// set, so the plans of one selection can all be measured against the same running workers.
    /// </summary>
    public LaunchPlan RestrictTo(IEnumerable<string> deviceIds)
        => new(_config, _selection, Optimizations, deviceIds.ToHashSet());

    /// <summary>
    /// Smaller device sets worth trying before the full one, smallest first: this PC's GPUs, then one more
    /// remote GPU at a time in config order. None of them uses RAM, so a model that fits one runs entirely
    /// in VRAM. Empty when there is nothing to leave out, or when the user placed expert layers by hand.
    /// </summary>
    public IReadOnlyList<LaunchPlan> SmallerPlans()
    {
        var smaller = new List<LaunchPlan>();
        if (!Optimizations.AutoPruneDevices || Optimizations.MoeCacheRequested || PlacesExpertsByHand)
        {
            return smaller;
        }

        var used = Selected.Where(d => d.IsLocal && d.IsGpu).Select(d => d.Id).ToList();
        if (used.Count > 0) AddIfSmaller();
        foreach (var gpu in Selected.Where(d => !d.IsLocal && d.IsGpu))
        {
            used.Add(gpu.Id);
            AddIfSmaller();
        }
        return smaller;

        void AddIfSmaller()
        {
            if (used.Count < Selected.Count) smaller.Add(RestrictTo(used));
        }
    }

    internal bool PlacesExpertsByHand => Selected.Any(d => d.IsRam && _selection.LayersFor(d.Id) > 0);

    /// <summary>
    /// True when a mixture-of-experts model that does not fit in VRAM should keep its experts in this PC's
    /// RAM behind a VRAM cache, rather than let llama.cpp move whole layers to the CPU.
    /// </summary>
    public bool WantsMoeCache(GgufMetadata? model)
    {
        if (!Optimizations.MoeCacheAllowed || model is not { IsMoe: true } || !Devices.Any(d => d.Config.IsGpu)) return false;
        if (EffectiveSplitMode == "tensor") return false;   // llama-server refuses the combination
        if (Optimizations.MoeCacheRequested) return true;
        // Local-only GPU runs automatically fall back to dynamic MoE expert caching when an MoE overflows
        // local VRAM (even if RAM was not explicitly ticked), rather than failing or WDDM-paging.
        if (!AnyRemote && AnyLocalGpu) return true;
        return UsesLocalRam && Optimizations.MoeCacheMib != null;
    }

    /// <summary>
    /// The arguments that keep expert tensors in this PC's RAM. The user's own layer count wins; then an
    /// automatically chosen layer count for multi-GPU MoE balancing; without either, the cache takes all experts.
    /// </summary>
    private string LocalExpertArguments(bool withMoeCache, int autoLocalExpertLayers = 0)
    {
        // -ncmoe moves just the expert tensors of the first N layers to this PC's RAM, rather than
        // whole layers the way a lower -ngl would. An offloaded layer reads all of its experts per
        // token; an offloaded expert set is read only as far as the router activates, so for MoE
        // models this trades a lot of VRAM for far less bandwidth.
        var layers = LocalExpertLayers > 0 ? LocalExpertLayers : Math.Max(0, autoLocalExpertLayers);
        return layers > 0 ? $" -ncmoe {layers}" : withMoeCache ? " -cmoe" : "";
    }

    private int LocalExpertLayers
        => Selected.Where(d => d.IsLocal && d.IsRam).Sum(d => _selection.LayersFor(d.Id));

    /// <summary>
    /// The split mode to name, or null for llama.cpp's own (by layer). Row and tensor splitting exchange
    /// data between the cards inside every layer, which a network link or a CPU layer cannot keep up with.
    /// On a local multi-GPU machine (no RPC, no local RAM), "auto" selects "tensor" (measured 2.1x prefill
    /// and +46% decode on dual-GPU PCIe setups).
    /// </summary>
    private string? EffectiveSplitMode
    {
        get
        {
            if (!Optimizations.Enabled || AnyRemote || UsesLocalRam || Devices.Count <= 1) return null;
            if (Optimizations.SplitMode is "row" or "tensor") return Optimizations.SplitMode;
            if (Optimizations.SplitMode == "auto") return "tensor";
            return null;
        }
    }

    /// <summary>The -devd value for a draft model, or null to let it spread over the launch's devices.</summary>
    public string? DraftDeviceName
    {
        get
        {
            if (!Optimizations.Enabled) return null;
            if (OptimizationsConfig.IsWord(Optimizations.DraftDevice, "none")) return "none";

            // A draft proposes tokens one small step at a time, so on a remote card every step would wait
            // for the network.
            var named = Devices.FirstOrDefault(d => d.Config.Id == Optimizations.DraftDevice ||
                string.Equals(d.Name, Optimizations.DraftDevice, StringComparison.OrdinalIgnoreCase));
            return (named ?? Devices.FirstOrDefault(d => d.Config.IsLocal))?.Name;
        }
    }

    /// <summary>
    /// Checks the selection for the mistakes that would otherwise surface only after the setup page is
    /// gone, as an opaque llama-server failure. Returns a readable message, or null when it is fine.
    /// </summary>
    public static string? Validate(PortalConfig config, LaunchSelection selection)
    {
        if (!config.Devices.Any(d => selection.DeviceIds.Contains(d.Id)))
        {
            return "No devices are ticked, so there is nowhere to put the model. Tick at least one.";
        }

        foreach (var (id, layers) in selection.ExpertLayers)
        {
            if (layers < 0)
            {
                return "Expert layers must be a whole number, or 0 to keep them on the GPUs.";
            }

            if (layers == 0) continue;

            var device = config.FindDevice(id);
            if (device == null || !device.IsRam)
            {
                return $"Expert layers can only go to a RAM device (\"{id}\" is not one).";
            }

            // Offloading to a device that was never started fails at argument parsing (remote) or is
            // silently obeyed against the user's own tick (local), so both are refused here.
            if (!selection.DeviceIds.Contains(id))
            {
                return $"Expert layers are set to go to \"{device.Label}\", but it is not ticked. " +
                       "Tick it, or set that layer count back to 0.";
            }
        }

        return null;
    }

    /// <summary>
    /// Fallback last-GPU tensor-split discount in MiB when model metadata is unavailable.
    /// </summary>
    public const double DefaultLastGpuReserveMib = 512;

    /// <summary>
    /// Computes a llama.cpp <c>-ts</c> split proportional to each GPU's usable memory (<paramref name="usableMib"/>),
    /// discounting the last GPU by <paramref name="lastGpuReserveMib"/> so the output projection and logits
    /// compute buffer (<c>dev_output</c>, which llama.cpp places on the final GPU while keeping
    /// <c>token_embd</c> on the CPU) do not crowd it, optionally boosting the first GPU by
    /// <paramref name="firstGpuExtraWeightMib"/> when <c>-ncmoe</c> frees expert weights from its first layers,
    /// and reserving 0 for RAM devices. Returns null when fewer than two GPUs are selected or any GPU lacks a reading.
    /// </summary>
    public static string? BuildTensorSplit(IReadOnlyList<(bool IsRam, double UsableMib)> devices,
                                           double lastGpuReserveMib = DefaultLastGpuReserveMib,
                                           double firstGpuExtraWeightMib = 0)
    {
        if (devices.Count(d => !d.IsRam) < 2)
        {
            return null;
        }
        if (devices.Any(d => !d.IsRam && d.UsableMib <= 0))
        {
            return null;
        }

        var firstGpuIndex = -1;
        var lastGpuIndex = -1;
        for (var i = 0; i < devices.Count; i++)
        {
            if (!devices[i].IsRam)
            {
                if (firstGpuIndex < 0) firstGpuIndex = i;
                lastGpuIndex = i;
            }
        }

        var boost = Math.Max(0, firstGpuExtraWeightMib);
        var reserve = Math.Max(0, lastGpuReserveMib);
        return string.Join(",", devices.Select((d, index) =>
        {
            if (d.IsRam) return "0";
            var weight = d.UsableMib;
            if (index == firstGpuIndex && boost > 0)
            {
                weight += boost;
            }
            if (index == lastGpuIndex && reserve > 0 && weight > 512)
            {
                weight = Math.Max(512, weight - reserve);
            }
            return Math.Max(1, (long)Math.Round(weight)).ToString();
        }));
    }

    /// <summary>The llama-server command line, in the order llama.cpp needs it.</summary>
    /// <param name="specTypes">The --spec-type value from <see cref="Speculation.Resolve"/>.</param>
    /// <param name="moeCacheMib">Size of the expert cache, or null to run without one.</param>
    /// <param name="autoLocalExpertLayers">Minimal <c>-ncmoe</c> layers chosen automatically when multi-GPU VRAM is tight.</param>
    public string BuildArguments(string modelPath, int contextSize, bool jinja, string? mmprojPath = null,
                                 string? draftPath = null, string? modelArchitecture = null,
                                 string? tensorSplit = null, string? specTypes = null, int? moeCacheMib = null,
                                 bool isAssistantDraft = false, int autoLocalExpertLayers = 0)
    {
        var llama = _config.LlamaServer;

        // -ngl is the "this PC's RAM" box. "auto" lets llama.cpp measure free memory on each ticked
        // device, offload as many layers as fit and leave the remainder to the local CPU. 999 assigns
        // every layer to a ticked non-CPU device instead; where they cannot hold it a remote device
        // fails the load outright, while a local Windows card may quietly page the excess through
        // system RAM (WDDM oversubscription) - the same memory "auto" would have used, reached the slow
        // way. An expert cache needs 999: only layers on a GPU can use it, and their experts are what
        // moves to RAM. -c is explicit because llama-server otherwise falls back to a 4096-token context
        // and refuses any longer prompt.
        //
        // A quantised cache needs flash attention, so -fa on is not optional.
        var overflows = UsesLocalRam && moeCacheMib == null;
        var args = new StringBuilder();
        args.Append($"-m \"{modelPath}\" -ngl {(overflows ? "auto" : "999")} -c {contextSize} -fa on ");
        args.Append(Optimizations.MemoryArguments);
        if (Optimizations.ServerArguments.Length > 0)
        {
            args.Append($" {Optimizations.ServerArguments}");
        }
        args.Append($" --host {llama.BindAddress} --port {llama.Port}");

        args.Append(PlacementArguments);

        // llama.cpp gives up on "-ngl auto" when it also gets a -ts, and then puts every layer on the
        // GPUs. Raw mode keeps the pair because it promises the plain command line.
        if (!string.IsNullOrWhiteSpace(tensorSplit) && !(Optimizations.Enabled && overflows))
        {
            args.Append($" -ts {tensorSplit.Trim()}");
        }

        args.Append(LocalExpertArguments(withMoeCache: moeCacheMib != null, autoLocalExpertLayers: autoLocalExpertLayers));
        if (moeCacheMib != null)
        {
            args.Append($" --moe-cache-mib {moeCacheMib} --moe-cache-cpu-share ");
            args.Append(Optimizations.MoeCacheCpuShare.ToString("0.0##", CultureInfo.InvariantCulture));
        }

        // The same idea aimed at a remote RAM device. -ot has no range syntax, so one rule per layer,
        // mirroring how llama.cpp expands -ncmoe. Each block starts where the previous one stopped
        // (-ncmoe always claims layers 0..N-1), so the settings compose instead of fighting over the
        // same tensors. Batched prefill suffers more than generation here, because a large batch
        // activates most experts and loses the sparsity this relies on.
        var rules = new List<string>();
        var nextLayer = LocalExpertLayers;
        foreach (var planned in Devices.Where(d => d.Config.IsRam))
        {
            var count = _selection.LayersFor(planned.Config.Id);
            for (var i = 0; i < count; i++)
            {
                rules.Add($"blk\\.{nextLayer + i}{FfnExpsRegex}=RPC{planned.IndexInWorker}[{planned.Endpoint}]");
            }
            nextLayer += count;
        }
        if (rules.Count > 0)
        {
            args.Append($" -ot \"{string.Join(",", rules)}\"");
        }

        // --jinja turns on Jinja chat templating, which tool / function calling needs.
        if (jinja)
        {
            args.Append(" --jinja");
        }

        // --mmproj loads the CLIP vision encoder that makes a multimodal model accept image input.
        // The projector's file name contains "mmproj", which is how scanning hides it from the
        // selectable model list (it has no language model inside).
        if (!string.IsNullOrWhiteSpace(mmprojPath))
        {
            args.Append($" --mmproj \"{mmprojPath}\"");
        }

        // Speculative decoding: a small draft model, the main model's own prediction head or a lookup in
        // the text so far proposes tokens that the main model then verifies in one batch.
        if (!string.IsNullOrWhiteSpace(draftPath))
        {
            args.Append($" --model-draft \"{draftPath}\"");
            if (DraftDeviceName is { } draftDevice && !isAssistantDraft)
            {
                args.Append($" -devd {draftDevice}");
                if (draftDevice != "none") args.Append(" -ngld all");
            }
        }
        if (!string.IsNullOrWhiteSpace(specTypes))
        {
            args.Append($" --spec-type {specTypes}");
        }

        var extraArguments = llama.ExtraArgumentsFor(modelArchitecture);
        if (extraArguments.Length > 0)
        {
            args.Append(' ').Append(extraArguments);
        }

        return args.ToString();
    }

    /// <summary>
    /// The llama-fit-params command line that prints how much memory this launch would take per device at
    /// one context size. It has to mirror the launch: same cache types, slots, devices and order.
    ///
    /// -ngl is 999 even when this PC's RAM is ticked, because the question is always whether everything
    /// fits in VRAM. The tool knows none of llama-server's own options and exits when it meets one.
    /// </summary>
    /// <param name="expertsInRam">Measure with the experts in RAM, to find what an expert cache could use.</param>
    /// <param name="localExpertLayers">Optional <c>-ncmoe N</c> layer count to measure partial expert offload.</param>
    public string BuildProbeArguments(string modelPath, int contextSize, string? tensorSplit = null,
                                      bool expertsInRam = false, int localExpertLayers = 0)
    {
        var args = new StringBuilder();
        args.Append($"-m \"{modelPath}\" -c {contextSize} -ngl 999 -fa on {Optimizations.MemoryArguments} -fitp on");
        args.Append(PlacementArguments);
        if (!string.IsNullOrWhiteSpace(tensorSplit))
        {
            args.Append($" -ts {tensorSplit.Trim()}");
        }
        if (expertsInRam || localExpertLayers > 0)
        {
            args.Append(LocalExpertArguments(withMoeCache: expertsInRam, autoLocalExpertLayers: localExpertLayers));
        }
        return args.ToString();
    }

    /// <summary>--rpc, --device and -sm.</summary>
    private string PlacementArguments
    {
        get
        {
            var args = new StringBuilder();

            // --rpc MUST stay ahead of --device, -devd and -ot. llama.cpp resolves a device name and an
            // -ot buffer type against the devices it knows at the moment it parses that argument, and the
            // remote devices only exist once --rpc has been handled. Put any of them first and it dies
            // with "invalid device: RPC0" listing only CPU and CUDA0 - which reads like the name is wrong
            // when the order is.
            if (RpcEndpoints.Count > 0)
            {
                args.Append($" --rpc {string.Join(",", RpcEndpoints)}");
            }

            // --device names exactly the devices in use, so the tick boxes are the whole truth about where
            // the model can go. "none" is llama.cpp's own spelling for "offload nowhere", the honest
            // translation of ticking only this PC's RAM.
            args.Append(Devices.Count > 0
                ? $" --device {string.Join(",", Devices.Select(d => d.Name))}"
                : " --device none");

            if (EffectiveSplitMode is { } splitMode)
            {
                args.Append($" -sm {splitMode}");
            }
            return args.ToString();
        }
    }
}
