using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace DualLlmPortal
{
    /// <summary>One device the model may be placed on, as llama.cpp names it.</summary>
    public sealed class EstimatorDevice
    {
        /// <summary>llama.cpp's device name: "CUDA0", "RPC0", "RPC1"…</summary>
        public string Name { get; init; } = "";

        /// <summary>How the device is described to the user, e.g. "RTX 3070".</summary>
        public string Label { get; init; } = "";

        /// <summary>
        /// True for a system-RAM device. It stays in --device so the estimate places weights as the run
        /// will, but it is not a card that can run out of memory in the same way, so it is never the
        /// limiting device.
        /// </summary>
        public bool IsRam { get; init; }

        /// <summary>Free VRAM in MiB, measured just before the estimate. -1 when it could not be read.</summary>
        public double FreeMib { get; set; } = -1;

        /// <summary>
        /// Headroom to leave on this device on top of what llama.cpp projects, in MiB.
        ///
        /// This is not slack for a bad projection -- the projection is good. Measured on a 15.46 GB
        /// model at 76,288 tokens: llama.cpp was told 9,986 MiB and took 9,936. The margin is for the
        /// *other* things on the card. Over the same run, desktop applications grew by 284 MiB between
        /// the estimate and the load, which is why the card driving the display gets a bigger cushion
        /// than a remote one that only ever runs a worker.
        /// </summary>
        public double MarginMib { get; init; } = 512;

        /// <summary>
        /// Estimate of what the launch puts on this device beside the main model, in MiB: a vision
        /// projector, a draft model. llama-fit-params measures the main model alone.
        /// </summary>
        public double ReservedMib { get; set; }

        /// <summary>The part of that which grows with the context: a draft's own KV cache, in MiB per token.</summary>
        public double ReservedMibPerToken { get; set; }

        /// <summary>What the main model may use at best, or -1 when the free memory is unknown.</summary>
        public double UsableMib => FreeMib >= 0 ? FreeMib - MarginMib - ReservedMib : -1;
    }

    public sealed class ContextEstimate
    {
        /// <summary>Largest context that fits in VRAM on every selected device, 0 when unknown.</summary>
        public int MaxContext { get; init; }

        /// <summary>The device that ran out first, for the explanation line.</summary>
        public string LimitingDevice { get; init; } = "";

        /// <summary>Cost of one token of context, summed over the devices, in KiB. For the caption.</summary>
        public double KibPerToken { get; init; }

        public string? Error { get; init; }

        /// <summary>Host RAM estimated by llama-fit-params (model + context + compute), in MiB. 0 when unread.</summary>
        public double HostMib { get; init; }

        /// <summary>Total GPU-resident model weights at the low probe, in MiB. 0 when unread.</summary>
        public double GpuModelMib { get; init; }
    }

    /// <summary>Whether a launch fits at one context size, and what it would leave free.</summary>
    /// <param name="Fits">False as well when it could not be measured.</param>
    /// <param name="SpareMib">
    /// Memory left per GPU after the model, reservations and margins, by llama.cpp device name. Negative
    /// where it does not fit; empty when nothing could be measured.
    /// </param>
    public sealed record FitCheck(bool Fits, IReadOnlyDictionary<string, double> SpareMib,
                                  double HostMib = 0, double GpuModelMib = 0)
    {
        public static readonly FitCheck Unknown = new(false, new Dictionary<string, double>());
    }

    /// <summary>Minimal <c>-ncmoe</c> layer count and rebalanced <c>-ts</c> that fit a multi-GPU MoE launch.</summary>
    public sealed record ExpertOffloadPlan(int Layers, string? TensorSplit, FitCheck Check);

    /// <summary>
    /// Works out how much context actually fits, by asking llama.cpp rather than reimplementing its
    /// memory model.
    ///
    /// llama-fit-params -fitp on prints, per device, the MiB it estimates for (model, context,
    /// compute) at a given -c. Everything but the weights is linear in the context length -- measured:
    /// a 9B at -c 4096/8192/16384/65536 reports 118/186/322/1138 MiB of context,
    /// exactly 0.0166 MiB per token with a fixed 50 MiB base. So two probes at two context sizes pin
    /// down a straight line per device, and the largest context that fits solves in closed form. That
    /// beats reimplementing the sizing in C#, which would have to special-case MLA (no V cache at all)
    /// and sliding-window attention, and would silently drift from llama.cpp on the next update.
    ///
    /// The compute buffer is folded into the same line rather than treated as fixed: it grows with
    /// context too on some devices (RPC0 went 92 -> 376 MiB over the same sweep).
    /// </summary>
    public static class ContextEstimator
    {
        // The two probe points. Far enough apart that the per-MiB rounding in the tool's output does
        // not distort the slope, and both cheap -- neither allocates anything, they only estimate.
        private const int ProbeLow = 4096;
        private const int ProbeHigh = 65536;

        // A probe only reads headers and asks each device a few questions. One that takes this long is
        // stuck: a worker answers one client at a time, and leaves the next one waiting without a word.
        private static readonly TimeSpan ProbeTimeout = TimeSpan.FromMinutes(2);

        // Contexts offered when they fit. Values people actually use, rather than a smooth sweep.
        private static readonly int[] Ladder =
        {
            2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304,
            131072, 196608, 262144, 393216, 524288, 786432, 1048576,
        };

        private static readonly Regex FitLineRegex =
            new(@"^\s*(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", RegexOptions.Compiled);

        /// <summary>
        /// Builds the list to show, given a ceiling and the model's own training context.
        /// Always ends with the ceiling itself, so the largest usable value is one click away even
        /// when it falls between ladder steps.
        /// </summary>
        public static List<int> BuildOptions(int ceiling, uint trainingContext)
        {
            if (trainingContext > 0 && trainingContext < ceiling)
            {
                // Past the training context llama.cpp still runs but the model degrades, so there is
                // no reason to offer it -- the VRAM is better spent on nothing at all.
                ceiling = (int)trainingContext;
            }

            var options = Ladder.Where(v => v <= ceiling).ToList();

            // Round down to a multiple of 256: llama.cpp pads the KV cache and a ragged number here
            // reads like false precision.
            var rounded = ceiling / 256 * 256;
            if (rounded > 0 && !options.Contains(rounded))
            {
                options.Add(rounded);
            }

            options.Sort();
            return options;
        }

        /// <summary>The -ts value for a launch on these devices; null when llama.cpp should decide.</summary>
        public static string? TensorSplitFor(IReadOnlyList<EstimatorDevice> devices,
                                             double lastGpuReserveMib = LaunchPlan.DefaultLastGpuReserveMib,
                                             double firstGpuExtraWeightMib = 0)
            => LaunchPlan.BuildTensorSplit(devices.Select(d => (d.IsRam, d.UsableMib)).ToList(),
                                           lastGpuReserveMib, firstGpuExtraWeightMib);

        /// <summary>
        /// Share of total physical RAM an automatic Host-RAM offload may claim before risking heavy
        /// OS pagefile thrashing (24 GiB on a 32 GiB machine).
        /// </summary>
        public const double AutoHostRamShare = 0.75;

        /// <summary>True when <paramref name="hostMib"/> fits comfortably in physical RAM without swapping.</summary>
        public static bool FitsInPhysicalRam(double hostMib, double totalPhysicalRamMib)
            => totalPhysicalRamMib <= 0 || hostMib <= totalPhysicalRamMib * AutoHostRamShare;

        /// <summary>
        /// Formats explicit per-device GPU split weights (0 for RAM devices), returning null when fewer
        /// than two GPUs participate.
        /// </summary>
        public static string? FormatWeights(IReadOnlyList<EstimatorDevice> devices, IReadOnlyList<double> weights)
        {
            if (devices.Count(d => !d.IsRam) < 2 || weights.Count != devices.Count) return null;
            return string.Join(",", devices.Select((d, i) => d.IsRam ? "0" : Math.Max(1, (long)Math.Round(weights[i])).ToString()));
        }

        /// <summary>
        /// Adjusts split weights after an unbalanced probe whose total spare VRAM is non-negative,
        /// pulling weight off overflowing GPUs and onto GPUs with spare headroom.
        /// </summary>
        public static double[] RebalanceWeights(IReadOnlyList<EstimatorDevice> devices, IReadOnlyList<double> weights,
                                                IReadOnlyDictionary<string, double> spareMib, double minStepMib)
        {
            var next = new double[weights.Count];
            for (var i = 0; i < devices.Count; i++)
            {
                if (devices[i].IsRam)
                {
                    next[i] = 0;
                    continue;
                }
                var spare = spareMib.GetValueOrDefault(devices[i].Name);
                var delta = spare < 0 ? -Math.Max(-spare, minStepMib) : spare * 0.75;
                next[i] = Math.Max(512, weights[i] + delta);
            }
            return next;
        }

        /// <summary>
        /// Finds the smallest <c>-ncmoe N</c> (and rebalanced <c>-ts</c>) that fits an MoE model on a
        /// multi-GPU plan at <paramref name="contextSize"/> while keeping Host RAM inside physical RAM.
        /// Returns null when no valid offload fits within RAM.
        /// </summary>
        public static async Task<ExpertOffloadPlan?> FindMinimalExpertOffloadAsync(
            string fitParamsExe,
            string modelPath,
            int contextSize,
            LaunchPlan plan,
            IReadOnlyList<EstimatorDevice> devices,
            LlamaServerConfig llama,
            uint blockCount,
            double gpuModelMibAtZero,
            double baseHostMib,
            double totalPhysicalRamMib,
            CancellationToken cancel,
            double lastGpuReserveMib = LaunchPlan.DefaultLastGpuReserveMib)
        {
            if (blockCount < 2 || gpuModelMibAtZero <= 0 || devices.Count(d => !d.IsRam) < 2 || !File.Exists(fitParamsExe))
            {
                return null;
            }

            var perLayerMib = gpuModelMibAtZero / blockCount;
            if (perLayerMib <= 0) return null;

            var maxLayers = (int)blockCount - 1;
            if (totalPhysicalRamMib > 0)
            {
                var ramBudget = totalPhysicalRamMib * AutoHostRamShare;
                var extraRam = ramBudget - baseHostMib;
                if (extraRam < perLayerMib) return null;
                maxLayers = Math.Min(maxLayers, Math.Max(1, (int)Math.Floor(extraRam / perLayerMib)));
            }

            async Task<ExpertOffloadPlan?> TryLayersAsync(int layers)
            {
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

                var weights = new double[devices.Count];
                for (var i = 0; i < devices.Count; i++)
                {
                    if (devices[i].IsRam) continue;
                    var w = devices[i].UsableMib;
                    if (i == firstGpuIndex) w += layers * perLayerMib;
                    if (i == lastGpuIndex && lastGpuReserveMib > 0 && w > 512) w = Math.Max(512, w - lastGpuReserveMib);
                    weights[i] = Math.Max(1, w);
                }

                for (var attempt = 0; attempt < 3; attempt++)
                {
                    var ts = FormatWeights(devices, weights);
                    var args = plan.BuildProbeArguments(modelPath, contextSize, ts, expertsInRam: false, localExpertLayers: layers);
                    var probe = await RunProbeAsync(fitParamsExe, args, llama, plan.CudaVisibleDevices, cancel);
                    if (probe == null || !FitsInPhysicalRam(probe.HostMib, totalPhysicalRamMib)) return null;

                    var check = Compare(devices, probe.GpuTotals, contextSize, probe.HostMib, probe.GpuModelMib);
                    if (check.Fits) return new ExpertOffloadPlan(layers, ts, check);

                    // If total VRAM across all cards is negative, rebalancing cannot make this layer count fit.
                    if (check.SpareMib.Values.Sum() < 0) return null;

                    weights = RebalanceWeights(devices, weights, check.SpareMib, minStepMib: perLayerMib * 0.65);
                }

                return null;
            }

            int lo = 1, hi = maxLayers;
            ExpertOffloadPlan? best = null;
            while (lo <= hi)
            {
                var mid = lo + (hi - lo) / 2;
                var candidate = await TryLayersAsync(mid);
                if (candidate != null)
                {
                    best = candidate;
                    hi = mid - 1;
                }
                else
                {
                    lo = mid + 1;
                }
            }

            return best;
        }

        /// <summary>
        /// Trims 5% off linear extrapolation above 65,536 tokens so minor desktop VRAM jitter or
        /// nonlinear compute-buffer growth does not push a launch over budget.
        /// </summary>
        public static ContextEstimate ApplyHighContextCushion(ContextEstimate estimate)
        {
            if (estimate.Error != null || estimate.MaxContext <= 65536) return estimate;
            return new ContextEstimate
            {
                MaxContext = Math.Max(65536, (int)(estimate.MaxContext * 0.95)),
                LimitingDevice = estimate.LimitingDevice,
                KibPerToken = estimate.KibPerToken,
                HostMib = estimate.HostMib,
                GpuModelMib = estimate.GpuModelMib,
            };
        }

        /// <summary>
        /// True when a working local MoE-cache estimate should be kept over a multi-GPU fallback
        /// that either failed or produced a smaller context window.
        /// </summary>
        public static bool ShouldKeepLocalMoeFallback(ContextEstimate? fullEstimate, ContextEstimate? localCachedFallback)
            => localCachedFallback is { Error: null, MaxContext: > 0 } &&
               (fullEstimate == null || fullEstimate.Error != null || fullEstimate.MaxContext < localCachedFallback.MaxContext);

        /// <summary>
        /// Runs the two probes and solves for the largest context that fits every device.
        /// <paramref name="devices"/> are the plan's devices in order, with FreeMib already measured.
        /// </summary>
        public static async Task<ContextEstimate> EstimateAsync(
            string fitParamsExe,
            string modelPath,
            LaunchPlan plan,
            IReadOnlyList<EstimatorDevice> devices,
            LlamaServerConfig llama,
            CancellationToken cancel,
            bool expertsInRam = false,
            double lastGpuReserveMib = LaunchPlan.DefaultLastGpuReserveMib)
        {
            if (!File.Exists(fitParamsExe))
            {
                return new ContextEstimate { Error = $"llama-fit-params.exe not found at {fitParamsExe}" };
            }

            // No GPU-like device at all: nothing to run out of, so the model's own limit is the limit.
            if (devices.Count == 0)
            {
                return new ContextEstimate { MaxContext = int.MaxValue };
            }

            var tensorSplit = TensorSplitFor(devices, lastGpuReserveMib);
            var low = await RunProbeAsync(
                fitParamsExe, plan.BuildProbeArguments(modelPath, ProbeLow, tensorSplit, expertsInRam), llama, plan.CudaVisibleDevices, cancel);
            var high = low == null ? null : await RunProbeAsync(
                fitParamsExe, plan.BuildProbeArguments(modelPath, ProbeHigh, tensorSplit, expertsInRam), llama, plan.CudaVisibleDevices, cancel);
            if (low == null || high == null)
            {
                return new ContextEstimate { Error = "llama-fit-params did not report any device memory" };
            }

            var solved = Solve(devices, low.GpuTotals, high.GpuTotals);
            return new ContextEstimate
            {
                MaxContext = solved.MaxContext,
                LimitingDevice = solved.LimitingDevice,
                KibPerToken = solved.KibPerToken,
                HostMib = Math.Max(low.HostMib, high.HostMib),
                GpuModelMib = low.GpuModelMib,
            };
        }

        /// <summary>
        /// The largest context every device can hold, from the memory each needs at the two probe sizes.
        /// </summary>
        public static ContextEstimate Solve(IReadOnlyList<EstimatorDevice> devices,
                                            IReadOnlyDictionary<string, double> low,
                                            IReadOnlyDictionary<string, double> high)
        {
            double maxContext = double.MaxValue;
            var limiting = "";
            double totalSlope = 0;

            foreach (var device in devices)
            {
                if (!low.TryGetValue(device.Name, out var atLow) ||
                    !high.TryGetValue(device.Name, out var atHigh))
                {
                    // The tool did not mention this device, which means llama.cpp put nothing on it.
                    // It cannot be the constraint, so it drops out of the minimum.
                    continue;
                }

                // MiB per token, from the two probes. Folding compute in with the context buffer is
                // deliberate: both grow with -c.
                var modelSlope = (atHigh - atLow) / (ProbeHigh - ProbeLow);
                var slope = modelSlope + device.ReservedMibPerToken;
                totalSlope += Math.Max(0, slope);

                if (device.FreeMib < 0)
                {
                    continue;   // could not read this card; do not invent a limit for it
                }

                var budget = device.UsableMib;
                var fixedPart = atLow - modelSlope * ProbeLow;
                var limit = slope <= 0
                    ? (budget >= fixedPart ? double.MaxValue : 0)
                    : (budget - fixedPart) / slope;

                if (limit < maxContext)
                {
                    maxContext = limit;
                    limiting = device.Label;
                }
            }

            if (maxContext == double.MaxValue)
            {
                return new ContextEstimate { MaxContext = int.MaxValue, KibPerToken = totalSlope * 1024 };
            }

            return new ContextEstimate
            {
                MaxContext = (int)Math.Max(0, Math.Min(int.MaxValue, Math.Floor(maxContext))),
                LimitingDevice = limiting,
                KibPerToken = totalSlope * 1024,
            };
        }

        /// <summary>
        /// Checks one context size with a single probe. <paramref name="expertsInRam"/> measures the launch
        /// with a mixture-of-experts model's experts moved to this PC's RAM.
        /// </summary>
        public static async Task<FitCheck> CheckAsync(
            string fitParamsExe,
            string modelPath,
            int contextSize,
            LaunchPlan plan,
            IReadOnlyList<EstimatorDevice> devices,
            LlamaServerConfig llama,
            bool expertsInRam,
            CancellationToken cancel,
            double lastGpuReserveMib = LaunchPlan.DefaultLastGpuReserveMib)
        {
            if (devices.Count == 0 || !File.Exists(fitParamsExe))
            {
                return FitCheck.Unknown;
            }

            var arguments = plan.BuildProbeArguments(modelPath, contextSize, TensorSplitFor(devices, lastGpuReserveMib), expertsInRam);
            var probe = await RunProbeAsync(fitParamsExe, arguments, llama, plan.CudaVisibleDevices, cancel);
            return probe == null ? FitCheck.Unknown : Compare(devices, probe.GpuTotals, contextSize, probe.HostMib, probe.GpuModelMib);
        }

        /// <summary>
        /// Sets the memory a launch needs against what each GPU can spare. A card whose free memory could
        /// not be read counts as full: this decides whether devices may be left out, and leaving one out
        /// on a guess could turn a launch that worked into one that runs out of memory.
        /// </summary>
        public static FitCheck Compare(IReadOnlyList<EstimatorDevice> devices,
                                       IReadOnlyDictionary<string, double> usedMib, int contextSize,
                                       double hostMib = 0, double gpuModelMib = 0)
        {
            var spare = devices.Where(d => !d.IsRam).ToDictionary(
                d => d.Name,
                d => d.FreeMib < 0
                    ? double.NegativeInfinity
                    : d.UsableMib - d.ReservedMibPerToken * contextSize - usedMib.GetValueOrDefault(d.Name));
            return new FitCheck(spare.Count > 0 && spare.Values.All(mib => mib >= 0), spare, hostMib, gpuModelMib);
        }

        /// <summary>
        /// Keeps room for an expert cache of <paramref name="cacheMib"/> on the devices, divided the way
        /// llama.cpp divides it: by -ts, which follows each card's usable memory.
        /// </summary>
        public static void ReserveMoeCache(IReadOnlyList<EstimatorDevice> devices, double cacheMib)
        {
            var usable = devices.Select(d => Math.Max(0, d.UsableMib)).ToList();
            var total = usable.Sum();
            if (total <= 0) return;
            for (var i = 0; i < devices.Count; i++) devices[i].ReservedMib += cacheMib * usable[i] / total;
        }

        /// <summary>
        /// The expert cache that fits in <paramref name="spare"/>, in MiB, or null when it would be too
        /// small to help. llama.cpp divides the cache between the cards by -ts, so with several the first
        /// one to run out of room for its share sets the total.
        /// </summary>
        public static int? SizeMoeCache(FitCheck spare, string? tensorSplit)
        {
            if (!spare.Fits) return null;

            var shares = tensorSplit?.Split(',').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToList()
                         ?? new List<double> { 1 };
            if (shares.Count != spare.SpareMib.Count) return null;

            var total = shares.Sum();
            var room = spare.SpareMib.Values.Zip(shares, (mib, share) => mib * total / share).Min();
            var rounded = (int)(Math.Min(room, int.MaxValue) / 64) * 64;
            return rounded >= OptimizationDefaults.MoeCacheMinimumMib ? rounded : null;
        }

        private sealed record ProbeResult(Dictionary<string, double> GpuTotals, double GpuModelMib, double HostMib);

        /// <summary>
        /// One -fitp run. Returns MiB per GPU device summed over (model, context, compute), total GPU model
        /// weights, and Host RAM usage, or null if the tool produced nothing usable.
        /// </summary>
        private static async Task<ProbeResult?> RunProbeAsync(
            string fitParamsExe,
            string arguments,
            LlamaServerConfig llama,
            string cudaVisibleDevices,
            CancellationToken cancel)
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = fitParamsExe,
                Arguments = arguments,
                WorkingDirectory = Path.GetDirectoryName(fitParamsExe) ?? "",
                CreateNoWindow = true,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            };
            // Same reasoning as the launch path: a local card that is unticked has to be invisible here
            // too, or the estimate would be taken against a device the run will not have.
            Shell.ApplyCudaEnvironment(startInfo.EnvironmentVariables, llama, cudaVisibleDevices);

            var stdout = new StringBuilder();
            using var process = new Process { StartInfo = startInfo };
            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data != null)
                {
                    lock (stdout) { stdout.AppendLine(e.Data); }
                }
            };
            process.ErrorDataReceived += (_, __) => { };

            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            deadline.CancelAfter(ProbeTimeout);
            try
            {
                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                await process.WaitForExitAsync(deadline.Token);
            }
            catch (OperationCanceledException)
            {
                try { process.Kill(true); } catch { }
                cancel.ThrowIfCancellationRequested();
                return null;
            }
            catch
            {
                return null;
            }

            string text;
            lock (stdout) { text = stdout.ToString(); }

            // "CUDA0 4812 186 501" -- device, model, context, compute. "Host" is tracked separately so
            // automatic offloads never exceed physical RAM and thrash the pagefile.
            var totals = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
            var gpuModelMib = 0.0;
            var hostMib = 0.0;
            foreach (var line in text.Split('\n'))
            {
                var m = FitLineRegex.Match(line.TrimEnd('\r'));
                if (!m.Success)
                {
                    continue;
                }

                var modelMib = double.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture);
                var sum = modelMib
                        + double.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture)
                        + double.Parse(m.Groups[4].Value, CultureInfo.InvariantCulture);

                if (m.Groups[1].Value.Equals("Host", StringComparison.OrdinalIgnoreCase))
                {
                    hostMib += sum;
                    continue;
                }

                gpuModelMib += modelMib;
                totals[m.Groups[1].Value] = sum;
            }

            return totals.Count > 0 ? new ProbeResult(totals, gpuModelMib, hostMib) : null;
        }
    }
}
