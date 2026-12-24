using DualLlmPortal;
using static DualLlmPortal.Tests.Fixtures;

namespace DualLlmPortal.Tests;

/// <summary>Pins the command lines of a launch with optimizations on, which is the default.</summary>
public class OptimizedLaunchTests
{
    private const string Model = @"C:\models\m.gguf";
    private const string Memory = "-ctk q8_0 -ctv q4_0 -np 2 -ub 1024";
    private const string Common = $"-fa on {Memory} --kv-unified --cache-reuse 256 --ctx-checkpoints 16 --host 0.0.0.0 --port 8080";
    private const string FfnExps = @"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

    private static readonly GgufMetadata Dense = SyntheticGguf.Read(new() { ["llama.context_length"] = 32768u });

    private static readonly GgufMetadata Moe = SyntheticGguf.Read(new()
    {
        ["llama.context_length"] = 32768u, ["llama.expert_count"] = 128u, ["llama.expert_used_count"] = 8u,
    });

    private static LaunchPlan Plan(PortalConfig config, params string[] ids) => LaunchPlan.Build(config, Select(ids));

    // ------------------------------------------------------------------ one worker per host

    [Fact]
    public void Gpus_of_one_host_share_a_worker_and_its_endpoint()
    {
        var plan = Plan(TwoMachines(), "localGpu", "gpuA", "gpuB");

        var worker = Assert.Single(plan.Workers);
        Assert.Equal("192.0.2.72:50052", worker.Endpoint);
        Assert.Equal(new[] { "CUDA0", "RPC0", "RPC1" }, plan.Devices.Select(d => d.Name));
        Assert.Equal(
            $"-m \"{Model}\" -ngl 999 -c 32768 {Common} --rpc 192.0.2.72:50052 --device CUDA0,RPC0,RPC1 -ts 8454,7143,7184",
            plan.BuildArguments(Model, 32768, jinja: false, tensorSplit: "8454,7143,7184"));
    }

    [Fact]
    public void The_shared_worker_is_told_which_cards_to_serve()
    {
        var worker = Plan(TwoMachines(), "gpuA", "gpuB").Workers.Single();

        Assert.Equal(
            "env CUDA_VISIBLE_DEVICES=0,1 /opt/llama.cpp/build/bin/ggml-rpc-server -d CUDA0,CUDA1 -c -H 0.0.0.0 -p 50052",
            RemoteWorkers.BuildWorkerCommand(worker));
    }

    [Fact]
    public void A_single_ticked_gpu_gets_the_same_worker_as_without_sharing()
    {
        var worker = Plan(TwoMachines(), "gpuB").Workers.Single();

        Assert.Equal(
            "env CUDA_VISIBLE_DEVICES=1 /opt/llama.cpp/build/bin/ggml-rpc-server -c -H 0.0.0.0 -p 50054",
            RemoteWorkers.BuildWorkerCommand(worker));
    }

    [Fact]
    public void Worker_device_numbers_follow_the_renumbering_of_the_visible_cards()
    {
        var config = TwoMachines();
        config.FindDevice("gpuA")!.CudaIndex = 3;   // the first in fill order has the higher index
        config.FindDevice("gpuB")!.CudaIndex = 1;

        var worker = Plan(config, "gpuA", "gpuB").Workers.Single();

        Assert.Equal("1,3", worker.CudaVisibleDevices);
        Assert.Equal("CUDA1,CUDA0", worker.DeviceArgument);
    }

    [Fact]
    public void Ram_keeps_its_own_worker_and_device_numbers_count_across_workers()
    {
        var layers = new Dictionary<string, int> { ["workerRam"] = 1 };
        var plan = LaunchPlan.Build(TwoMachines(), Select(layers, "localGpu", "gpuA", "gpuB", "workerRam"));

        Assert.Equal(new[] { "192.0.2.72:50052", "192.0.2.72:50053" }, plan.RpcEndpoints);
        Assert.Equal(new[] { "CUDA0", "RPC0", "RPC1", "RPC2" }, plan.Devices.Select(d => d.Name));

        // The third remote device overall, but the first one its own worker serves.
        Assert.Contains($"-ot \"blk\\.0{FfnExps}=RPC0[192.0.2.72:50053]\"", plan.BuildArguments(Model, 4096, false));
    }

    [Fact]
    public void A_device_knows_its_place_inside_its_worker_apart_from_its_global_number()
    {
        var config = TwoMachines();
        config.Hosts.Add(new HostConfig { Id = "other", Label = "other", Ssh = "other", Address = "192.0.2.99", RpcServerPath = "/rpc" });
        config.Devices.Add(new DeviceConfig { Id = "gpuC", Type = "gpu", Host = "other", Label = "C", CudaIndex = 0, Port = 50052 });
        config.Devices.Add(new DeviceConfig { Id = "gpuD", Type = "gpu", Host = "other", Label = "D", CudaIndex = 1, Port = 50053 });

        var devices = Plan(config, "gpuA", "gpuB", "gpuC", "gpuD").Devices;

        Assert.Equal(new[] { "RPC0", "RPC1", "RPC2", "RPC3" }, devices.Select(d => d.Name));
        Assert.Equal(new[] { 0, 1, 0, 1 }, devices.Select(d => d.IndexInWorker));
        Assert.Equal(new[] { "192.0.2.72:50052", "192.0.2.72:50052", "192.0.2.99:50052", "192.0.2.99:50052" },
                     devices.Select(d => d.Endpoint));
    }

    [Theory]
    [InlineData("-c", "-t 4")]                  // two processes are the only way to honour both
    [InlineData("-c -d CUDA0", "-c -d CUDA0")]  // the user picks the worker's devices by hand
    public void Gpus_that_cannot_share_a_command_line_keep_their_own_workers(string extraA, string extraB)
    {
        var config = TwoMachines();
        config.FindDevice("gpuA")!.ExtraArgs = extraA;
        config.FindDevice("gpuB")!.ExtraArgs = extraB;

        Assert.Equal(new[] { "192.0.2.72:50052", "192.0.2.72:50054" }, Plan(config, "gpuA", "gpuB").RpcEndpoints);
    }

    [Fact]
    public void Sharing_a_worker_can_be_turned_off_on_its_own()
    {
        var config = TwoMachines();
        config.LlamaServer.Optimizations.UnifiedRpcPerHost = false;

        var plan = Plan(config, "gpuA", "gpuB");

        Assert.Equal(2, plan.Workers.Count);
        Assert.True(plan.Optimizations.Enabled);
        Assert.Contains("--rpc 192.0.2.72:50052,192.0.2.72:50054 --device RPC0,RPC1", plan.BuildArguments(Model, 4096, false));
    }

    // ------------------------------------------------------------------ raw mode

    [Fact]
    public void Raw_mode_has_no_optimization_in_any_command_line()
    {
        var plan = LaunchPlan.Build(RawTwoMachines(), Select("localGpu", "localRam", "gpuA", "gpuB"));
        var specTypes = Speculation.Resolve(plan.Optimizations, Moe, hasDraft: false, draft: null);

        var args = plan.BuildArguments(Model, 4096, false, specTypes: specTypes);

        Assert.Equal(
            $"-m \"{Model}\" -ngl auto -c 4096 -fa on -ctk q8_0 -ctv q8_0 --host 0.0.0.0 --port 8080 " +
            "--rpc 192.0.2.72:50052,192.0.2.72:50054 --device CUDA0,RPC0,RPC1",
            args);
        Assert.Equal(2, plan.Workers.Count);
        Assert.Empty(plan.SmallerPlans());
        Assert.False(plan.WantsMoeCache(Moe));
        Assert.Null(plan.DraftDeviceName);
        Assert.Equal(
            $"-m \"{Model}\" -c 4096 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -fitp on " +
            "--rpc 192.0.2.72:50052,192.0.2.72:50054 --device CUDA0,RPC0,RPC1",
            plan.BuildProbeArguments(Model, 4096));
    }

    [Fact]
    public void One_launch_can_choose_raw_mode_against_the_config_and_the_other_way_round()
    {
        var config = TwoMachines();
        Assert.False(OptimizationSettings.Resolve(config.LlamaServer, new(Enabled: false)).Enabled);
        Assert.True(OptimizationSettings.Resolve(RawTwoMachines().LlamaServer, new(Enabled: true)).Enabled);
        Assert.True(OptimizationSettings.Resolve(config.LlamaServer, new()).Enabled);
    }

    // ------------------------------------------------------------------ cache types and slots

    [Fact]
    public void K_and_V_cache_types_are_set_apart_and_the_estimate_gets_the_same_ones()
    {
        var config = TwoMachines();
        config.LlamaServer.Optimizations.KvCacheTypeK = "q8_0";
        config.LlamaServer.Optimizations.KvCacheTypeV = "q4_0";
        config.LlamaServer.Optimizations.ParallelSlots = 3;
        config.LlamaServer.Optimizations.BatchSize = 4096;
        config.LlamaServer.Optimizations.UbatchSize = 1024;
        var plan = Plan(config, "localGpu", "gpuA");

        const string shared = "-fa on -ctk q8_0 -ctv q4_0 -np 3 -b 4096 -ub 1024";
        Assert.Contains(shared, plan.BuildArguments(Model, 8192, false));
        Assert.Equal(
            $"-m \"{Model}\" -c 8192 -ngl 999 {shared} -fitp on --rpc 192.0.2.72:50052 --device CUDA0,RPC0 -ts 5,6",
            plan.BuildProbeArguments(Model, 8192, "5,6"));
    }

    [Fact]
    public void The_estimate_leaves_out_what_only_llama_server_understands()
    {
        var config = TwoMachines();
        config.LlamaServer.Optimizations.CacheRamMib = 2048;
        var plan = Plan(config, "localGpu");

        Assert.Contains("--kv-unified --cache-reuse 256 --ctx-checkpoints 16 --cache-ram 2048", plan.BuildArguments(Model, 8192, false));
        Assert.Equal($"-m \"{Model}\" -c 8192 -ngl 999 -fa on {Memory} -fitp on --device CUDA0", plan.BuildProbeArguments(Model, 8192));
    }

    [Fact]
    public void A_kv_cache_type_changed_in_an_older_config_still_decides_both()
    {
        var config = TwoMachines();
        config.LlamaServer.KvCacheType = "f16";
        Assert.Contains("-ctk f16 -ctv f16", Plan(config, "localGpu").BuildArguments(Model, 4096, false));

        config.LlamaServer.Optimizations.KvCacheTypeV = "q8_0";
        Assert.Contains("-ctk f16 -ctv q8_0", Plan(config, "localGpu").BuildArguments(Model, 4096, false));
    }

    [Fact]
    public void Ram_overflow_drops_the_tensor_split_that_would_cancel_it()
    {
        var args = Plan(TwoMachines(), "localGpu", "localRam", "gpuA").BuildArguments(Model, 4096, false, tensorSplit: "5,6");

        Assert.Contains("-ngl auto", args);
        Assert.DoesNotContain("-ts", args);
    }

    [Theory]
    [InlineData("row", " -sm row", "localGpu", "localGpu2")]
    [InlineData("tensor", " -sm tensor", "localGpu", "localGpu2")]
    [InlineData("auto", " -sm tensor", "localGpu", "localGpu2")] // local multi-GPU auto-selects tensor split
    [InlineData("layer", "", "localGpu", "localGpu2")]
    [InlineData("row", "", "localGpu")]                          // nothing to split
    [InlineData("row", "", "localGpu", "localGpu2", "gpuA")]     // a network link cannot keep up
    [InlineData("auto", "", "localGpu", "localGpu2", "gpuA")]
    [InlineData("row", "", "localGpu", "localGpu2", "localRam")]
    public void Row_and_tensor_split_only_apply_to_several_local_gpus(string mode, string expected, params string[] ids)
    {
        var config = TwoMachines();
        config.Devices.Add(new DeviceConfig { Id = "localGpu2", Type = "gpu", Label = "Second local GPU", CudaIndex = 1 });
        config.LlamaServer.Optimizations.SplitMode = mode;

        var args = Plan(config, ids).BuildArguments(Model, 4096, false);

        if (expected.Length > 0) Assert.Contains(expected, args);
        else Assert.DoesNotContain("-sm", args);
    }

    // ------------------------------------------------------------------ draft placement

    [Fact]
    public void A_draft_is_pinned_to_the_local_gpu()
    {
        var args = Plan(TwoMachines(), "localGpu", "gpuA")
            .BuildArguments(Model, 4096, false, draftPath: "d.gguf", specTypes: "draft-mtp");

        Assert.EndsWith("--model-draft \"d.gguf\" -devd CUDA0 -ngld all --spec-type draft-mtp", args);
    }

    [Theory]
    [InlineData("gpuB", "RPC1")]
    [InlineData("rpc0", "RPC0")]
    [InlineData("none", "none")]
    [InlineData("gone", "CUDA0")]   // a device that is not part of this launch falls back to the local one
    public void The_draft_device_can_be_named_by_id_or_llama_name(string configured, string expected)
    {
        var config = TwoMachines();
        config.LlamaServer.Optimizations.DraftDevice = configured;

        Assert.Equal(expected, Plan(config, "localGpu", "gpuA", "gpuB").DraftDeviceName);
    }

    [Fact]
    public void Without_a_local_gpu_llama_places_the_draft()
        => Assert.Null(Plan(TwoMachines(), "gpuA").DraftDeviceName);

    // ------------------------------------------------------------------ leaving devices out

    [Fact]
    public void Smaller_sets_start_local_and_grow_by_one_remote_gpu()
    {
        var plan = Plan(TwoMachines(), "localGpu", "localRam", "gpuA", "gpuB", "workerRam");

        Assert.Equal(
            new[] { "localGpu", "localGpu,gpuA", "localGpu,gpuA,gpuB" },
            plan.SmallerPlans().Select(p => string.Join(",", p.Selected.Select(d => d.Id))));
    }

    [Fact]
    public void Smaller_sets_keep_the_worker_of_the_full_one()
    {
        var plan = Plan(TwoMachines(), "localGpu", "gpuA", "gpuB");
        var smaller = plan.SmallerPlans()[1];

        // The worker serves both cards; the launch names only the one it needs.
        Assert.Equal(RemoteWorkers.BuildWorkerCommand(plan.Workers.Single()), RemoteWorkers.BuildWorkerCommand(smaller.Workers.Single()));
        Assert.Contains("--rpc 192.0.2.72:50052 --device CUDA0,RPC0", smaller.BuildArguments(Model, 4096, false));
        Assert.Equal(new[] { "localGpu", "gpuA", "gpuB" }, smaller.Ticked.Select(d => d.Id));
    }

    [Fact]
    public void A_set_of_local_gpus_only_needs_no_worker()
    {
        var local = Plan(TwoMachines(), "localGpu", "gpuA").SmallerPlans()[0];

        Assert.Empty(local.Workers);
        Assert.DoesNotContain("--rpc", local.BuildArguments(Model, 4096, false));
    }

    [Fact]
    public void A_device_keeps_its_number_when_the_one_before_it_is_left_out()
    {
        var plan = Plan(TwoMachines(), "gpuA", "gpuB").RestrictTo(new[] { "gpuB" });

        // The worker still serves gpuA as its first device, so gpuB stays RPC1.
        Assert.Equal("RPC1", Assert.Single(plan.Devices).Name);
    }

    [Fact]
    public void Nothing_is_left_out_when_there_is_nothing_to_leave_or_the_user_decided()
    {
        Assert.Empty(Plan(TwoMachines(), "localGpu").SmallerPlans());

        var byHand = new Dictionary<string, int> { ["localRam"] = 4 };
        Assert.Empty(LaunchPlan.Build(TwoMachines(), Select(byHand, "localGpu", "localRam", "gpuA")).SmallerPlans());

        var off = TwoMachines();
        off.LlamaServer.Optimizations.AutoPruneDevices = false;
        Assert.Empty(Plan(off, "localGpu", "gpuA").SmallerPlans());
    }

    // ------------------------------------------------------------------ expert cache

    [Fact]
    public void An_expert_cache_keeps_every_layer_on_the_gpu_and_the_experts_in_ram()
    {
        var plan = Plan(TwoMachines(), "localGpu", "localRam");

        Assert.True(plan.WantsMoeCache(Moe));
        Assert.Equal(
            $"-m \"{Model}\" -ngl 999 -c 4096 {Common} --device CUDA0 -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.0",
            plan.BuildArguments(Model, 4096, false, moeCacheMib: 4096));
        Assert.EndsWith("--device CUDA0 -cmoe", plan.BuildProbeArguments(Model, 4096, expertsInRam: true));
    }

    [Fact]
    public void Expert_layers_set_by_hand_win_over_the_cache_taking_all_of_them()
    {
        var layers = new Dictionary<string, int> { ["localRam"] = 12 };
        var plan = LaunchPlan.Build(TwoMachines(), Select(layers, "localGpu", "localRam"));

        var args = plan.BuildArguments(Model, 4096, false, moeCacheMib: 2048);

        Assert.Contains(" -ncmoe 12 --moe-cache-mib 2048", args);
        Assert.DoesNotContain("-cmoe", args.Replace("-ncmoe", ""));
    }

    [Fact]
    public void An_automatic_expert_cache_is_for_local_moe_models()
    {
        var config = TwoMachines();

        Assert.False(Plan(config, "localGpu", "localRam").WantsMoeCache(Dense));
        Assert.False(Plan(config, "localGpu", "localRam").WantsMoeCache(null));
        Assert.True(Plan(config, "localGpu").WantsMoeCache(Moe));   // local GPU alone falls back to MoE cache if it overflows VRAM
        Assert.False(Plan(config, "localRam").WantsMoeCache(Moe));
        Assert.False(Plan(config, "localGpu", "localRam", "gpuA").WantsMoeCache(Moe));   // misses would cross the network

        config.LlamaServer.Optimizations.MoeCacheMode = "4096";
        Assert.True(Plan(config, "localGpu", "localRam", "gpuA").WantsMoeCache(Moe));
        config.LlamaServer.Optimizations.MoeCacheMode = "off";
        Assert.False(Plan(config, "localGpu", "localRam").WantsMoeCache(Moe));
        Assert.False(Plan(config, "localGpu").WantsMoeCache(Moe));
    }

    [Fact]
    public void A_launch_can_ask_for_an_expert_cache_or_refuse_one()
    {
        var config = TwoMachines();
        LaunchPlan With(int mib, params string[] ids)
            => LaunchPlan.Build(config, Select(ids), OptimizationSettings.Resolve(config.LlamaServer, new(MoeCacheMib: mib)));

        Assert.True(With(3000, "localGpu").WantsMoeCache(Moe));
        Assert.Equal(3000, With(3000, "localGpu").Optimizations.MoeCacheMib);
        Assert.Empty(With(3000, "localGpu", "gpuA").SmallerPlans());
        Assert.False(With(0, "localGpu", "localRam").WantsMoeCache(Moe));
    }
}
